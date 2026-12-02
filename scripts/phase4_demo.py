"""One incident through the graph, with the three analyses produced by agents.

    python scripts/phase4_demo.py            # real API if LLM_API_KEY is set,
                                             # scripted provider otherwise
    python scripts/phase4_demo.py --fake     # always scripted, never a call
    python scripts/phase4_demo.py --deterministic   # Phase 3 path, for comparison

The point of the output is the ``produced by`` line under each section. The
first three analyses come from agents; the decision is still ordinary Python,
and says so. That boundary is Phase 5's to move, not Phase 4's.

Nothing here executes an action. The simulator is byte-identical at the end.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.mission import MissionVerdict  # noqa: E402
from app.agents.perception import PerceptionVerdict  # noqa: E402
from app.agents.resource import ResourceVerdict  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.graph import build_workflow, run_incident  # noqa: E402
from app.graph.state import MissionOutlook  # noqa: E402
from app.llm import try_build_provider  # noqa: E402
from app.llm.fake import ScriptedProvider  # noqa: E402
from app.simulator.events import scan_for_incidents  # noqa: E402
from app.simulator.models import IncidentSeverity, IncidentType  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 76}\n{title}\n{'=' * 76}")


def scripted_provider() -> ScriptedProvider:
    """Plausible answers, so the demo runs with no key and no network.

    Scripted by schema, not by position: the three agents run in one LangGraph
    superstep and the order is not a contract.
    """
    return ScriptedProvider(
        {
            "PerceptionVerdict": PerceptionVerdict(
                incident_type=IncidentType.LOW_BATTERY,
                severity=IncidentSeverity.CRITICAL,
                confidence=0.94,
                evidence=[
                    "D1 reports 28.0% battery while on station at the Zone B site.",
                    "The main dock is 3.32 km away; reaching it would leave 13.7% "
                    "against a 15% reserve, so it is not reachable.",
                    "SL-01 is reachable with 16.9% on arrival and has charging.",
                ],
                requires_immediate_action=True,
                reasoning=(
                    "Above the 20% critical line but unable to reach the dock with "
                    "reserve intact, which is the condition that matters."
                ),
            ),
            "MissionVerdict": MissionVerdict(
                outlook=MissionOutlook.NEEDS_HANDOVER,
                checkpoint_needed=True,
                deadline_at_risk=False,
                confidence=0.87,
                reasoning=(
                    "60% of a HIGH-priority inspection remains and the assigned drone "
                    "cannot complete it. No checkpoint has been saved, so the 40% "
                    "already flown would be repeated."
                ),
            ),
            "ResourceVerdict": ResourceVerdict(
                recommended_drone="D2",
                ranking=["D2", "D5"],
                confidence=0.83,
                reasoning=(
                    "D2 and D5 both carry the thermal payload and are equidistant, so "
                    "the margin after the job decides it: D2 arrives with 78.7% "
                    "against D5's 74.7%. D3 and D4 have no thermal camera at all."
                ),
            ),
        },
        model="scripted-demo",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroMind Phase 4 demo.")
    parser.add_argument("--fake", action="store_true", help="always use the scripted provider")
    parser.add_argument(
        "--deterministic", action="store_true", help="run the Phase 3 path for comparison"
    )
    parser.add_argument("--verbose", action="store_true", help="show the structured agent logs")
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="  log  %(name)s: %(message)s")

    # --- the scenario, from real simulator state ---------------------------
    sim = build_default_world()
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    incident = scan_for_incidents(sim)[0]

    # --- pick a provider ---------------------------------------------------
    if args.deterministic:
        provider = None
        mode = "deterministic (Phase 3 path)"
    elif args.fake:
        provider = scripted_provider()
        mode = "scripted provider (no API call)"
    else:
        provider = try_build_provider()
        if provider is None:
            provider = scripted_provider()
            mode = "scripted provider (no LLM_API_KEY configured)"
        else:
            mode = f"live {provider.name}:{provider.model}"

    rule("Setup")
    print(f"  mode       {mode}")
    print(f"  incident   {incident.id}  {incident.type.value}  "
          f"raw severity={incident.severity.value}")
    print(f"  drone      D1 at {sim.get_drone('D1').battery:.1f}%, "
          f"{incident.evidence['distance_to_main_dock_km']} km from the dock")
    print(f"  mission    M001 at {sim.get_mission('M001').progress:.0f}%, "
          f"{sim.get_mission('M001').priority.value} priority")
    if provider is not None and get_settings().resolved_llm_api_key:
        print("  note       a real API key is configured; this run will call it")

    before = sim.snapshot()
    ctx, graph = build_workflow(sim, llm=provider)
    final = run_incident(ctx, incident, graph=graph)

    if final["errors"]:
        rule("Errors")
        for error in final["errors"]:
            print(f"  {error}")
        print("\n  A failed agent leaves its analysis empty; the decision escalates.")

    rule("Trace")
    for entry in final["trace"]:
        print(f"  {entry.node:<17} {entry.duration_ms:8.2f} ms  ok={entry.ok}  {entry.summary}")

    # --- perception --------------------------------------------------------
    perception = final["perception"]
    rule("Perception  —  'what happened?'")
    if perception is None:
        print("  no analysis (the agent failed)")
    else:
        print(f"  produced by  {perception.produced_by}")
        print(f"  type         {perception.incident_type.value}")
        print(f"  severity     {perception.severity.value}"
              + (f"   (revised from {incident.severity.value})" if perception.severity_changed else ""))
        print(f"  confidence   {perception.confidence:.2f}")
        print("  evidence")
        for line in perception.evidence:
            print(f"    - {line}")

    # --- mission -----------------------------------------------------------
    mission = final["mission_analysis"]
    rule("Mission  —  'what does this mean for the mission?'")
    if mission is None:
        print("  no analysis (the agent failed)")
    else:
        print(f"  produced by  {mission.produced_by}")
        print(f"  mission      {mission.mission_id}  {mission.status.value}  "
              f"{mission.priority.value}")
        print(f"  progress     {mission.progress:.0f}%   remaining {mission.remaining_work:.0f}% "
              f"(~{mission.remaining_minutes:.0f} min)")
        print(f"  resume point {mission.resume_checkpoint}")
        print(f"  outlook      {mission.outlook.value}   "
              f"checkpoint needed: {mission.checkpoint_needed}")
        print(f"  confidence   {mission.confidence:.2f}")
        print(f"  reasoning    {mission.reasoning}")
        print("\n  Note: progress, remaining work and the resume point above were read from")
        print("  state, not from the model. Its schema has no field for them.")

    # --- resource ----------------------------------------------------------
    resource = final["resource_analysis"]
    rule("Resource  —  'which drone can help?'")
    if resource is None:
        print("  no analysis (the agent failed)")
    else:
        print(f"  produced by  {resource.produced_by}")
        for candidate in resource.candidates:
            verdict = "viable" if candidate.is_viable else candidate.disqualified_because
            print(f"    {candidate.drone_id}  battery={candidate.battery:5.1f}%  "
                  f"{candidate.distance_km:.2f} km  on arrival={candidate.battery_on_arrival:5.1f}%  "
                  f"score={candidate.suitability:.3f}")
            print(f"        -> {verdict}")
        print(f"\n  recommended  {resource.recommended_drone} "
              f"({resource.viable_count}/{resource.considered_count} viable)")
        print(f"  confidence   {resource.confidence:.2f}")
        print(f"  reasoning    {resource.reasoning}")
        print("\n  Note: every figure above was computed by score_candidate from live state.")
        print("  The agent chose between candidates; it did not measure them.")

    # --- decision ----------------------------------------------------------
    decision = final["decision"]
    rule("Decision  —  still deterministic (Phase 5 changes this)")
    print(f"  produced by  {decision.produced_by}")
    print(f"  action       {decision.action.value}")
    print(f"  drone        {decision.drone_id}")
    print(f"  location     {decision.location_id}")
    print(f"  confidence   {decision.confidence:.2f}  (blended from the three analyses)")
    print(f"  human?       {decision.requires_human}")
    print(f"  reason       {decision.reasoning}")
    print(f"  arguments    {decision.tool_arguments()}")

    rule("Nothing was executed")
    print(f"  simulator unchanged: {sim.snapshot() == before}")
    print("  Tools and the safety engine arrive in Phase 6. The agents analyse;")
    print("  deterministic code decides; nothing acts yet.")


if __name__ == "__main__":
    main()
