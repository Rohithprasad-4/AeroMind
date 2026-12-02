"""The full agent chain: three analyses, then a decision — and nothing executed.

    python scripts/phase5_demo.py --fake     # scripted, no API call
    python scripts/phase5_demo.py            # real API if LLM_API_KEY is set
    python scripts/phase5_demo.py --deterministic   # the rule-based baseline

Phase 4 ended with the decision still made by an ``if`` statement. Phase 5
replaced it, so every box in the architecture diagram now has an agent behind
it — and the last line of output still reads PROPOSED, NOT EXECUTED, because
the safety engine and the tool layer are Phase 6.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.decision import DecisionVerdict  # noqa: E402
from app.agents.mission import MissionVerdict  # noqa: E402
from app.agents.perception import PerceptionVerdict  # noqa: E402
from app.agents.resource import ResourceVerdict  # noqa: E402
from app.graph import build_workflow, run_incident  # noqa: E402
from app.graph.state import ActionType, MissionOutlook  # noqa: E402
from app.llm import try_build_provider  # noqa: E402
from app.llm.fake import ScriptedProvider  # noqa: E402
from app.simulator.events import scan_for_incidents  # noqa: E402
from app.simulator.models import IncidentSeverity, IncidentType  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def scripted_provider() -> ScriptedProvider:
    """Plausible answers for all four agents, so this runs with no key."""
    return ScriptedProvider(
        {
            "PerceptionVerdict": PerceptionVerdict(
                incident_type=IncidentType.LOW_BATTERY,
                severity=IncidentSeverity.CRITICAL,
                confidence=0.94,
                evidence=[
                    "D1 reports 28.0% battery on station at the Zone B site.",
                    "The main dock is 3.32 km away and would leave 13.7% against a "
                    "15% reserve, so it is out of reach.",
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
                    "cannot complete it. No checkpoint is saved, so the 40% already "
                    "flown would be repeated."
                ),
            ),
            "ResourceVerdict": ResourceVerdict(
                recommended_drone="D2",
                ranking=["D2", "D5"],
                confidence=0.83,
                reasoning=(
                    "D2 and D5 both carry the thermal payload and are equidistant, so "
                    "margin after the job decides it: D2 arrives with 78.7% to D5's 74.7%."
                ),
            ),
            "DecisionVerdict": DecisionVerdict(
                action=ActionType.RETURN_TO_SAFE_LOCATION,
                drone_id="D1",
                location_id="SL-01",
                proposed_replacement="D2",
                requires_human=False,
                confidence=0.88,
                reasoning=(
                    "Precedence puts the aircraft above the mission: recover D1 to "
                    "SL-01, the only reachable site and one that can recharge it. "
                    "D2 is proposed to take the inspection over from the checkpoint."
                ),
                alternatives_considered=[
                    "RETURN_TO_MAIN_DOCK — unreachable from 28%",
                    "REASSIGN_MISSION first — leaves D1 airborne with no plan",
                    "PAUSE_MISSION — does not address the battery",
                ],
            ),
        },
        model="scripted-demo",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroMind Phase 5 demo.")
    parser.add_argument("--fake", action="store_true", help="always use the scripted provider")
    parser.add_argument("--deterministic", action="store_true", help="run the rule-based baseline")
    parser.add_argument("--verbose", action="store_true", help="show the structured agent logs")
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="  log  %(name)s: %(message)s")

    sim = build_default_world()
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    incident = scan_for_incidents(sim)[0]

    if args.deterministic:
        provider, mode = None, "deterministic (rule-based baseline)"
    elif args.fake:
        provider, mode = scripted_provider(), "scripted provider (no API call)"
    else:
        provider = try_build_provider()
        if provider is None:
            provider, mode = scripted_provider(), "scripted provider (no LLM_API_KEY configured)"
        else:
            mode = f"live {provider.name}:{provider.model}"

    rule("Incident")
    print(f"  mode       {mode}")
    print(f"  {incident.id}  {incident.type.value}  raw severity={incident.severity.value}")
    print(f"  D1 at {sim.get_drone('D1').battery:.1f}%, "
          f"{incident.evidence['distance_to_main_dock_km']} km from the dock")
    print(f"  M001 at {sim.get_mission('M001').progress:.0f}%, "
          f"{sim.get_mission('M001').priority.value} priority")

    before = sim.snapshot()
    ctx, graph = build_workflow(sim, llm=provider)
    final = run_incident(ctx, incident, graph=graph)

    if final["errors"]:
        rule("Errors")
        for error in final["errors"]:
            print(f"  {error}")

    rule("Chain")
    for entry in final["trace"]:
        print(f"  {entry.node:<17} {entry.duration_ms:8.2f} ms  ok={entry.ok}  {entry.summary}")

    perception = final["perception"]
    rule("1. Perception  —  'what happened?'")
    if perception is None:
        print("  no analysis (the agent failed)")
    else:
        print(f"  produced by  {perception.produced_by}")
        print(f"  {perception.incident_type.value} / {perception.severity.value}"
              + (f"  (revised from {incident.severity.value})" if perception.severity_changed else ""))
        print(f"  confidence   {perception.confidence:.2f}")
        for line in perception.evidence:
            print(f"    - {line}")

    mission = final["mission_analysis"]
    rule("2. Mission  —  'what does this mean for the mission?'")
    if mission is None:
        print("  no analysis (the agent failed)")
    else:
        print(f"  produced by  {mission.produced_by}")
        print(f"  progress     {mission.progress:.0f}%   remaining {mission.remaining_work:.0f}% "
              f"(~{mission.remaining_minutes:.0f} min)")
        print(f"  priority     {mission.priority.value if mission.priority else '-'}")
        print(f"  resume point {mission.resume_checkpoint}")
        print(f"  outlook      {mission.outlook.value}   "
              f"checkpoint needed: {mission.checkpoint_needed}")
        print(f"  confidence   {mission.confidence:.2f}")
        print(f"  reasoning    {mission.reasoning}")

    resource = final["resource_analysis"]
    rule("3. Resource  —  'which drone can help?'")
    if resource is None:
        print("  no analysis (the agent failed)")
    else:
        print(f"  produced by  {resource.produced_by}")
        for candidate in resource.candidates:
            verdict = "viable" if candidate.is_viable else candidate.disqualified_because
            print(f"    {candidate.drone_id}  battery={candidate.battery:5.1f}%  "
                  f"{candidate.distance_km:.2f} km  score={candidate.suitability:.3f}  -> {verdict}")
        print(f"  recommended  {resource.recommended_drone} "
              f"({resource.viable_count}/{resource.considered_count} viable)")
        print(f"  confidence   {resource.confidence:.2f}")
        print(f"  reasoning    {resource.reasoning}")

    decision = final["decision"]
    rule("4. Decision  —  'what should we do?'")
    print(f"  produced by  {decision.produced_by}")
    print(f"  action       {decision.action.value}")
    print(f"  drone        {decision.drone_id}")
    print(f"  mission      {decision.mission_id}")
    print(f"  location     {decision.location_id}")
    print(f"  resume point {decision.resume_point}   (read from state, not from the model)")
    if decision.extra_arguments:
        print(f"  extra        {decision.extra_arguments}")
    print(f"  confidence   {decision.confidence:.2f}  "
          f"(capped by both the evidence and the agent's own certainty)")
    print(f"  human?       {decision.requires_human}")
    print(f"  reason       {decision.reasoning}")
    if decision.alternatives_considered:
        print("  rejected")
        for alternative in decision.alternatives_considered:
            print(f"    - {alternative}")

    rule("PROPOSED ACTION — NOT EXECUTED")
    print(f"  {decision.action.value}"
          + (f"  ->  {decision.drone_id}" if decision.drone_id else "")
          + (f"  @  {decision.location_id}" if decision.location_id else ""))
    print()
    print(f"  simulator unchanged: {sim.snapshot() == before}")
    print(f"  M001 is still assigned to {sim.get_mission('M001').assigned_drone}, "
          f"status {sim.get_mission('M001').status.value}")
    print(f"  D1 is still {sim.get_drone('D1').status.value} at "
          f"{sim.get_drone('D1').battery:.1f}%")
    print()
    print("  The decision agent produced a proposal. Nothing validated it and")
    print("  nothing carried it out. Phase 6 adds the safety engine that can")
    print("  approve, reject or refer it to a human, and the tools that execute")
    print("  only what was approved.")


if __name__ == "__main__":
    main()
