"""Run one incident through the LangGraph workflow and show the whole trace.

    python scripts/phase3_demo.py

No database and no API keys — Phase 3 is deterministic and offline. The point
is to watch the three analyses run in parallel, join at the decision, and
produce a structured proposal that **nothing executes**. The simulator is in
exactly the same state at the end as at the start; execution arrives in
Phase 6 behind the safety engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.graph import build_workflow, run_incident  # noqa: E402
from app.simulator.events import scan_for_incidents  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def main() -> None:
    sim = build_default_world()
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    incident = scan_for_incidents(sim)[0]

    rule("Incident")
    print(f"  {incident.id}  {incident.type.value}  raw severity={incident.severity.value} "
          f"confidence={incident.confidence}")
    print(f"  D1 at {sim.get_drone('D1').battery:.1f}%, "
          f"{incident.evidence['distance_to_main_dock_km']} km from the dock")

    before = sim.snapshot()
    ctx, graph = build_workflow(sim)
    final = run_incident(ctx, incident, graph=graph)

    rule("Trace — the three analyses ran in one superstep, then the decision")
    for entry in final["trace"]:
        print(f"  {entry.node:<17} {entry.duration_ms:6.2f} ms  ok={entry.ok}  {entry.summary}")

    rule("Perception — 'what happened?'")
    perception = final["perception"]
    print(f"  {perception.incident_type.value} / {perception.severity.value} "
          f"(confidence {perception.confidence:.2f})")
    if perception.severity_changed:
        print(f"  REVISED from the raw {incident.severity.value}")
    for line in perception.evidence:
        print(f"    - {line}")

    rule("Mission — 'what does this mean for the mission?'")
    mission = final["mission_analysis"]
    print(f"  {mission.mission_id} {mission.status.value}, {mission.priority.value} priority")
    print(f"  {mission.progress:.0f}% done, {mission.remaining_work:.0f}% remaining "
          f"(~{mission.remaining_minutes:.0f} min)")
    print(f"  outlook={mission.outlook.value}  checkpoint_needed={mission.checkpoint_needed}  "
          f"resume_point={mission.resume_checkpoint}")

    rule("Resource — 'which drone can help?'")
    resource = final["resource_analysis"]
    for candidate in sorted(resource.candidates, key=lambda c: -c.suitability):
        factors = " ".join(f"{k}={v:.2f}" for k, v in candidate.suitability_factors.items())
        verdict = "viable" if candidate.is_viable else candidate.disqualified_because
        print(f"  {candidate.drone_id}  score={candidate.suitability:.3f}  {factors}")
        print(f"       battery={candidate.battery:.0f}%  {candidate.distance_km:.2f} km  -> {verdict}")
    print(f"\n  Recommended: {resource.recommended_drone} "
          f"({resource.viable_count}/{resource.considered_count} viable)")

    rule("Decision — a proposal, not an action")
    decision = final["decision"]
    print(f"  action      {decision.action.value}")
    print(f"  drone       {decision.drone_id}")
    print(f"  location    {decision.location_id}")
    print(f"  confidence  {decision.confidence:.2f}  (blended from the three analyses)")
    print(f"  human?      {decision.requires_human}")
    print(f"  reason      {decision.reasoning}")
    print(f"  arguments   {decision.tool_arguments()}")
    if decision.alternatives_considered:
        print(f"  alternatives {decision.alternatives_considered}")

    rule("Nothing was executed")
    print(f"  simulator unchanged: {sim.snapshot() == before}")
    print("  The safety engine and the tool layer arrive in Phase 6. Until then the")
    print("  workflow can only propose, which is the point of the architecture.")


if __name__ == "__main__":
    main()
