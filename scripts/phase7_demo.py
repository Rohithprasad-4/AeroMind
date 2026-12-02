"""Mission recovery: an incident, a checkpoint, a handover, and the work carried on.

    python scripts/phase7_demo.py

Three scenarios on the same world, each starting from a fresh copy:

    1  RECOVERED     the section 18 scenario, end to end
    2  NO REPLACEMENT  nothing viable in the fleet, so nothing is forced
    3  SECOND CHOICE the first replacement is unavailable and another takes over

No API key and no database needed. A scripted provider steers the decision,
because what is being demonstrated is what the *recovery workflow* does with a
handover proposal, not how the proposal was arrived at.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.decision import DecisionVerdict  # noqa: E402
from app.agents.mission import MissionVerdict  # noqa: E402
from app.agents.perception import PerceptionVerdict  # noqa: E402
from app.agents.resource import ResourceVerdict  # noqa: E402
from app.graph import build_workflow, run_incident  # noqa: E402
from app.graph.state import ActionType, MissionOutlook, RecoveryStatus  # noqa: E402
from app.llm.fake import ScriptedProvider  # noqa: E402
from app.simulator.events import scan_for_incidents  # noqa: E402
from app.simulator.models import (  # noqa: E402
    DroneStatus,
    IncidentSeverity,
    IncidentType,
)
from app.simulator.seed import build_default_world  # noqa: E402

SEP = "=" * 78


def rule(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def failing_world():
    """M001 is 70% done on D1, and D1 is down to 28%.

    The mission is still ACTIVE — not interrupted, no checkpoint. A
    reassignment cannot simply be executed from here, which is the whole
    reason Phase 7 exists.
    """
    sim = build_default_world()
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 70.0)
    sim.get_drone("D1").battery = 28.0
    return sim, scan_for_incidents(sim)[0]


def scripted(replacement: str = "D2") -> ScriptedProvider:
    return ScriptedProvider(
        {
            "PerceptionVerdict": PerceptionVerdict(
                incident_type=IncidentType.LOW_BATTERY,
                severity=IncidentSeverity.CRITICAL,
                confidence=0.94,
                evidence=["D1 is at 28% with 30% of the inspection still to fly."],
                requires_immediate_action=True,
                reasoning="It cannot finish the work and still recover itself.",
            ),
            "MissionVerdict": MissionVerdict(
                outlook=MissionOutlook.NEEDS_HANDOVER,
                checkpoint_needed=True,
                confidence=0.89,
                reasoning="30% of a HIGH-priority inspection remains and is worth keeping.",
            ),
            "ResourceVerdict": ResourceVerdict(
                recommended_drone=replacement,
                ranking=[replacement],
                confidence=0.86,
                reasoning=f"{replacement} carries the thermal payload and has the margin.",
            ),
            "DecisionVerdict": DecisionVerdict(
                action=ActionType.REASSIGN_MISSION,
                drone_id=replacement,
                confidence=0.9,
                reasoning="Hand the remaining work over rather than lose it.",
            ),
        },
        model="scripted-demo",
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def show_fleet(sim, title: str) -> None:
    print(f"\n  {title}")
    for drone in sim.drones.values():
        print(
            f"    {drone.id}  {drone.battery:5.1f}%  {drone.status.value:<20}"
            f"  {drone.current_mission or '-'}"
        )


def show_mission(sim, title: str) -> None:
    mission = sim.get_mission("M001")
    print(
        f"\n  {title:<14} {mission.id} {mission.status.value} on "
        f"{mission.assigned_drone or '-'} at {mission.progress:.0f}%"
        f"  (priority {mission.priority.value}, resume point "
        f"{mission.resume_point or 'none'})"
    )


def show_plan(final) -> None:
    plan = final.get("recovery_plan")
    if plan is None:
        print("\n  PLAN          none — recovery was not entered")
        return
    print(f"\n  PLAN          {plan.failed_drone} -> {plan.replacement_drone}, "
          f"checkpoint {plan.checkpoint_label}")
    for step in plan.steps:
        gate = "non-blocking" if not step.blocking else "required"
        print(f"    {step.index + 1}. {step.action.value:<24} [{gate}]")


def show_steps(result) -> None:
    print("\n  STEPS")
    for step in result.steps:
        print(f"    [{step.status:<9}] {step.action.value:<24} {step.detail[:60]}")


def show_timeline(result) -> None:
    print("\n  TIMELINE")
    for event in result.timeline:
        print(f"    {event.name:<24} {event.detail[:58]}")


def show_result(final) -> None:
    result = final.get("recovery_result")
    if result is None:
        print("\n  RECOVERY      not required")
        return

    print(f"\n  RECOVERY      {result.status.value}")
    print(f"  reason        {result.reason}")
    if result.status is RecoveryStatus.COMPLETED:
        print(f"  progress      {result.progress_before:.0f}% -> {result.progress_after:.0f}% "
              f"(remaining {result.remaining_work:.0f}%)")
        print(f"  resumed from  {result.resume_point}")
    if result.requires_human:
        print("  needs a human yes")


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def scenario_recovered() -> None:
    rule("1. RECOVERED  —  D1 fails at 70%, D2 finishes the remaining 30%")
    sim, incident = failing_world()
    sim.get_drone("D5").battery = 14.0                   # available, short of charge
    sim.set_drone_status("D3", DroneStatus.CHARGING)     # busy on the pad

    show_fleet(sim, "FLEET BEFORE")
    show_mission(sim, "MISSION")
    print(f"\n  INCIDENT      {incident.type.value} / {incident.severity.value} on "
          f"{incident.drone_id}")

    ctx, graph = build_workflow(sim, llm=scripted("D2"))
    final = run_incident(ctx, incident, graph=graph)

    show_plan(final)
    result = final["recovery_result"]
    show_steps(result)
    show_timeline(result)
    show_result(final)

    show_mission(sim, "MISSION AFTER")
    show_fleet(sim, "FLEET AFTER")

    mission = sim.get_mission("M001")
    print(f"\n  D1 -> FAILED          {sim.get_drone('D1').status.value} at "
          f"{sim.get_drone('D1').battery:.0f}%")
    print(f"  M001 -> CHECKPOINT    {result.checkpoint_label} at "
          f"{mission.latest_checkpoint.progress:.0f}%")
    print(f"  {result.replacement_drone} -> REPLACEMENT     chosen from live fleet state")
    print(f"  M001 -> REASSIGNED    previously {mission.previous_drones}")
    print(f"  M001 -> RESUMED       from {mission.resume_point} at {mission.progress:.0f}%, "
          "not from zero")


def scenario_no_replacement() -> None:
    rule("2. NO REPLACEMENT  —  nothing viable, so nothing is forced")
    sim, incident = failing_world()
    for drone_id in ("D2", "D3", "D4", "D5"):
        sim.set_drone_status(drone_id, DroneStatus.MAINTENANCE_REQUIRED)
    before = sim.snapshot()

    show_fleet(sim, "FLEET BEFORE")

    ctx, graph = build_workflow(sim, llm=scripted("D2"))
    final = run_incident(ctx, incident, graph=graph)

    print(f"\n  RESOURCE      recommended: {final['resource_analysis'].recommended_drone}")
    print(f"  DECISION      {final['decision'].action.value}")
    print(f"  reason        {final['decision'].reasoning[:70]}")
    show_plan(final)
    show_mission(sim, "MISSION AFTER")
    print(f"\n  world changed: {sim.snapshot() != before}")
    print("\n  The decision layer was handed a confident proposal to move M001 to")
    print("  D2. D2 is grounded, so the resource analysis recommends nobody and")
    print("  Phase 5's reference check refuses the handover rather than repairing")
    print("  it. No plan is built, no step is authorised, and the mission stays")
    print("  exactly where the incident left it. Forcing a reassignment here")
    print("  would strand the work on a drone that cannot fly it.")


def scenario_second_choice() -> None:
    rule("3. SECOND CHOICE  —  D2 is unavailable, so D5 takes the work")
    sim, incident = failing_world()
    sim.set_drone_status("D2", DroneStatus.MAINTENANCE_REQUIRED)

    show_fleet(sim, "FLEET BEFORE")

    ctx, graph = build_workflow(sim, llm=scripted("D5"))
    final = run_incident(ctx, incident, graph=graph)

    result = final["recovery_result"]
    show_plan(final)
    show_result(final)
    show_mission(sim, "MISSION AFTER")
    print("\n  Nothing in the code names D2 or D5. The replacement is whichever")
    print("  drone the resource scoring finds viable in the fleet as it stands.")


def main() -> None:
    logging.basicConfig(level=logging.WARNING)

    print(SEP)
    print("AeroMind Phase 7 — Mission Recovery and Handover")
    print(SEP)
    print("  Incident -> checkpoint -> replacement -> safety -> reassignment")
    print("  -> resume -> recovery result.")
    print()
    print("  Recovery is a sequence of ordinary proposals. Each step is ruled on")
    print("  by the same deterministic safety engine and carried out by the same")
    print("  tools as any other action — the orchestrator never touches the")
    print("  simulator itself, and no model decides any of it.")

    scenario_recovered()
    scenario_no_replacement()
    scenario_second_choice()

    rule("Summary")
    print("  RECOVERED       checkpoint saved, work handed over, resumed at 70%")
    print("  NO REPLACEMENT  no plan built, nothing moved, escalated instead")
    print("  SECOND CHOICE   replacement chosen from live state, not hard-coded")
    print()
    print("  The mission never restarts from the beginning. That is the whole")
    print("  point: 70% of a HIGH-priority inspection is worth more than the")
    print("  aircraft that happened to be flying it.")


if __name__ == "__main__":
    main()
