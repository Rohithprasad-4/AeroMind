"""Walk the flagship battery scenario through the Phase 1 simulator.

    python scripts/phase1_demo.py

No agents, no LLM, no database — just the state machine, driven by hand. It
exists so you can see the shape of the scenario the rest of the phases will
automate, and so a reviewer can watch the numbers that the safety engine will
later turn into a verdict.

Every decision printed below is currently made by this script. Replacing each
of them with a real component is, in order, Phases 4 through 7.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Run from anywhere without needing the package installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.simulator.events import scan_for_incidents  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402
from app.simulator.simulator import DroneSimulator  # noqa: E402

CHECKPOINT = "ZONE_B_GRID_14"


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def show_fleet(sim: DroneSimulator) -> None:
    for drone in sim.drones.values():
        mission = drone.current_mission or "-"
        print(
            f"  {drone.id:<3} {drone.name:<8} {drone.battery:6.1f}%  "
            f"{drone.status.value:<22} mission={mission}"
        )


def main() -> None:
    sim = build_default_world()

    rule("1. Seeded world")
    show_fleet(sim)
    print(f"\n  Main dock: {sim.main_dock.id} ({sim.main_dock.name})")
    print(f"  Usable safe pads: {[s.id for s in sim.safe_landing_sites()]}")

    rule("2. D1 launches on the high-priority inspection")
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    mission = sim.get_mission("M001")
    print(f"  {mission.id} {mission.name} — {mission.progress:.0f}% done, "
          f"{mission.remaining_work:.0f}% remaining")
    print(f"  D1 battery after transit and on-station work: {sim.get_drone('D1').battery:.1f}%")

    rule("3. The pack fails")
    # A fault, not gradual drain: the scenario needs a drone that is above the
    # critical threshold and still cannot get home.
    sim.get_drone("D1").battery = 28.0
    for incident in scan_for_incidents(sim):
        print(f"  {incident.id}  {incident.type.value}  severity={incident.severity.value} "
              f"confidence={incident.confidence}")
        print(f"          evidence: distance_to_main_dock_km="
              f"{incident.evidence['distance_to_main_dock_km']}, "
              f"mission_progress={incident.evidence['mission_progress']}")

    rule("4. Where can D1 actually get to?")
    drone = sim.get_drone("D1")
    percent_per_km = sim.settings.battery_percent_per_km
    reserve = sim.settings.battery_safety_reserve
    print(f"  Battery {drone.battery:.1f}%, reserve {reserve:.0f}%, "
          f"{percent_per_km:.0f}% per km\n")

    candidates = [sim.main_dock, *sim.safe_landing_sites(usable_only=False)]
    reachable = []
    for site in candidates:
        estimate = drone.can_reach(site, percent_per_km=percent_per_km, reserve=reserve)
        verdict = "REACHABLE" if estimate.feasible else "no"
        print(f"  {site.id:<6} {verdict:<10} {estimate.reason}")
        if estimate.feasible:
            reachable.append(site)

    print(
        "\n  Note D1 is at 28%, comfortably above the 20% 'critical' line, and "
        "still\n  cannot reach the dock. This is why feasibility is calculated "
        "rather than\n  read off a threshold."
    )

    if not reachable:
        print("\n  Nothing is reachable. In Phase 6 this is where the workflow escalates "
              "to a human.")
        return

    chosen = reachable[0]

    rule(f"5. Save the checkpoint and divert to {chosen.id}")
    checkpoint = sim.save_checkpoint("M001", CHECKPOINT, note="battery fault")
    print(f"  Checkpoint {checkpoint.label} at {checkpoint.progress:.0f}% progress")
    sim.return_to_site("D1", chosen.id)
    print(f"  D1 {sim.get_drone('D1').status.value} at {chosen.id}, "
          f"battery {sim.get_drone('D1').battery:.1f}%")
    print(f"  M001 is now {sim.get_mission('M001').status.value}")

    rule("6. Hand the remaining work to a suitable drone")
    required = sim.get_mission("M001").required_capabilities
    print(f"  M001 requires: {[c.value for c in required]}")
    for candidate in sim.available_drones(required_capabilities=required, exclude=["D1"]):
        estimate = candidate.estimate_trip(
            sim.get_mission("M001").target,
            percent_per_km=percent_per_km,
            reserve=reserve,
        )
        print(f"  {candidate.id} battery={candidate.battery:.0f}% -> {estimate.reason}")

    # Phase 4's resource agent replaces this line with a reasoned choice across
    # battery, distance, capability, conflict and remaining work.
    replacement = sim.available_drones(required_capabilities=required, exclude=["D1"])[0]
    print(f"\n  Taking {replacement.id} (first suitable candidate — the resource agent "
          f"will do better)")

    sim.handover_mission("M001", replacement.id)
    sim.resume_mission("M001", CHECKPOINT)
    mission = sim.get_mission("M001")
    print(f"  {mission.id} is {mission.status.value} on {mission.assigned_drone}, "
          f"resumed at {mission.progress:.0f}% — not zero")
    print(f"  Previous drones: {mission.previous_drones}")

    rule("7. Finish the job")
    sim.advance_mission("M001", mission.remaining_work)
    sim.complete_mission("M001")
    print(f"  {mission.id} {mission.status.value} at {mission.completed_at.isoformat()}")
    print()
    show_fleet(sim)

    rule("8. D1 recovers itself")
    if chosen.has_charging:
        sim.charge_battery("D1", 40.0)
        print(f"  Charged at {chosen.id} for 40 min -> {sim.get_drone('D1').battery:.1f}%")
        estimate = sim.get_drone("D1").can_reach(
            sim.main_dock, percent_per_km=percent_per_km, reserve=reserve
        )
        print(f"  Dock: {'REACHABLE' if estimate.feasible else 'still out of reach'} — "
              f"{estimate.reason}")
        if estimate.feasible:
            sim.return_to_site("D1", "MD-01")
            print(f"  D1 is home, battery {sim.get_drone('D1').battery:.1f}%")
    else:
        print(f"  {chosen.id} has no charger. Recovering D1 needs a ground crew — "
              "which is a fact\n  the decision layer should weigh when choosing a pad.")


if __name__ == "__main__":
    main()
