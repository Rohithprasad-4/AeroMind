"""Run the flagship scenario with persistence on, then restart and resume.

    python scripts/init_db.py --reset
    python scripts/phase2_demo.py

Phase 1's demo showed the scenario in memory. This one shows the same scenario
writing through to PostgreSQL as it goes, performs the handover inside a single
transaction, then throws the in-memory world away and rebuilds it from the
database — which is the whole claim of Phase 2.

Needs a database. It says so and stops if there isn't one; it does not quietly
pretend to have saved anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.memory import StatePersister, UnitOfWork, check_connection, load_world  # noqa: E402
from app.simulator.events import scan_for_incidents  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402

CHECKPOINT = "ZONE_B_GRID_14"


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> None:
    if not check_connection():
        print(
            "No database reachable.\n"
            "  docker compose up -d postgres\n"
            "  python scripts/init_db.py --reset",
            file=sys.stderr,
        )
        raise SystemExit(1)

    rule("1. Seed the world and attach persistence")
    sim = build_default_world()
    persister = StatePersister().attach(sim)
    with UnitOfWork() as uow:
        print(f"  {uow.drones.count()} drones and {len(uow.missions.list())} missions in PostgreSQL")

    rule("2. Fly the mission — every change writes through")
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    with UnitOfWork() as uow:
        drone = uow.drones.get("D1")
        mission = uow.missions.get("M001")
        print(f"  D1 in PostgreSQL: {drone.status.value}, battery {drone.battery:.1f}%")
        print(f"  M001 in PostgreSQL: {mission.status.value}, progress {mission.progress:.0f}%")
        print(f"  remaining_work (generated column): {uow.missions.remaining_work('M001'):.0f}%")

    rule("3. The pack fails — the incident is persisted as it is raised")
    sim.get_drone("D1").battery = 28.0
    incident = scan_for_incidents(sim)[0]
    with UnitOfWork() as uow:
        stored = uow.incidents.get(incident.id)
        print(f"  {stored.id}  {stored.type.value}  {stored.severity.value}")
        print(f"  evidence stored as JSONB: {sorted(stored.evidence)[:4]} ...")

    rule("4. Recover, in ONE transaction")
    print("  save checkpoint -> divert to SL-01 -> hand M001 to D2 -> resume -> record recovery")
    with persister.batch() as write:
        sim.save_checkpoint("M001", CHECKPOINT, note="battery fault")
        sim.return_to_site("D1", "SL-01")
        sim.handover_mission("M001", "D2")
        sim.resume_mission("M001", CHECKPOINT)
        write.recovery(
            incident_id=incident.id,
            mission_id="M001",
            failed_drone="D1",
            replacement_drone="D2",
            resume_point=CHECKPOINT,
            outcome="HANDOVER_COMPLETED",
            recovery_seconds=300.0,
        )
    print("  committed")

    with UnitOfWork() as uow:
        mission = uow.missions.get("M001")
        recovery = uow.recovery.for_mission("M001")[0]
        print(f"  M001 -> {mission.status.value} on {mission.assigned_drone}, "
              f"progress {mission.progress:.0f}% (resumed, not restarted)")
        print(f"  recovery_history: {recovery.outcome}, resume_point {recovery.resume_point}")

    rule("5. Restart — throw the in-memory world away")
    persister.detach()
    del sim

    reloaded = load_world()
    StatePersister().attach(reloaded, save_now=False)
    print(f"  clock restored to {reloaded.now.isoformat()}")
    for drone in reloaded.drones.values():
        print(f"  {drone.id:<3} {drone.battery:6.1f}%  {drone.status.value:<22} "
              f"mission={drone.current_mission or '-'}")

    mission = reloaded.get_mission("M001")
    print(f"\n  M001 {mission.status.value}, progress {mission.progress:.0f}%, "
          f"resume point {mission.resume_point}")
    print(f"  checkpoints: {[c.label for c in mission.checkpoints]}")

    rule("6. Finish the mission in the reloaded world")
    reloaded.advance_mission("M001", mission.remaining_work)
    reloaded.complete_mission("M001")
    with UnitOfWork() as uow:
        mission = uow.missions.get("M001")
        print(f"  M001 {mission.status.value} at {mission.completed_at.isoformat()}")
        print(f"  previous drones: {mission.previous_drones}")
        print(f"  remaining_work: {uow.missions.remaining_work('M001'):.0f}%")


if __name__ == "__main__":
    main()
