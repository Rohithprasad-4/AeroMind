"""Phase 2: the simulator-to-PostgreSQL bridge.

Checklist items 13 and 14 — "simulator state persists correctly" and "mission
handover persists consistently" — plus the two things that make those claims
worth anything: that a failed multi-step operation leaves nothing behind, and
that a restart resumes rather than starts over.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.memory.persistence import StatePersister, load_world
from app.memory.session import UnitOfWork
from app.simulator.events import scan_for_incidents
from app.simulator.models import DroneStatus, IncidentSeverity, MissionStatus
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.db

CHECKPOINT = "ZONE_B_GRID_14"


# --- 13. simulator state persists ------------------------------------------


class TestWriteThrough:
    def test_attaching_saves_the_whole_world(self, persisted_sim, db_factory) -> None:
        sim, _ = persisted_sim

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.count() == len(sim.drones)
            assert len(uow.missions.list()) == len(sim.missions)

    def test_status_change_persists_without_being_asked(
        self, persisted_sim, db_factory
    ) -> None:
        sim, _ = persisted_sim
        sim.assign_mission("M001", "D1")

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("D1").status is DroneStatus.ASSIGNED
            assert uow.drones.get("D1").current_mission == "M001"
            assert uow.missions.get("M001").assigned_drone == "D1"

    def test_battery_change_persists(self, persisted_sim, db_factory) -> None:
        sim, _ = persisted_sim
        sim.drain_battery("D1", 35.0, reason="test")

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("D1").battery == pytest.approx(65.0)

    def test_movement_persists_coordinates(self, persisted_sim, db_factory) -> None:
        sim, _ = persisted_sim
        target = sim.get_mission("M001").target
        sim.move_drone("D1", target)

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("D1").coordinates == target

    def test_mission_progress_persists_and_drives_remaining_work(
        self, persisted_sim, db_factory
    ) -> None:
        sim, _ = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)

        with UnitOfWork(db_factory) as uow:
            assert uow.missions.get("M001").progress == pytest.approx(40.0)
            assert uow.missions.remaining_work("M001") == pytest.approx(60.0)

    def test_incidents_persist_as_they_are_raised(self, persisted_sim, db_factory) -> None:
        sim, _ = persisted_sim
        sim.get_drone("D1").battery = 12.0
        raised = scan_for_incidents(sim)

        with UnitOfWork(db_factory) as uow:
            stored = uow.incidents.get(raised[0].id)

        assert stored is not None
        assert stored.severity is IncidentSeverity.CRITICAL
        assert stored.evidence["trigger"] == "telemetry_threshold"

    def test_checkpoints_persist(self, persisted_sim, db_factory) -> None:
        sim, _ = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.save_checkpoint("M001", CHECKPOINT, note="battery fault")

        with UnitOfWork(db_factory) as uow:
            latest = uow.missions.latest_checkpoint("M001")
            mission = uow.missions.get("M001")

        assert latest.label == CHECKPOINT
        assert latest.progress == pytest.approx(40.0)
        assert latest.note == "battery fault"
        assert mission.resume_point == CHECKPOINT

    def test_maintenance_flag_writes_both_status_and_event(
        self, persisted_sim, db_factory
    ) -> None:
        sim, _ = persisted_sim
        sim.flag_maintenance("D5", reason="recurring GPS incidents")

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("D5").status is DroneStatus.MAINTENANCE_REQUIRED
            events = uow.maintenance.open_events("D5")

        assert len(events) == 1
        assert events[0].reason == "recurring GPS incidents"

    def test_detaching_stops_the_writes(self, persisted_sim, db_factory) -> None:
        """Proves persistence is genuinely optional, not baked into the simulator."""
        sim, persister = persisted_sim
        persister.detach()
        sim.drain_battery("D1", 50.0, reason="test")

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("D1").battery == pytest.approx(100.0)


# --- 14. handover persists consistently ------------------------------------


class TestHandoverTransaction:
    def test_handover_persists_every_part(self, persisted_sim, db_factory) -> None:
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0

        with persister.batch() as write:
            sim.save_checkpoint("M001", CHECKPOINT, note="battery fault")
            sim.return_to_site("D1", "SL-01")
            sim.handover_mission("M001", "D2")
            sim.resume_mission("M001", CHECKPOINT)
            write.recovery(
                mission_id="M001",
                failed_drone="D1",
                replacement_drone="D2",
                resume_point=CHECKPOINT,
                outcome="HANDOVER_COMPLETED",
                recovery_seconds=300.0,
            )

        with UnitOfWork(db_factory) as uow:
            mission = uow.missions.get("M001")
            d1 = uow.drones.get("D1")
            d2 = uow.drones.get("D2")
            recovery = uow.recovery.for_mission("M001")

        assert mission.status is MissionStatus.RESUMED
        assert mission.assigned_drone == "D2"
        assert mission.progress == pytest.approx(40.0)  # resumed, not restarted
        assert mission.resume_point == CHECKPOINT
        assert mission.previous_drones == ["D1"]
        assert d1.current_mission is None
        assert d2.current_mission == "M001"
        assert d2.status is DroneStatus.ACTIVE
        assert len(recovery) == 1
        assert recovery[0].outcome == "HANDOVER_COMPLETED"

    def test_a_failed_batch_writes_nothing_at_all(self, persisted_sim, db_factory) -> None:
        """The reason the batch exists.

        The recovery row references an incident that does not exist, so the
        COMMIT fails. Everything else in the same batch — the checkpoint, the
        reassignment, both drones — must go with it. A half-applied handover
        would leave the database claiming a mission belongs to a drone that
        never took it.
        """
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)

        with UnitOfWork(db_factory) as uow:
            battery_before = uow.drones.get("D1").battery
            assert uow.missions.get("M001").assigned_drone == "D1"

        with pytest.raises((IntegrityError, DBAPIError)):
            with persister.batch() as write:
                sim.save_checkpoint("M001", CHECKPOINT)
                sim.interrupt_mission("M001")
                sim.handover_mission("M001", "D2")
                sim.drain_battery("D1", 20.0, reason="test")
                write.recovery(
                    incident_id="INC-DOES-NOT-EXIST",
                    mission_id="M001",
                    outcome="HANDOVER_COMPLETED",
                )

        with UnitOfWork(db_factory) as uow:
            mission = uow.missions.get("M001")
            assert mission.assigned_drone == "D1"
            assert mission.resume_point is None
            assert mission.checkpoints == []
            assert uow.drones.get("D1").battery == pytest.approx(battery_before)
            assert uow.recovery.for_mission("M001") == []

    def test_batches_cannot_nest(self, persisted_sim) -> None:
        _, persister = persisted_sim
        with pytest.raises(RuntimeError, match="already open"):
            with persister.batch():
                with persister.batch():
                    pass

    def test_batch_writes_only_once_per_entity(self, persisted_sim, db_factory) -> None:
        """Twenty changes to one drone become one row, not twenty."""
        sim, persister = persisted_sim
        with persister.batch():
            for _ in range(20):
                sim.drain_battery("D1", 1.0, reason="test")

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("D1").battery == pytest.approx(80.0)
            assert uow.drones.count() == len(sim.drones)


# --- 10. restarting does not erase state -----------------------------------


class TestRestartSurvival:
    def test_a_fresh_process_sees_the_same_fleet(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.save_checkpoint("M001", CHECKPOINT)

        # Simulate a restart: throw the in-memory world away entirely.
        persister.detach()
        reloaded = load_world(settings=settings, factory=db_factory)

        assert set(reloaded.drones) == set(sim.drones)
        for drone_id, original in sim.drones.items():
            restored = reloaded.get_drone(drone_id)
            assert restored.battery == pytest.approx(original.battery)
            assert restored.status is original.status
            assert restored.coordinates == original.coordinates
            assert restored.current_mission == original.current_mission
            assert restored.capabilities == original.capabilities

        mission = reloaded.get_mission("M001")
        assert mission.status is MissionStatus.ACTIVE
        assert mission.progress == pytest.approx(40.0)
        assert mission.resume_point == CHECKPOINT
        assert [c.label for c in mission.checkpoints] == [CHECKPOINT]

    def test_a_reloaded_world_can_carry_on_recovering(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """The real test of a restart: can the recovery still be finished?"""
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        sim.save_checkpoint("M001", CHECKPOINT)
        sim.return_to_site("D1", "SL-01")
        persister.detach()

        reloaded = load_world(settings=settings, factory=db_factory)
        StatePersister(db_factory).attach(reloaded, save_now=False)

        reloaded.handover_mission("M001", "D2")
        reloaded.resume_mission("M001", CHECKPOINT)
        reloaded.advance_mission("M001", 60.0)
        reloaded.complete_mission("M001")

        with UnitOfWork(db_factory) as uow:
            mission = uow.missions.get("M001")

        assert mission.status is MissionStatus.COMPLETED
        assert mission.progress == pytest.approx(100.0)
        assert mission.previous_drones == ["D1"]

    def test_incident_ids_continue_rather_than_collide(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, persister = persisted_sim
        sim.get_drone("D1").battery = 12.0
        first = scan_for_incidents(sim)[0]
        assert first.id == "INC-0001"
        persister.detach()

        reloaded = load_world(settings=settings, factory=db_factory)
        StatePersister(db_factory).attach(reloaded, save_now=False)
        reloaded.get_drone("D2").battery = 10.0
        second = scan_for_incidents(reloaded)[0]

        assert second.id == "INC-0002"
        with UnitOfWork(db_factory) as uow:
            assert len(uow.incidents.list()) == 2

    def test_the_clock_does_not_go_backwards(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 50.0)
        persister.detach()

        reloaded = load_world(settings=settings, factory=db_factory)

        assert reloaded.now >= sim.now - timedelta(seconds=1)
