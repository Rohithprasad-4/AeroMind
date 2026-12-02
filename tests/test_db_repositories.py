"""Phase 2: repositories against a real PostgreSQL database.

These are integration tests. They talk to PostgreSQL, they commit, and they
skip with a reason rather than pass when no database is reachable — a mocked
database test proves the mock works, not the schema.

Covers the Phase 2 checklist items 1-12.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.memory.repository import clear_all
from app.memory.session import UnitOfWork
from app.simulator.events import gps_degraded, unusual_activity
from app.simulator.models import (
    DroneStatus,
    IncidentStatus,
    IncidentType,
    MissionStatus,
)
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.db


# --- 1. connection ---------------------------------------------------------


class TestConnection:
    def test_database_answers(self, db_engine) -> None:
        with db_engine.connect() as connection:
            assert connection.execute(text("SELECT 1")).scalar() == 1

    def test_migrations_created_every_table(self, db_engine) -> None:
        expected = {
            "drones",
            "missions",
            "mission_checkpoints",
            "incidents",
            "decisions",
            "actions",
            "recovery_history",
            "maintenance_events",
        }
        with db_engine.connect() as connection:
            found = {
                row[0]
                for row in connection.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                )
            }
        assert expected.issubset(found)

    def test_alembic_stamped_at_head(self, db_engine) -> None:
        """Proves the schema came from the migrations, not from create_all.

        Compared against the migration directory's own head rather than a
        literal revision id. Same guarantee, and a stronger one: it also
        catches a database stamped at an older revision than the code expects,
        instead of needing an edit every time a phase adds a migration.
        """
        from pathlib import Path as _Path

        from alembic.config import Config
        from alembic.script import ScriptDirectory

        root = _Path(__file__).resolve().parents[1]
        config = Config(str(root / "alembic.ini"))
        config.set_main_option("script_location", str(root / "migrations"))
        expected = ScriptDirectory.from_config(config).get_current_head()

        with db_engine.connect() as connection:
            version = connection.execute(text("SELECT version_num FROM alembic_version")).scalar()

        assert version == expected


# --- 2, 3, 4. drones -------------------------------------------------------


class TestDroneRepository:
    def test_create_and_retrieve(self, db_factory, sim: DroneSimulator) -> None:
        original = sim.get_drone("D1")

        with UnitOfWork(db_factory) as uow:
            uow.drones.create(original)

        with UnitOfWork(db_factory) as uow:
            loaded = uow.drones.get("D1")

        assert loaded is not None
        assert loaded.id == original.id
        assert loaded.name == original.name
        assert loaded.battery == pytest.approx(original.battery)
        assert loaded.capabilities == original.capabilities
        assert loaded.coordinates == original.coordinates
        assert loaded.status is original.status

    def test_missing_drone_returns_none(self, db_factory) -> None:
        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("NOPE") is None

    def test_update_battery(self, db_factory, sim: DroneSimulator) -> None:
        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))

        with UnitOfWork(db_factory) as uow:
            uow.drones.update_battery("D1", 41.5)

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("D1").battery == pytest.approx(41.5)

    def test_upsert_overwrites_rather_than_duplicating(
        self, db_factory, sim: DroneSimulator
    ) -> None:
        drone = sim.get_drone("D1")

        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert(drone)

        drone.battery = 22.0
        drone.status = DroneStatus.WARNING

        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert(drone)

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.count() == 1
            reloaded = uow.drones.get("D1")

        assert reloaded.battery == pytest.approx(22.0)
        assert reloaded.status is DroneStatus.WARNING

    def test_list_filters_by_status(self, db_factory, sim: DroneSimulator) -> None:
        sim.flag_maintenance("D5", reason="test")
        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert_many(list(sim.drones.values()))

        with UnitOfWork(db_factory) as uow:
            flagged = uow.drones.list(status=DroneStatus.MAINTENANCE_REQUIRED)
            available = uow.drones.list(status=DroneStatus.AVAILABLE)

        assert [d.id for d in flagged] == ["D5"]
        assert "D5" not in {d.id for d in available}

    def test_health_survives_the_round_trip(self, db_factory, sim: DroneSimulator) -> None:
        """JSONB, so a nested structure must come back intact, not stringified."""
        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D5"))

        with UnitOfWork(db_factory) as uow:
            health = uow.drones.get("D5").health

        assert health.motor_vibration_index == pytest.approx(0.62)
        assert health.charge_cycles == 380

    def test_battery_check_constraint_is_enforced(self, db_factory, sim: DroneSimulator) -> None:
        """The database refuses impossible state even if the app lets it through."""
        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))

        with pytest.raises((IntegrityError, DBAPIError)):
            with UnitOfWork(db_factory) as uow:
                uow.session.execute(text("UPDATE drones SET battery = 150 WHERE id = 'D1'"))

    def test_status_check_constraint_rejects_an_unknown_value(
        self, db_factory, sim: DroneSimulator
    ) -> None:
        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))

        with pytest.raises((IntegrityError, DBAPIError)):
            with UnitOfWork(db_factory) as uow:
                uow.session.execute(text("UPDATE drones SET status = 'TELEPORTING' WHERE id = 'D1'"))


# --- 5, 6. missions --------------------------------------------------------


class TestMissionRepository:
    def test_create_and_retrieve(self, db_factory, sim: DroneSimulator) -> None:
        with UnitOfWork(db_factory) as uow:
            uow.missions.create(sim.get_mission("M001"))

        with UnitOfWork(db_factory) as uow:
            loaded = uow.missions.get("M001")

        assert loaded.name == "Zone B perimeter inspection"
        assert loaded.priority.value == "HIGH"
        assert loaded.required_capabilities == sim.get_mission("M001").required_capabilities
        assert loaded.target == sim.get_mission("M001").target

    def test_assign_links_both_sides(self, db_factory, sim: DroneSimulator) -> None:
        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))
            uow.missions.create(sim.get_mission("M001"))

        with UnitOfWork(db_factory) as uow:
            uow.missions.assign("M001", "D1")

        with UnitOfWork(db_factory) as uow:
            assert uow.missions.get("M001").assigned_drone == "D1"
            assert uow.drones.get("D1").current_mission == "M001"

    def test_reassign_clears_the_previous_holder(self, db_factory, sim: DroneSimulator) -> None:
        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert_many([sim.get_drone("D1"), sim.get_drone("D2")])
            uow.missions.create(sim.get_mission("M001"))
            uow.missions.assign("M001", "D1")

        with UnitOfWork(db_factory) as uow:
            uow.missions.assign("M001", "D2")

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.get("D1").current_mission is None
            assert uow.drones.get("D2").current_mission == "M001"

    def test_remaining_work_is_computed_by_postgres(
        self, db_factory, sim: DroneSimulator
    ) -> None:
        """The generated column: it cannot disagree with progress.

        Nothing in the application writes remaining_work — there is no column
        in the insert at all. PostgreSQL derives it, so a partial write cannot
        leave the two out of step.
        """
        with UnitOfWork(db_factory) as uow:
            uow.missions.create(sim.get_mission("M001"))
            uow.missions.update_progress("M001", 37.5)

        with UnitOfWork(db_factory) as uow:
            assert uow.missions.remaining_work("M001") == pytest.approx(62.5)

        with UnitOfWork(db_factory) as uow:
            uow.missions.update_progress("M001", 100.0)

        with UnitOfWork(db_factory) as uow:
            assert uow.missions.remaining_work("M001") == pytest.approx(0.0)

    def test_generated_column_cannot_be_written_to(self, db_factory, sim: DroneSimulator) -> None:
        with UnitOfWork(db_factory) as uow:
            uow.missions.create(sim.get_mission("M001"))

        with pytest.raises((IntegrityError, DBAPIError)):
            with UnitOfWork(db_factory) as uow:
                uow.session.execute(text("UPDATE missions SET remaining_work = 5 WHERE id='M001'"))

    def test_checkpoints_are_ordered_and_latest_wins(
        self, db_factory, sim: DroneSimulator
    ) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 20.0)
        first = sim.save_checkpoint("M001", "ZONE_B_GRID_12")
        sim.advance_mission("M001", 20.0)
        second = sim.save_checkpoint("M001", "ZONE_B_GRID_14")

        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))
            uow.missions.create(sim.get_mission("M001"))

        with UnitOfWork(db_factory) as uow:
            loaded = uow.missions.get("M001")
            latest = uow.missions.latest_checkpoint("M001")

        assert [c.label for c in loaded.checkpoints] == [first.label, second.label]
        assert latest.label == "ZONE_B_GRID_14"
        assert latest.progress == pytest.approx(second.progress)
        assert loaded.resume_point == "ZONE_B_GRID_14"

    def test_missions_filter_by_status(self, db_factory, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")

        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert_many(list(sim.drones.values()))
            for mission in sim.missions.values():
                uow.missions.upsert(mission)

        with UnitOfWork(db_factory) as uow:
            active = uow.missions.list(status=MissionStatus.ACTIVE)
            pending = uow.missions.list(status=MissionStatus.PENDING)

        assert [m.id for m in active] == ["M001"]
        assert {m.id for m in pending} == {"M002", "M003"}


# --- 7, 8. incidents -------------------------------------------------------


class TestIncidentRepository:
    def test_create_and_retrieve_with_evidence(self, db_factory, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 25.0)
        incident = gps_degraded(sim, "D1", fix_quality=0.31)

        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))
            uow.missions.create(sim.get_mission("M001"))
            uow.incidents.create(incident)

        with UnitOfWork(db_factory) as uow:
            loaded = uow.incidents.get(incident.id)

        assert loaded.type is IncidentType.GPS_DEGRADED
        assert loaded.drone_id == "D1"
        assert loaded.mission_id == "M001"
        assert loaded.confidence == pytest.approx(incident.confidence)
        # JSONB round trip, including the nested telemetry snapshot.
        assert loaded.evidence["fix_quality"] == pytest.approx(0.31)
        assert loaded.evidence["mission_priority"] == "HIGH"
        assert loaded.coordinates == incident.coordinates

    def test_image_path_survives(self, db_factory, sim: DroneSimulator) -> None:
        incident = unusual_activity(sim, "D1", image_path="data/frames/keyframe_07.jpg")

        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))
            uow.incidents.create(incident)

        with UnitOfWork(db_factory) as uow:
            assert uow.incidents.get(incident.id).image_path == "data/frames/keyframe_07.jpg"

    def test_status_moves_on_one_row(self, db_factory, sim: DroneSimulator) -> None:
        incident = gps_degraded(sim, "D1")

        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))
            uow.incidents.create(incident)

        sim.resolve_incident(incident.id)

        with UnitOfWork(db_factory) as uow:
            uow.incidents.upsert(incident)

        with UnitOfWork(db_factory) as uow:
            loaded = uow.incidents.get(incident.id)
            assert len(uow.incidents.list()) == 1

        assert loaded.status is IncidentStatus.RESOLVED
        assert loaded.resolved_at is not None

    def test_count_recent_serves_the_maintenance_query(
        self, db_factory, sim: DroneSimulator
    ) -> None:
        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert_many(list(sim.drones.values()))

        for _ in range(3):
            incident = gps_degraded(sim, "D5")
            sim.advance_clock(60)
            with UnitOfWork(db_factory) as uow:
                uow.incidents.create(incident)

        with UnitOfWork(db_factory) as uow:
            count = uow.incidents.count_recent(
                "D5",
                IncidentType.GPS_DEGRADED,
                since=sim.now - timedelta(days=30),
            )
            other = uow.incidents.count_recent(
                "D1",
                IncidentType.GPS_DEGRADED,
                since=sim.now - timedelta(days=30),
            )

        assert count == 3
        assert other == 0

    def test_similar_past_incidents_returns_decision_and_outcome(
        self, db_factory, sim: DroneSimulator
    ) -> None:
        """The Phase 9 memory query, working over Phase 2 tables."""
        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert_many(list(sim.drones.values()))
            uow.missions.upsert(sim.get_mission("M001"))

        past = gps_degraded(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.incidents.create(past)
            decision = uow.decisions.create(
                incident_id=past.id,
                action="return_to_main_dock",
                reason="fix quality too low for precision survey",
                confidence=0.82,
                selected_drone="D1",
            )
            uow.actions.create(
                decision_id=decision.id,
                tool_name="return_to_main_dock",
                status="SUCCEEDED",
            )
            uow.recovery.record(
                incident_id=past.id,
                mission_id="M001",
                failed_drone="D1",
                outcome="SELF_RECOVERED",
                recovery_seconds=412.0,
            )

        sim.advance_clock(600)
        current = gps_degraded(sim, "D2")

        with UnitOfWork(db_factory) as uow:
            precedents = uow.incidents.similar_past_incidents(current)

        assert len(precedents) == 1
        assert precedents[0]["action"] == "return_to_main_dock"
        assert precedents[0]["outcome"] == "SELF_RECOVERED"
        assert precedents[0]["recovery_seconds"] == pytest.approx(412.0)

    def test_an_incident_is_not_its_own_precedent(
        self, db_factory, sim: DroneSimulator
    ) -> None:
        incident = gps_degraded(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.drones.create(sim.get_drone("D1"))
            uow.incidents.create(incident)

        with UnitOfWork(db_factory) as uow:
            assert uow.incidents.similar_past_incidents(incident) == []


# --- 9, 10, 11, 12. history tables ----------------------------------------


class TestHistoryRepositories:
    @pytest.fixture
    def seeded(self, db_factory, sim: DroneSimulator):
        """A drone, a mission and an incident to hang history off."""
        incident = gps_degraded(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert_many(list(sim.drones.values()))
            uow.missions.upsert(sim.get_mission("M001"))
            uow.incidents.create(incident)
        return incident

    def test_create_decision(self, db_factory, seeded) -> None:
        with UnitOfWork(db_factory) as uow:
            row = uow.decisions.create(
                incident_id=seeded.id,
                action="reassign_mission",
                arguments={"mission_id": "M001", "drone_id": "D2"},
                reason="D1 cannot complete the remaining survey on a degraded fix",
                confidence=0.74,
                selected_drone="D2",
                safety_verdict="APPROVED",
                safety_checks={"battery": "ok", "capability": "ok"},
                rag_sources=["gps_failure_sop", "mission_operations"],
            )
            decision_id = row.id

        with UnitOfWork(db_factory) as uow:
            loaded = uow.decisions.get(decision_id)

        assert loaded.action == "reassign_mission"
        assert loaded.arguments["drone_id"] == "D2"
        assert loaded.safety_verdict == "APPROVED"
        assert loaded.rag_sources == ["gps_failure_sop", "mission_operations"]

    def test_create_action_linked_to_its_decision(self, db_factory, seeded) -> None:
        with UnitOfWork(db_factory) as uow:
            decision = uow.decisions.create(
                incident_id=seeded.id,
                action="return_to_main_dock",
                reason="nearest usable site",
                confidence=0.9,
            )
            uow.actions.create(
                decision_id=decision.id,
                tool_name="return_to_main_dock",
                arguments={"drone_id": "D1"},
                status="SUCCEEDED",
                result={"battery_on_arrival": 31.2},
            )
            decision_id = decision.id

        with UnitOfWork(db_factory) as uow:
            actions = uow.actions.for_decision(decision_id)

        assert len(actions) == 1
        assert actions[0].tool_name == "return_to_main_dock"
        assert actions[0].result["battery_on_arrival"] == pytest.approx(31.2)

    def test_action_requires_a_real_decision(self, db_factory, seeded) -> None:
        """The foreign key, doing its job."""
        with pytest.raises((IntegrityError, DBAPIError)):
            with UnitOfWork(db_factory) as uow:
                uow.actions.create(decision_id=999_999, tool_name="pause_mission", status="OK")

    def test_create_recovery_history(self, db_factory, seeded) -> None:
        with UnitOfWork(db_factory) as uow:
            uow.recovery.record(
                incident_id=seeded.id,
                mission_id="M001",
                failed_drone="D1",
                replacement_drone="D2",
                resume_point="ZONE_B_GRID_14",
                outcome="HANDOVER_COMPLETED",
                recovery_seconds=318.5,
            )

        with UnitOfWork(db_factory) as uow:
            rows = uow.recovery.for_mission("M001")
            failures = uow.recovery.count_for_drone("D1")

        assert len(rows) == 1
        assert rows[0].replacement_drone == "D2"
        assert rows[0].resume_point == "ZONE_B_GRID_14"
        assert failures == 1

    def test_create_maintenance_event(self, db_factory, seeded) -> None:
        with UnitOfWork(db_factory) as uow:
            row = uow.maintenance.create(
                drone_id="D5",
                reason="three GPS incidents in 30 days",
                severity="WARNING",
                evidence={"incident_count": 3, "window_days": 30},
            )
            event_id = row.id

        with UnitOfWork(db_factory) as uow:
            events = uow.maintenance.open_events("D5")

        assert len(events) == 1
        assert events[0].id == event_id
        assert events[0].evidence["incident_count"] == 3
        assert events[0].resolved_at is None

    def test_resolving_a_maintenance_event_closes_it(self, db_factory, seeded, sim) -> None:
        with UnitOfWork(db_factory) as uow:
            event_id = uow.maintenance.create(
                drone_id="D5", reason="test", severity="WARNING"
            ).id

        with UnitOfWork(db_factory) as uow:
            uow.maintenance.resolve(event_id, sim.now)

        with UnitOfWork(db_factory) as uow:
            assert uow.maintenance.open_events("D5") == []


class TestClearAll:
    def test_removes_everything_children_first(self, db_factory, sim: DroneSimulator) -> None:
        incident = gps_degraded(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.drones.upsert_many(list(sim.drones.values()))
            uow.missions.upsert(sim.get_mission("M001"))
            uow.incidents.create(incident)
            decision = uow.decisions.create(
                incident_id=incident.id, action="pause_mission", reason="t", confidence=0.5
            )
            uow.actions.create(decision_id=decision.id, tool_name="pause_mission", status="OK")

        with UnitOfWork(db_factory) as uow:
            clear_all(uow.session)

        with UnitOfWork(db_factory) as uow:
            assert uow.drones.count() == 0
            assert uow.missions.list() == []
            assert uow.incidents.list() == []
