"""Phase 1: state transitions, assignment rules and the seeded world."""

from __future__ import annotations

import pytest

from app.simulator.models import (
    DroneCapability,
    DroneStatus,
    MissionStatus,
    SiteKind,
)
from app.simulator.simulator import (
    DroneSimulator,
    InvalidTransitionError,
    SimulationError,
    UnknownEntityError,
)

pytestmark = pytest.mark.phase1


class TestSeededWorld:
    def test_world_has_one_main_dock(self, sim: DroneSimulator) -> None:
        assert sim.main_dock.kind is SiteKind.MAIN_DOCK
        assert sim.main_dock.has_charging

    def test_all_drones_start_available(self, sim: DroneSimulator) -> None:
        assert {d.status for d in sim.drones.values()} == {DroneStatus.AVAILABLE}

    def test_unusable_sites_are_filtered_out(self, sim: DroneSimulator) -> None:
        usable = {s.id for s in sim.safe_landing_sites()}
        every = {s.id for s in sim.safe_landing_sites(usable_only=False)}

        assert "SL-03" in every and "SL-03" not in usable  # OFFLINE
        assert "SL-04" in every and "SL-04" not in usable  # RESTRICTED

    def test_unknown_ids_raise(self, sim: DroneSimulator) -> None:
        with pytest.raises(UnknownEntityError):
            sim.get_drone("nope")

    def test_world_is_reproducible(self, sim: DroneSimulator, settings) -> None:
        from app.simulator.seed import build_default_world

        assert build_default_world(settings=settings).snapshot() == sim.snapshot()


class TestDroneTransitions:
    def test_legal_transition_is_applied(self, sim: DroneSimulator) -> None:
        sim.set_drone_status("D1", DroneStatus.ASSIGNED)
        assert sim.get_drone("D1").status is DroneStatus.ASSIGNED

    def test_illegal_transition_raises_and_names_the_alternatives(self, sim: DroneSimulator) -> None:
        with pytest.raises(InvalidTransitionError) as exc:
            sim.set_drone_status("D1", DroneStatus.LANDED)

        assert "AVAILABLE -> LANDED" in str(exc.value)
        assert "ASSIGNED" in str(exc.value)

    def test_setting_the_current_status_is_a_no_op(self, sim: DroneSimulator) -> None:
        sim.set_drone_status("D1", DroneStatus.AVAILABLE)
        assert sim.get_drone("D1").status is DroneStatus.AVAILABLE


class TestAssignment:
    def test_assignment_links_drone_and_mission(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")

        assert sim.get_mission("M001").assigned_drone == "D1"
        assert sim.get_drone("D1").current_mission == "M001"
        assert sim.get_drone("D1").status is DroneStatus.ASSIGNED

    def test_capability_shortfall_is_refused(self, sim: DroneSimulator) -> None:
        """D4 has an RGB camera only; M001 needs thermal as well."""
        with pytest.raises(SimulationError, match="lacks capabilities"):
            sim.assign_mission("M001", "D4")

    def test_maintenance_flagged_drone_cannot_be_assigned(self, sim: DroneSimulator) -> None:
        sim.flag_maintenance("D1", reason="test")

        with pytest.raises(SimulationError, match="not assignable"):
            sim.assign_mission("M001", "D1")

    def test_maintenance_flag_removes_drone_from_the_candidate_pool(self, sim: DroneSimulator) -> None:
        before = {d.id for d in sim.available_drones()}
        sim.flag_maintenance("D5", reason="recurring GPS incidents")
        after = {d.id for d in sim.available_drones()}

        assert before - after == {"D5"}

    def test_candidates_can_be_filtered_by_capability(self, sim: DroneSimulator) -> None:
        candidates = {
            d.id for d in sim.available_drones(required_capabilities=[DroneCapability.NIGHT_FLIGHT])
        }
        assert candidates == {"D2"}

    def test_a_flying_drone_cannot_be_flagged_for_maintenance(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")

        with pytest.raises(SimulationError, match="recover it before flagging"):
            sim.flag_maintenance("D1", reason="test")


class TestMissionProgress:
    def test_progress_drains_battery_and_advances_the_clock(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        started_at = sim.now
        battery_before = sim.get_drone("D1").battery

        sim.advance_mission("M001", 50.0)

        mission = sim.get_mission("M001")
        assert mission.progress == pytest.approx(50.0)
        assert mission.remaining_work == pytest.approx(50.0)
        assert sim.get_drone("D1").battery < battery_before
        assert sim.now > started_at

    def test_progress_on_a_mission_nobody_is_flying_is_refused(self, sim: DroneSimulator) -> None:
        with pytest.raises(SimulationError, match="not being worked on"):
            sim.advance_mission("M001", 10.0)

    def test_progress_cannot_go_backwards(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")

        with pytest.raises(SimulationError, match="backwards"):
            sim.advance_mission("M001", -5.0)

    def test_completion_frees_the_drone(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.complete_mission("M001")

        assert sim.get_mission("M001").status is MissionStatus.COMPLETED
        assert sim.get_drone("D1").status is DroneStatus.AVAILABLE
        assert sim.get_drone("D1").current_mission is None


class TestBatteryAndMovement:
    def test_travel_costs_battery_in_proportion_to_distance(self, sim: DroneSimulator) -> None:
        drone = sim.get_drone("D1")
        target = sim.get_mission("M001").target
        distance = drone.coordinates.distance_km(target)

        sim.move_drone("D1", target)

        assert drone.battery == pytest.approx(100.0 - distance * 4.0)
        assert drone.coordinates == target

    def test_battery_floors_at_zero_rather_than_going_negative(self, sim: DroneSimulator) -> None:
        sim.drain_battery("D1", 250.0, reason="test")
        assert sim.get_drone("D1").battery == 0.0

    def test_charging_requires_a_site_that_can_charge(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.return_to_site("D1", "SL-02")  # yard pad, no charger

        with pytest.raises(SimulationError, match="cannot recharge"):
            sim.charge_battery("D1", 30.0)

    def test_charging_tops_up_at_the_site_rate(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.return_to_site("D1", "SL-01")  # rooftop pad, 0.8%/min
        before = sim.get_drone("D1").battery

        sim.charge_battery("D1", 20.0)

        assert sim.get_drone("D1").battery == pytest.approx(before + 16.0)
        assert sim.get_drone("D1").status is DroneStatus.CHARGING

    def test_charging_never_exceeds_full(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.return_to_site("D1", "SL-01")

        sim.charge_battery("D1", 5000.0)

        assert sim.get_drone("D1").battery == 100.0

    def test_returning_to_a_site_interrupts_the_mission(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 30.0)

        sim.return_to_site("D1", "MD-01")

        assert sim.get_drone("D1").status is DroneStatus.LANDED
        assert sim.get_mission("M001").status is MissionStatus.INTERRUPTED
