"""Phase 1: the mechanics the flagship battery-recovery scenario needs.

No agents here yet — this is the simulator half of section 13 of the
specification. It proves that the moves the decision layer will want to make
in Phase 7 are actually available to it, and that the one outcome the design
forbids (restarting a mission from zero after a handover) cannot happen by
accident.
"""

from __future__ import annotations

import pytest

from app.simulator.models import DroneStatus, MissionStatus
from app.simulator.simulator import DroneSimulator, SimulationError

pytestmark = pytest.mark.phase1

CHECKPOINT = "ZONE_B_GRID_14"


@pytest.fixture
def stranded(sim: DroneSimulator) -> DroneSimulator:
    """D1 is 40% through the high-priority inspection with a failing pack.

    28% is chosen deliberately: it is *above* the 20% critical threshold and
    still not enough to get home. A system built on 'battery < 20% -> land'
    would see nothing wrong here.
    """
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    return sim


class TestReachability:
    def test_main_dock_is_out_of_reach(self, stranded: DroneSimulator) -> None:
        estimate = stranded.get_drone("D1").can_reach(
            stranded.main_dock,
            percent_per_km=stranded.settings.battery_percent_per_km,
            reserve=stranded.settings.battery_safety_reserve,
        )
        assert not estimate.feasible

    def test_exactly_one_safe_pad_is_reachable(self, stranded: DroneSimulator) -> None:
        drone = stranded.get_drone("D1")
        reachable = [
            site.id
            for site in stranded.safe_landing_sites()
            if drone.can_reach(
                site,
                percent_per_km=stranded.settings.battery_percent_per_km,
                reserve=stranded.settings.battery_safety_reserve,
            ).feasible
        ]
        assert reachable == ["SL-01"]

    def test_the_drone_is_above_the_critical_threshold(self, stranded: DroneSimulator) -> None:
        """Guards the premise of this whole fixture against a config change."""
        assert stranded.get_drone("D1").battery > stranded.settings.battery_critical_threshold


class TestSafeLandingAndSelfRecovery:
    def test_drone_lands_charges_and_returns_to_the_dock(self, stranded: DroneSimulator) -> None:
        stranded.save_checkpoint("M001", CHECKPOINT)
        stranded.return_to_site("D1", "SL-01")

        assert stranded.get_drone("D1").status is DroneStatus.LANDED
        assert stranded.get_mission("M001").status is MissionStatus.INTERRUPTED

        stranded.charge_battery("D1", 40.0)
        charged = stranded.get_drone("D1").battery
        assert charged > 28.0

        # With charge aboard, the dock is reachable again.
        estimate = stranded.get_drone("D1").can_reach(
            stranded.main_dock,
            percent_per_km=stranded.settings.battery_percent_per_km,
            reserve=stranded.settings.battery_safety_reserve,
        )
        assert estimate.feasible

        stranded.return_to_site("D1", "MD-01")
        assert stranded.get_drone("D1").coordinates == stranded.main_dock.coordinates


class TestHandover:
    def test_replacement_resumes_from_the_checkpoint(self, stranded: DroneSimulator) -> None:
        stranded.save_checkpoint("M001", CHECKPOINT)
        stranded.return_to_site("D1", "SL-01")

        stranded.handover_mission("M001", "D2")
        mission = stranded.get_mission("M001")

        assert mission.status is MissionStatus.RECOVERING
        assert mission.assigned_drone == "D2"
        assert mission.previous_drones == ["D1"]
        assert stranded.get_drone("D1").current_mission is None

        stranded.resume_mission("M001", CHECKPOINT)

        assert mission.status is MissionStatus.RESUMED
        assert mission.progress == pytest.approx(40.0)  # NOT zero
        assert stranded.get_drone("D2").status is DroneStatus.ACTIVE

    def test_replacement_finishes_the_mission(self, stranded: DroneSimulator) -> None:
        stranded.save_checkpoint("M001", CHECKPOINT)
        stranded.return_to_site("D1", "SL-01")
        stranded.handover_mission("M001", "D2")
        stranded.resume_mission("M001", CHECKPOINT)
        stranded.advance_mission("M001", 60.0)
        stranded.complete_mission("M001")

        mission = stranded.get_mission("M001")
        assert mission.status is MissionStatus.COMPLETED
        assert mission.progress == pytest.approx(100.0)
        assert stranded.get_drone("D2").status is DroneStatus.AVAILABLE

    def test_handover_without_a_checkpoint_is_refused(self, stranded: DroneSimulator) -> None:
        """The guard against silently restarting a mission from zero."""
        stranded.return_to_site("D1", "SL-01")
        assert stranded.get_mission("M001").resume_point is None

        with pytest.raises(SimulationError, match="restart it from zero"):
            stranded.handover_mission("M001", "D2")

    def test_resuming_from_the_wrong_checkpoint_is_refused(self, stranded: DroneSimulator) -> None:
        stranded.save_checkpoint("M001", CHECKPOINT)
        stranded.return_to_site("D1", "SL-01")
        stranded.handover_mission("M001", "D2")

        with pytest.raises(SimulationError, match="Resume point mismatch"):
            stranded.resume_mission("M001", "ZONE_A_GRID_01")

    def test_replacement_must_carry_the_required_payload(self, stranded: DroneSimulator) -> None:
        """D3 has lidar and a spotlight but no thermal camera."""
        stranded.save_checkpoint("M001", CHECKPOINT)
        stranded.return_to_site("D1", "SL-01")

        with pytest.raises(SimulationError, match="lacks"):
            stranded.handover_mission("M001", "D3")

    def test_handover_needs_an_interrupted_mission(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.save_checkpoint("M001", CHECKPOINT)

        with pytest.raises(SimulationError, match="handover needs an"):
            sim.handover_mission("M001", "D2")

    def test_no_suitable_replacement_leaves_the_mission_interrupted(
        self, stranded: DroneSimulator
    ) -> None:
        """Every thermal-capable drone is unavailable, so recovery has nowhere to go."""
        stranded.save_checkpoint("M001", CHECKPOINT)
        stranded.return_to_site("D1", "SL-01")
        stranded.flag_maintenance("D2", reason="test")
        stranded.flag_maintenance("D5", reason="test")

        required = stranded.get_mission("M001").required_capabilities
        candidates = stranded.available_drones(
            required_capabilities=required,
            exclude=["D1"],
        )

        assert candidates == []
        assert stranded.get_mission("M001").status is MissionStatus.INTERRUPTED


class TestCheckpoints:
    def test_checkpoint_records_position_and_progress(self, stranded: DroneSimulator) -> None:
        checkpoint = stranded.save_checkpoint("M001", CHECKPOINT, note="battery critical")

        assert checkpoint.label == CHECKPOINT
        assert checkpoint.progress == pytest.approx(40.0)
        assert checkpoint.coordinates == stranded.get_drone("D1").coordinates
        assert stranded.get_mission("M001").resume_point == CHECKPOINT

    def test_checkpoints_accumulate_in_order(self, stranded: DroneSimulator) -> None:
        stranded.save_checkpoint("M001", "ZONE_B_GRID_12")
        stranded.save_checkpoint("M001", CHECKPOINT)

        labels = [c.label for c in stranded.get_mission("M001").checkpoints]
        assert labels == ["ZONE_B_GRID_12", CHECKPOINT]
        assert stranded.get_mission("M001").latest_checkpoint.label == CHECKPOINT
