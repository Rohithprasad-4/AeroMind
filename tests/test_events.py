"""Phase 1: incident generation and the evidence it carries."""

from __future__ import annotations

import pytest

from app.simulator.events import (
    communication_lost,
    gps_degraded,
    inject_incident,
    obstacle_detected,
    scan_for_incidents,
    unusual_activity,
)
from app.simulator.models import (
    IncidentSeverity,
    IncidentStatus,
    IncidentType,
)
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase1


class TestBatteryScan:
    def test_healthy_fleet_raises_nothing(self, sim: DroneSimulator) -> None:
        assert scan_for_incidents(sim) == []

    def test_warning_band_raises_a_warning(self, sim: DroneSimulator) -> None:
        sim.get_drone("D1").battery = 30.0  # between 20 and 35
        incidents = scan_for_incidents(sim)

        assert len(incidents) == 1
        assert incidents[0].type is IncidentType.LOW_BATTERY
        assert incidents[0].severity is IncidentSeverity.WARNING

    def test_critical_band_raises_a_critical(self, sim: DroneSimulator) -> None:
        sim.get_drone("D1").battery = 12.0
        incidents = scan_for_incidents(sim)

        assert incidents[0].severity is IncidentSeverity.CRITICAL

    def test_repeat_scans_do_not_duplicate_an_open_incident(self, sim: DroneSimulator) -> None:
        sim.get_drone("D1").battery = 30.0
        scan_for_incidents(sim)

        assert scan_for_incidents(sim) == []
        assert len(sim.open_incidents()) == 1

    def test_deterioration_escalates_to_a_new_incident(self, sim: DroneSimulator) -> None:
        """A warning already raised must not mask the drone getting worse."""
        sim.get_drone("D1").battery = 30.0
        scan_for_incidents(sim)

        sim.get_drone("D1").battery = 12.0
        escalated = scan_for_incidents(sim)

        assert len(escalated) == 1
        assert escalated[0].severity is IncidentSeverity.CRITICAL

    def test_resolved_incidents_stop_suppressing_new_ones(self, sim: DroneSimulator) -> None:
        sim.get_drone("D1").battery = 30.0
        first = scan_for_incidents(sim)[0]
        sim.resolve_incident(first.id)

        assert len(scan_for_incidents(sim)) == 1

    def test_ids_are_sequential(self, sim: DroneSimulator) -> None:
        sim.get_drone("D1").battery = 30.0
        sim.get_drone("D2").battery = 10.0
        incidents = scan_for_incidents(sim)

        assert sorted(i.id for i in incidents) == ["INC-0001", "INC-0002"]


class TestEvidence:
    def test_every_incident_carries_a_telemetry_snapshot(self, sim: DroneSimulator) -> None:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 25.0)

        incident = gps_degraded(sim, "D1")

        # Telemetry is rounded to two places on the way into evidence.
        assert incident.evidence["battery"] == pytest.approx(
            sim.get_drone("D1").battery, abs=0.01
        )
        assert incident.evidence["mission_progress"] == pytest.approx(25.0)
        assert incident.evidence["mission_priority"] == "HIGH"
        assert incident.evidence["distance_to_main_dock_km"] > 0
        assert incident.mission_id == "M001"

    def test_caller_evidence_overrides_the_snapshot(self, sim: DroneSimulator) -> None:
        incident = inject_incident(
            sim,
            incident_type=IncidentType.EQUIPMENT_DAMAGE,
            drone_id="D1",
            evidence={"battery": -1.0, "component": "gimbal"},
        )
        assert incident.evidence["battery"] == -1.0
        assert incident.evidence["component"] == "gimbal"

    def test_incidents_start_open(self, sim: DroneSimulator) -> None:
        incident = obstacle_detected(sim, "D1")
        assert incident.status is IncidentStatus.OPEN
        assert incident in sim.open_incidents()


class TestSeverityRules:
    def test_long_silence_is_critical(self, sim: DroneSimulator) -> None:
        assert communication_lost(sim, "D1", silent_seconds=60).severity is IncidentSeverity.CRITICAL

    def test_brief_dropout_is_a_warning(self, sim: DroneSimulator) -> None:
        assert communication_lost(sim, "D1", silent_seconds=10).severity is IncidentSeverity.WARNING

    def test_close_obstacle_is_critical(self, sim: DroneSimulator) -> None:
        assert obstacle_detected(sim, "D1", distance_m=3.0).severity is IncidentSeverity.CRITICAL

    def test_gps_incident_updates_the_health_signal(self, sim: DroneSimulator) -> None:
        gps_degraded(sim, "D1", fix_quality=0.3)
        assert sim.get_drone("D1").health.gps_fix_quality == pytest.approx(0.3)

    def test_visual_events_arrive_with_low_confidence(self, sim: DroneSimulator) -> None:
        """The premise of the Phase 10 scenario: the raw cue is not trustworthy."""
        incident = unusual_activity(sim, "D1", image_path="data/frames/example.jpg")

        assert incident.confidence < 0.5
        assert incident.image_path == "data/frames/example.jpg"

    def test_telemetry_events_arrive_with_high_confidence(self, sim: DroneSimulator) -> None:
        assert communication_lost(sim, "D1").confidence > 0.9


class TestIncidentLifecycle:
    def test_resolution_timestamps_the_incident(self, sim: DroneSimulator) -> None:
        incident = obstacle_detected(sim, "D1")
        sim.advance_clock(5.0)
        sim.resolve_incident(incident.id)

        assert incident.status is IncidentStatus.RESOLVED
        assert incident.resolved_at == sim.now
        assert incident not in sim.open_incidents()

    def test_failed_incidents_also_leave_the_open_list(self, sim: DroneSimulator) -> None:
        incident = obstacle_detected(sim, "D1")
        sim.resolve_incident(incident.id, status=IncidentStatus.FAILED)

        assert sim.open_incidents() == []
