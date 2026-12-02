"""Incident generation.

Two ways an incident reaches the system:

* :func:`scan_for_incidents` — the simulator noticing something itself, the way
  a telemetry watchdog would. Today that means battery thresholds; it is the
  only condition the simulator can observe without being told.
* :func:`inject_incident` — a scenario (or the API in Phase 14) declaring that
  something happened. GPS degradation, lost comms, an obstacle, a failed motor:
  none of these are derivable from the state we keep, so they are injected.

The severity and confidence set here are *first impressions*, deliberately
crude — a threshold and a fixed number. The perception agent (Phase 4) is the
component that is supposed to be good at this, and it can only demonstrate that
if it is given something rough to improve on. If this module were clever, the
perception agent would have nothing to do.
"""

from __future__ import annotations

from typing import Optional

from app.simulator.models import (
    Coordinates,
    Incident,
    IncidentSeverity,
    IncidentType,
)
from app.simulator.simulator import DroneSimulator

# Confidence the simulator attaches to each kind of raw event. Telemetry
# thresholds are near-certain; a visual cue is not, which is exactly why the
# unusual-activity path ends up at the VLM and often at a human (Phase 10).
RAW_EVENT_CONFIDENCE: dict[IncidentType, float] = {
    IncidentType.LOW_BATTERY: 0.99,
    IncidentType.GPS_DEGRADED: 0.9,
    IncidentType.COMMUNICATION_LOST: 0.95,
    IncidentType.OBSTACLE_DETECTED: 0.7,
    IncidentType.DRONE_FAILURE: 0.85,
    IncidentType.EQUIPMENT_DAMAGE: 0.6,
    IncidentType.UNUSUAL_ACTIVITY: 0.45,
}


def inject_incident(
    sim: DroneSimulator,
    *,
    incident_type: IncidentType,
    drone_id: str,
    severity: IncidentSeverity = IncidentSeverity.WARNING,
    confidence: Optional[float] = None,
    evidence: Optional[dict] = None,
    image_path: Optional[str] = None,
    coordinates: Optional[Coordinates] = None,
) -> Incident:
    """Create and record an incident against a drone.

    Returns the recorded incident so a scenario can hand it straight to the
    workflow. Note that injecting an incident does *not* change drone status —
    deciding what to do about it is the system's job, not the event's.
    """
    drone = sim.get_drone(drone_id)
    incident = Incident(
        id=sim.next_incident_id(),
        type=incident_type,
        drone_id=drone_id,
        mission_id=drone.current_mission,
        severity=severity,
        confidence=confidence if confidence is not None else RAW_EVENT_CONFIDENCE[incident_type],
        coordinates=coordinates or drone.coordinates,
        evidence=_with_telemetry(sim, drone_id, evidence or {}),
        image_path=image_path,
        detected_at=sim.now,
    )
    return sim.record_incident(incident)


def _with_telemetry(sim: DroneSimulator, drone_id: str, evidence: dict) -> dict:
    """Attach the telemetry snapshot every incident should carry.

    The perception agent is only as good as its evidence. Bundling state at
    detection time means the agent reasons about the world as it was when the
    event fired, not as it is by the time the workflow gets round to it.
    """
    drone = sim.get_drone(drone_id)
    telemetry = {
        "battery": round(drone.battery, 2),
        "drone_status": drone.status.value,
        "latitude": drone.coordinates.latitude,
        "longitude": drone.coordinates.longitude,
        "current_mission": drone.current_mission,
        "observed_at": sim.now.isoformat(),
    }
    if drone.current_mission:
        mission = sim.get_mission(drone.current_mission)
        telemetry["mission_progress"] = round(mission.progress, 2)
        telemetry["mission_priority"] = mission.priority.value
        telemetry["mission_remaining_work"] = round(mission.remaining_work, 2)

    distance_to_dock = drone.coordinates.distance_km(sim.main_dock.coordinates)
    telemetry["distance_to_main_dock_km"] = round(distance_to_dock, 3)

    # Caller-supplied evidence wins: a scenario describing a specific failure
    # knows more than this generic snapshot does.
    return {**telemetry, **evidence}


def battery_severity(battery: float, sim: DroneSimulator) -> Optional[IncidentSeverity]:
    """Classify a battery level, or ``None`` when it is nothing to report."""
    settings = sim.settings
    if battery <= settings.battery_critical_threshold:
        return IncidentSeverity.CRITICAL
    if battery <= settings.battery_warning_threshold:
        return IncidentSeverity.WARNING
    return None


def scan_for_incidents(sim: DroneSimulator) -> list[Incident]:
    """Raise incidents for any condition the simulator can see for itself.

    Idempotent within a severity band: a drone already carrying an open battery
    incident at the same severity will not generate a duplicate on the next
    scan. Without that, a long mission would bury the workflow in identical
    events, and the evaluation harness would count the same incident many
    times over.
    """
    raised: list[Incident] = []

    for drone in sim.drones.values():
        severity = battery_severity(drone.battery, sim)
        if severity is None:
            continue
        if _has_open_battery_incident(sim, drone.id, severity):
            continue

        incident = inject_incident(
            sim,
            incident_type=IncidentType.LOW_BATTERY,
            drone_id=drone.id,
            severity=severity,
            evidence={
                "threshold_crossed": (
                    sim.settings.battery_critical_threshold
                    if severity is IncidentSeverity.CRITICAL
                    else sim.settings.battery_warning_threshold
                ),
                "trigger": "telemetry_threshold",
            },
        )
        raised.append(incident)

    return raised


def _has_open_battery_incident(
    sim: DroneSimulator,
    drone_id: str,
    severity: IncidentSeverity,
) -> bool:
    return any(
        incident.drone_id == drone_id
        and incident.type is IncidentType.LOW_BATTERY
        and incident.severity is severity
        for incident in sim.open_incidents()
    )


# ---------------------------------------------------------------------------
# Convenience builders for the evaluation scenarios (Phase 12)
#
# Thin wrappers, but they keep scenario files readable: a scenario says
# "comms_lost(sim, 'D1')" rather than assembling an evidence dict inline.
# ---------------------------------------------------------------------------


def gps_degraded(sim: DroneSimulator, drone_id: str, *, fix_quality: float = 0.35) -> Incident:
    """GPS fix has deteriorated. Position estimates are no longer trustworthy."""
    drone = sim.get_drone(drone_id)
    drone.health.gps_fix_quality = fix_quality
    return inject_incident(
        sim,
        incident_type=IncidentType.GPS_DEGRADED,
        drone_id=drone_id,
        severity=IncidentSeverity.WARNING if fix_quality > 0.2 else IncidentSeverity.CRITICAL,
        evidence={"fix_quality": fix_quality, "satellites": 4, "hdop": 6.2},
    )


def communication_lost(sim: DroneSimulator, drone_id: str, *, silent_seconds: int = 45) -> Incident:
    """Telemetry link has gone quiet.

    Severity rises with the silence: a short dropout is a warning, a long one
    means the drone is flying on its own last instruction.
    """
    return inject_incident(
        sim,
        incident_type=IncidentType.COMMUNICATION_LOST,
        drone_id=drone_id,
        severity=IncidentSeverity.CRITICAL if silent_seconds >= 30 else IncidentSeverity.WARNING,
        evidence={"silent_seconds": silent_seconds, "last_rssi_dbm": -94},
    )


def obstacle_detected(sim: DroneSimulator, drone_id: str, *, distance_m: float = 12.0) -> Incident:
    return inject_incident(
        sim,
        incident_type=IncidentType.OBSTACLE_DETECTED,
        drone_id=drone_id,
        severity=IncidentSeverity.CRITICAL if distance_m < 8 else IncidentSeverity.WARNING,
        evidence={"distance_m": distance_m, "sensor": "forward_lidar", "bearing_deg": 12},
    )


def drone_failure(sim: DroneSimulator, drone_id: str, *, subsystem: str = "motor_3") -> Incident:
    return inject_incident(
        sim,
        incident_type=IncidentType.DRONE_FAILURE,
        drone_id=drone_id,
        severity=IncidentSeverity.CRITICAL,
        evidence={"subsystem": subsystem, "error_code": "ESC_OVERTEMP"},
    )


def equipment_damage(sim: DroneSimulator, drone_id: str, *, component: str = "gimbal") -> Incident:
    return inject_incident(
        sim,
        incident_type=IncidentType.EQUIPMENT_DAMAGE,
        drone_id=drone_id,
        severity=IncidentSeverity.WARNING,
        evidence={"component": component, "symptom": "payload feed intermittent"},
    )


def unusual_activity(
    sim: DroneSimulator,
    drone_id: str,
    *,
    image_path: str,
    note: str = "motion in restricted area",
) -> Incident:
    """A visual cue worth a second look.

    Low confidence by design. This is the incident that has to travel through
    the VLM (Phase 10) before anyone acts on it — the whole point of the
    scenario is that the raw event is not trustworthy enough to dispatch
    drones on, and the system has to establish that for itself.
    """
    return inject_incident(
        sim,
        incident_type=IncidentType.UNUSUAL_ACTIVITY,
        drone_id=drone_id,
        severity=IncidentSeverity.WARNING,
        image_path=image_path,
        evidence={"note": note, "source": "onboard_camera_keyframe"},
    )
