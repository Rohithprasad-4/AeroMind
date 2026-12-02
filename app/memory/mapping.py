"""PHASE 2 — conversion between ORM rows and domain models.

Explicit functions rather than making the Pydantic models ORM-aware. The
domain models from Phase 1 are the vocabulary the agents, the safety engine and
the evaluation harness all speak; making them inherit from a SQLAlchemy base,
or sprout ``from_attributes`` config, would drag persistence concerns into
every one of those layers.

The cost is this module. The benefit is that ``app/simulator/`` still has no
idea a database exists.

One thing deliberately absent: **landing sites are not persisted.** Docks and
safe pads are site infrastructure, surveyed once and changed by an engineer,
not operational state the fleet mutates. They stay in ``data/world_seed.json``
and are loaded from there on boot. The Phase 2 brief lists seven tables and
sites are not among them; adding an eighth would be over-engineering the
schema for data that never changes at runtime.
"""

from __future__ import annotations

from typing import Any

from app.memory.orm import (
    DroneRow,
    IncidentRow,
    MissionCheckpointRow,
    MissionRow,
)
from app.simulator.models import (
    Coordinates,
    Drone,
    DroneCapability,
    DroneHealth,
    Incident,
    Mission,
    MissionCheckpoint,
)

# ---------------------------------------------------------------------------
# Drones
# ---------------------------------------------------------------------------


def drone_to_values(drone: Drone) -> dict[str, Any]:
    """Column values for an insert or update."""
    return {
        "id": drone.id,
        "name": drone.name,
        "status": drone.status,
        "battery": float(drone.battery),
        "latitude": drone.coordinates.latitude,
        "longitude": drone.coordinates.longitude,
        "capabilities": [c.value for c in drone.capabilities],
        "current_mission": drone.current_mission,
        "home_site_id": drone.home_site_id,
        "health": drone.health.model_dump(mode="json"),
        "last_seen": drone.last_seen,
    }


def row_to_drone(row: DroneRow) -> Drone:
    return Drone(
        id=row.id,
        name=row.name,
        battery=row.battery,
        coordinates=Coordinates(latitude=row.latitude, longitude=row.longitude),
        status=row.status,
        capabilities=[DroneCapability(value) for value in row.capabilities],
        current_mission=row.current_mission,
        home_site_id=row.home_site_id,
        last_seen=row.last_seen,
        health=DroneHealth.model_validate(row.health or {}),
    )


# ---------------------------------------------------------------------------
# Missions
# ---------------------------------------------------------------------------


def mission_to_values(mission: Mission) -> dict[str, Any]:
    """Column values for an insert or update.

    ``remaining_work`` is absent on purpose: it is a generated column, and
    PostgreSQL refuses a write to one. That refusal is the guarantee — the
    derived value cannot be set to something that disagrees with ``progress``.
    """
    return {
        "id": mission.id,
        "name": mission.name,
        "priority": mission.priority,
        "status": mission.status,
        "assigned_drone": mission.assigned_drone,
        "progress": float(mission.progress),
        "target_lat": mission.target.latitude,
        "target_lon": mission.target.longitude,
        "required_capabilities": [c.value for c in mission.required_capabilities],
        "estimated_duration_minutes": float(mission.estimated_duration_minutes),
        "deadline": mission.deadline,
        "resume_point": mission.resume_point,
        "previous_drones": list(mission.previous_drones),
        "created_at": mission.created_at,
        "completed_at": mission.completed_at,
    }


def row_to_mission(row: MissionRow, checkpoints: list[MissionCheckpointRow] | None = None) -> Mission:
    rows = checkpoints if checkpoints is not None else list(row.checkpoints)
    return Mission(
        id=row.id,
        name=row.name,
        priority=row.priority,
        status=row.status,
        assigned_drone=row.assigned_drone,
        progress=row.progress,
        target=Coordinates(latitude=row.target_lat, longitude=row.target_lon),
        required_capabilities=[DroneCapability(v) for v in row.required_capabilities],
        estimated_duration_minutes=row.estimated_duration_minutes,
        deadline=row.deadline,
        resume_point=row.resume_point,
        checkpoints=[row_to_checkpoint(cp) for cp in rows],
        created_at=row.created_at,
        completed_at=row.completed_at,
        previous_drones=list(row.previous_drones),
    )


def checkpoint_to_values(mission_id: str, checkpoint: MissionCheckpoint) -> dict[str, Any]:
    return {
        "mission_id": mission_id,
        "label": checkpoint.label,
        "progress": float(checkpoint.progress),
        "latitude": checkpoint.coordinates.latitude,
        "longitude": checkpoint.coordinates.longitude,
        "note": checkpoint.note,
        "created_at": checkpoint.created_at,
    }


def row_to_checkpoint(row: MissionCheckpointRow) -> MissionCheckpoint:
    return MissionCheckpoint(
        label=row.label,
        progress=row.progress,
        coordinates=Coordinates(latitude=row.latitude, longitude=row.longitude),
        created_at=row.created_at,
        note=row.note,
    )


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------


def incident_to_values(incident: Incident) -> dict[str, Any]:
    return {
        "id": incident.id,
        "mission_id": incident.mission_id,
        "drone_id": incident.drone_id,
        "type": incident.type,
        "severity": incident.severity,
        "confidence": float(incident.confidence),
        "status": incident.status,
        "latitude": incident.coordinates.latitude if incident.coordinates else None,
        "longitude": incident.coordinates.longitude if incident.coordinates else None,
        "evidence": incident.evidence,
        "image_path": incident.image_path,
        "detected_at": incident.detected_at,
        "resolved_at": incident.resolved_at,
    }


def row_to_incident(row: IncidentRow) -> Incident:
    coordinates = None
    if row.latitude is not None and row.longitude is not None:
        coordinates = Coordinates(latitude=row.latitude, longitude=row.longitude)
    return Incident(
        id=row.id,
        type=row.type,
        drone_id=row.drone_id,
        mission_id=row.mission_id,
        severity=row.severity,
        confidence=row.confidence,
        status=row.status,
        coordinates=coordinates,
        evidence=dict(row.evidence or {}),
        image_path=row.image_path,
        detected_at=row.detected_at,
        resolved_at=row.resolved_at,
    )
