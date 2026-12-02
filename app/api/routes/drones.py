"""PHASE 14 — the fleet view."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api import services
from app.api.deps import get_runtime
from app.api.runtime import AeroMindRuntime
from app.api.schemas import DroneListResponse, DroneResponse, ErrorResponse

router = APIRouter(prefix="/drones", tags=["drones"])


@router.get(
    "",
    response_model=DroneListResponse,
    summary="List the fleet",
    description=(
        "Every drone with its live state: status, battery, position, payload, "
        "and whether it may be given new work. `assignable_only=true` returns "
        "just the drones the simulator would currently allow to be assigned."
    ),
)
def list_drones(
    runtime: AeroMindRuntime = Depends(get_runtime),
    assignable_only: bool = Query(
        False, description="Only drones that may be given new work right now."
    ),
) -> DroneListResponse:
    drones = sorted(runtime.sim.drones.values(), key=lambda d: d.id)
    if assignable_only:
        drones = [d for d in drones if d.is_assignable]
    return DroneListResponse(
        count=len(drones),
        drones=[
            DroneResponse.from_domain(
                d, maintenance_reason=services.maintenance_reason(runtime, d.id)
            )
            for d in drones
        ],
    )


@router.get(
    "/{drone_id}",
    response_model=DroneResponse,
    summary="One drone",
    description=(
        "Live state for a single drone, including the reason an open "
        "maintenance recommendation is holding it back, when there is one."
    ),
    responses={404: {"model": ErrorResponse, "description": "No such drone."}},
)
def get_drone(
    drone_id: str, runtime: AeroMindRuntime = Depends(get_runtime)
) -> DroneResponse:
    drone = services.get_drone(runtime, drone_id)
    return DroneResponse.from_domain(
        drone, maintenance_reason=services.maintenance_reason(runtime, drone.id)
    )
