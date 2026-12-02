"""PHASE 6 — controlled drone tools.

    READ      get_drone_state, get_available_drones
    MUTATING  return_to_main_dock, return_to_safe_location, dispatch_drone

Each mutating tool is one call to a simulator method that already exists. No
new state transitions are invented here: ``return_to_site`` and ``move_drone``
were written in Phase 1 and hold the transition table. A tool that reimplemented
any of that would be a second, subtly different simulator.

Every mutating tool carries ``@mutating(...)``, so it refuses to run without a
spent-once approval from the safety engine. That is the enforcement of

    LLM -> structured action -> safety engine -> tool -> simulator
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from app.graph.state import ActionType, ToolResult
from app.simulator.models import Coordinates, DroneCapability, DroneStatus
from app.tools.base import (
    ToolContext,
    ToolError,
    drone_snapshot,
    mutating,
    read_only,
    require_drone,
    require_site,
    success,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


@read_only
def get_drone_state(ctx: ToolContext, drone_id: str) -> dict[str, Any]:
    """Current state of one drone. Changes nothing."""
    drone = require_drone(ctx, drone_id)
    return {
        **drone_snapshot(ctx, drone.id),
        "name": drone.name,
        "capabilities": [c.value for c in drone.capabilities],
        "is_assignable": drone.is_assignable,
        "last_seen": drone.last_seen.isoformat(),
        "health": drone.health.model_dump(mode="json"),
    }


@read_only
def get_available_drones(
    ctx: ToolContext,
    required_capabilities: Optional[list[str]] = None,
    exclude: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Drones that could take new work, optionally filtered by payload.

    Delegates to ``DroneSimulator.available_drones``, which is the single
    chokepoint that excludes maintenance-flagged aircraft.
    """
    capabilities = [DroneCapability(value) for value in (required_capabilities or [])]
    drones = ctx.sim.available_drones(
        required_capabilities=capabilities or None, exclude=exclude
    )
    return [
        {
            **drone_snapshot(ctx, drone.id),
            "capabilities": [c.value for c in drone.capabilities],
        }
        for drone in drones
    ]


# ---------------------------------------------------------------------------
# Mutating
# ---------------------------------------------------------------------------


@mutating(ActionType.RETURN_TO_MAIN_DOCK)
def return_to_main_dock(ctx: ToolContext, drone_id: str) -> ToolResult:
    """Fly a drone home and land it."""
    drone = require_drone(ctx, drone_id)
    dock = ctx.sim.main_dock

    before = drone.battery
    ctx.sim.return_to_site(drone.id, dock.id)

    return success(
        "return_to_main_dock",
        {"drone_id": drone_id},
        message=(
            f"{drone.id} returned to {dock.id} and landed, "
            f"{before:.1f}% -> {drone.battery:.1f}%"
        ),
        updated_state=drone_snapshot(ctx, drone.id),
    )


@mutating(ActionType.RETURN_TO_SAFE_LOCATION)
def return_to_safe_location(ctx: ToolContext, drone_id: str, location_id: str) -> ToolResult:
    """Divert a drone to a named landing site and land it.

    The site is looked up here even though the safety engine already validated
    it: a tool that trusted its caller's identifiers would be one refactor away
    from landing a drone at a site that has since gone offline.
    """
    drone = require_drone(ctx, drone_id)
    site = require_site(ctx, location_id)

    if not site.is_usable:
        raise ToolError(
            f"{site.id} is not usable right now "
            f"(operational={site.operational_status.value}, "
            f"safety={site.safety_status.value})"
        )

    before = drone.battery
    ctx.sim.return_to_site(drone.id, site.id)

    return success(
        "return_to_safe_location",
        {"drone_id": drone_id, "location_id": location_id},
        message=(
            f"{drone.id} diverted to {site.id} and landed, "
            f"{before:.1f}% -> {drone.battery:.1f}%"
            + ("; the site has charging" if site.has_charging else "; the site has no charging")
        ),
        updated_state={**drone_snapshot(ctx, drone.id), "site_id": site.id},
    )


@mutating(ActionType.DISPATCH_DRONE)
def dispatch_drone(
    ctx: ToolContext,
    drone_id: str,
    latitude: float,
    longitude: float,
) -> ToolResult:
    """Send an additional drone to a location.

    Three existing simulator operations, in order: reserve the aircraft, put it
    in the air, fly it there. The coordinates are resolved deterministically
    before the safety engine sees the proposal — a model never supplies them.
    """
    drone = require_drone(ctx, drone_id)
    if latitude is None or longitude is None:
        raise ToolError("a dispatch needs both a latitude and a longitude")

    destination = Coordinates(latitude=float(latitude), longitude=float(longitude))

    ctx.sim.set_drone_status(drone.id, DroneStatus.ASSIGNED)
    ctx.sim.set_drone_status(drone.id, DroneStatus.ACTIVE)
    ctx.sim.move_drone(drone.id, destination)

    return success(
        "dispatch_drone",
        {"drone_id": drone_id, "latitude": latitude, "longitude": longitude},
        message=(
            f"{drone.id} dispatched to "
            f"({destination.latitude:.4f}, {destination.longitude:.4f}), "
            f"arriving with {drone.battery:.1f}%"
        ),
        updated_state=drone_snapshot(ctx, drone.id),
    )
