"""PHASE 6 — the individual safety checks.

One small function per check, each returning a :class:`SafetyCheck` with its
own name and a detail string an operator can read. Splitting them out keeps
:mod:`app.safety.engine` a list of which checks apply to which action, rather
than a single function with forty branches — which section 32 of the Phase 6
brief rules out, and which would be untestable in isolation anyway.

**Every value here comes from the simulator.** A check never reads a figure out
of the decision the LLM produced; it looks the drone up and computes. That is
the difference between "the model said D3 has enough battery" and "D3 has 72%,
the trip costs 51%, the reserve is 15%, 72 >= 66, so it passes".

**Nothing here is reimplemented.** Battery feasibility is ``Drone.can_reach``
and ``Drone.estimate_trip``; capability is ``Drone.has_capabilities``;
availability is ``Drone.is_assignable``; reachable sites come from
``app.graph.facts``. A second, subtly different implementation of battery
physics inside the safety engine would be the worst possible bug in this
system, because it would fail silently and only in the cases that matter.
"""

from __future__ import annotations

from typing import Iterable, Optional

from app.config import Settings
from app.graph.state import SafetyCheck
from app.simulator.models import (
    Coordinates,
    Drone,
    DroneStatus,
    Mission,
    MissionStatus,
)
from app.simulator.simulator import WORKING_MISSION_STATES, DroneSimulator


def ok(name: str, detail: str) -> SafetyCheck:
    return SafetyCheck(name=name, passed=True, detail=detail)


def fail(name: str, detail: str) -> SafetyCheck:
    return SafetyCheck(name=name, passed=False, detail=detail)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def required_argument(name: str, value: Optional[str]) -> SafetyCheck:
    """An action that needs an identifier must have been given one."""
    if value:
        return ok(f"{name}_present", f"{name}={value}")
    return fail(f"{name}_present", f"{name} is required for this action but was not supplied")


# ---------------------------------------------------------------------------
# Drones
# ---------------------------------------------------------------------------


def drone_exists(sim: DroneSimulator, drone_id: Optional[str]) -> SafetyCheck:
    if not drone_id:
        return fail("drone_exists", "no drone was named")
    if drone_id not in sim.drones:
        return fail("drone_exists", f"{drone_id} is not in the fleet")
    return ok("drone_exists", f"{drone_id} is in the fleet")


def drone_is_operational(sim: DroneSimulator, drone_id: str) -> SafetyCheck:
    """Flyable at all: not grounded for maintenance, and not flat."""
    drone = sim.get_drone(drone_id)
    if drone.status is DroneStatus.MAINTENANCE_REQUIRED:
        return fail(
            "drone_is_operational",
            f"{drone_id} is flagged MAINTENANCE_REQUIRED and is excluded from operations",
        )
    if drone.battery <= 0:
        return fail("drone_is_operational", f"{drone_id} has a flat battery")
    return ok(
        "drone_is_operational",
        f"{drone_id} is {drone.status.value} at {drone.battery:.1f}%",
    )


def drone_is_assignable(sim: DroneSimulator, drone_id: str) -> SafetyCheck:
    """Free to take new work. Stricter than operational."""
    drone = sim.get_drone(drone_id)
    if not drone.is_assignable:
        return fail(
            "drone_is_assignable",
            f"{drone_id} is {drone.status.value} and cannot take new work",
        )
    return ok("drone_is_assignable", f"{drone_id} is {drone.status.value} and free")


def drone_has_capabilities(
    sim: DroneSimulator,
    drone_id: str,
    required: Iterable,
) -> SafetyCheck:
    drone = sim.get_drone(drone_id)
    required = list(required)
    if not required:
        return ok("drone_has_capabilities", "the mission requires no specific payload")
    if drone.has_capabilities(required):
        return ok(
            "drone_has_capabilities",
            f"{drone_id} carries {[c.value for c in required]}",
        )
    missing = sorted(set(required) - set(drone.capabilities))
    return fail(
        "drone_has_capabilities",
        f"{drone_id} is missing {[c.value for c in missing]}",
    )


def battery_floor(settings: Settings, drone: Drone) -> SafetyCheck:
    """A replacement must start with a working margin, not just a positive one.

    ``min_replacement_battery`` exists in configuration precisely so this is a
    stated policy rather than a number hidden in a condition.
    """
    floor = settings.min_replacement_battery
    if drone.battery >= floor:
        return ok(
            "replacement_battery_floor",
            f"{drone.id} at {drone.battery:.1f}% meets the {floor:.0f}% floor for new work",
        )
    return fail(
        "replacement_battery_floor",
        f"{drone.id} at {drone.battery:.1f}% is below the {floor:.0f}% floor for new work",
    )


def no_resource_conflict(
    sim: DroneSimulator,
    drone_id: str,
    mission_id: Optional[str],
) -> SafetyCheck:
    """Taking this drone must not strand work it is already committed to."""
    drone = sim.get_drone(drone_id)
    if not drone.current_mission or drone.current_mission == mission_id:
        return ok("no_resource_conflict", f"{drone_id} is not committed elsewhere")

    other = sim.get_mission(drone.current_mission)
    return fail(
        "no_resource_conflict",
        f"{drone_id} is already assigned to {other.id} "
        f"({other.priority.value}, {other.progress:.0f}% done)",
    )


# ---------------------------------------------------------------------------
# Sites and reachability
# ---------------------------------------------------------------------------


def site_exists(sim: DroneSimulator, site_id: Optional[str]) -> SafetyCheck:
    if not site_id:
        return fail("site_exists", "no landing site was named")
    if site_id not in sim.sites:
        return fail("site_exists", f"{site_id} is not a known site")
    return ok("site_exists", f"{site_id} is a known site")


def site_is_usable(sim: DroneSimulator, site_id: str) -> SafetyCheck:
    """Operational and safety-approved, right now."""
    site = sim.get_site(site_id)
    if not site.is_usable:
        return fail(
            "site_is_usable",
            f"{site_id} is not usable (operational={site.operational_status.value}, "
            f"safety={site.safety_status.value})",
        )
    return ok("site_is_usable", f"{site_id} is operational and safety-approved")


def site_is_reachable(
    sim: DroneSimulator,
    settings: Settings,
    drone_id: str,
    site_id: str,
) -> SafetyCheck:
    """The check the whole design rests on.

    ``Drone.can_reach`` is the same function the resource agent and the
    evaluation harness use. The resulting ``FeasibilityEstimate`` is attached
    to the check so a rejection carries its own arithmetic.
    """
    drone = sim.get_drone(drone_id)
    site = sim.get_site(site_id)
    estimate = drone.can_reach(
        site,
        percent_per_km=settings.battery_percent_per_km,
        reserve=settings.battery_safety_reserve,
    )
    return SafetyCheck(
        name="site_is_reachable",
        passed=estimate.feasible,
        detail=f"{drone_id} -> {site_id}: {estimate.reason}",
        estimate=estimate,
    )


def destination_is_reachable(
    sim: DroneSimulator,
    settings: Settings,
    drone_id: str,
    destination: Coordinates,
    *,
    label: str = "destination",
) -> SafetyCheck:
    """Reachability for a point that is not a landing site."""
    drone = sim.get_drone(drone_id)
    estimate = drone.estimate_trip(
        destination,
        percent_per_km=settings.battery_percent_per_km,
        reserve=settings.battery_safety_reserve,
    )
    return SafetyCheck(
        name="destination_is_reachable",
        passed=estimate.feasible,
        detail=f"{drone_id} -> {label}: {estimate.reason}",
        estimate=estimate,
    )


def can_finish_and_recover(
    sim: DroneSimulator,
    settings: Settings,
    drone_id: str,
    mission: Mission,
) -> SafetyCheck:
    """Reaching the work is not enough; it has to get home afterwards.

    The question a naive "has enough battery to get there" check misses, and
    the one that decides whether a handover actually helps or just moves the
    problem to a second aircraft.
    """
    drone = sim.get_drone(drone_id)
    checkpoint = mission.latest_checkpoint
    destination = checkpoint.coordinates if checkpoint else mission.target

    outbound = drone.estimate_trip(
        destination,
        percent_per_km=settings.battery_percent_per_km,
        reserve=settings.battery_safety_reserve,
    )
    work_cost = mission.remaining_minutes * settings.battery_percent_per_minute_hover
    return_leg = destination.distance_km(sim.main_dock.coordinates)
    return_cost = (
        return_leg * settings.battery_percent_per_km + sim.main_dock.approach_battery_cost
    )
    remaining = outbound.battery_on_arrival - work_cost - return_cost
    feasible = remaining >= settings.battery_safety_reserve

    detail = (
        f"{drone_id}: {outbound.battery_required:.1f}% to reach the work, "
        f"{work_cost:.1f}% to finish it, {return_cost:.1f}% to recover; "
        f"{remaining:.1f}% would remain against a "
        f"{settings.battery_safety_reserve:.0f}% reserve"
    )
    return SafetyCheck(
        name="can_finish_and_recover",
        passed=feasible,
        detail=detail,
        estimate=outbound,
    )


# ---------------------------------------------------------------------------
# Missions
# ---------------------------------------------------------------------------


def mission_exists(sim: DroneSimulator, mission_id: Optional[str]) -> SafetyCheck:
    if not mission_id:
        return fail("mission_exists", "no mission was named")
    if mission_id not in sim.missions:
        return fail("mission_exists", f"{mission_id} is not a known mission")
    return ok("mission_exists", f"{mission_id} is a known mission")


def mission_in_status(
    sim: DroneSimulator,
    mission_id: str,
    allowed: Iterable[MissionStatus],
    *,
    name: str = "mission_status",
) -> SafetyCheck:
    mission = sim.get_mission(mission_id)
    allowed = list(allowed)
    if mission.status in allowed:
        return ok(name, f"{mission_id} is {mission.status.value}")
    return fail(
        name,
        f"{mission_id} is {mission.status.value}; this action needs it to be one of "
        f"{[s.value for s in allowed]}",
    )


def mission_is_being_worked(sim: DroneSimulator, mission_id: str) -> SafetyCheck:
    return mission_in_status(
        sim, mission_id, WORKING_MISSION_STATES, name="mission_is_being_worked"
    )


def mission_has_checkpoint(sim: DroneSimulator, mission_id: str) -> SafetyCheck:
    """No checkpoint means a handover or resume would restart from zero.

    The simulator refuses that outright; the engine refuses it earlier, with an
    explanation, so the rejection is legible instead of being an exception from
    three layers down.
    """
    mission = sim.get_mission(mission_id)
    if mission.resume_point and mission.checkpoints:
        return ok(
            "mission_has_checkpoint",
            f"{mission_id} can resume from {mission.resume_point} "
            f"({mission.latest_checkpoint.progress:.0f}% done)",
        )
    return fail(
        "mission_has_checkpoint",
        f"{mission_id} has no saved checkpoint; resuming or handing it over would "
        "restart it from the beginning",
    )


def resume_point_matches(sim: DroneSimulator, mission_id: str, resume_point: Optional[str]) -> SafetyCheck:
    """If a resume point was named, it must be the one that is saved."""
    mission = sim.get_mission(mission_id)
    if resume_point is None:
        return ok("resume_point_matches", f"resuming from the saved {mission.resume_point}")
    if resume_point == mission.resume_point:
        return ok("resume_point_matches", f"{resume_point} is the saved checkpoint")
    return fail(
        "resume_point_matches",
        f"asked to resume from {resume_point!r} but the saved checkpoint is "
        f"{mission.resume_point!r}",
    )


def mission_is_assigned_to(sim: DroneSimulator, mission_id: str, drone_id: str) -> SafetyCheck:
    mission = sim.get_mission(mission_id)
    if mission.assigned_drone == drone_id:
        return ok("mission_is_assigned_to", f"{mission_id} is assigned to {drone_id}")
    return fail(
        "mission_is_assigned_to",
        f"{mission_id} is assigned to {mission.assigned_drone or 'nobody'}, not {drone_id}",
    )


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------


def incident_exists(sim: DroneSimulator, incident_id: Optional[str]) -> SafetyCheck:
    if not incident_id:
        return fail("incident_exists", "no incident was named")
    if incident_id not in sim.incidents:
        return fail("incident_exists", f"{incident_id} is not a known incident")
    return ok("incident_exists", f"{incident_id} is a known incident")
