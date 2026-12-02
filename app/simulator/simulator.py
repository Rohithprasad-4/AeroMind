"""The deterministic drone simulator.

This is *not* a flight simulator. There is no physics engine, no wind model and
no flight controller. It is a state machine over drones, missions and landing
sites that moves only when something asks it to, and moves the same way every
time. That determinism is the point: the evaluation harness (Phase 12) has to
be able to replay scenario 14 a hundred times and get the same answer, or the
metrics mean nothing.

Everything the agents will later do goes through this object. The LLM never
touches it — tools (Phase 6) call these methods, and only after the safety
engine has approved the action.

Illegal state transitions raise rather than being silently coerced. If the
decision layer ever tries to launch a drone that is already landed, that is a
bug in the decision layer and it should be loud.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

from app.config import Settings, get_settings
from app.simulator.models import (
    Coordinates,
    Drone,
    DroneCapability,
    DroneStatus,
    Incident,
    IncidentStatus,
    LandingSite,
    Mission,
    MissionCheckpoint,
    MissionStatus,
    SiteKind,
)

logger = logging.getLogger(__name__)

# A fixed epoch so that a freshly built world is byte-identical between runs.
DEFAULT_EPOCH = datetime(2026, 1, 1, 8, 0, 0, tzinfo=timezone.utc)

# PHASE 2. A listener is called after every state change, with an event name
# and the objects involved. It is how persistence attaches to the simulator
# without the simulator importing SQLAlchemy, knowing what a session is, or
# changing any of its own logic.
#
# Events emitted:
#   drone_changed        drone=Drone
#   mission_changed      mission=Mission
#   checkpoint_saved     mission=Mission, checkpoint=MissionCheckpoint
#   incident_recorded    incident=Incident
#   incident_resolved    incident=Incident
#   maintenance_flagged  drone=Drone, reason=str
#
# Exceptions from a listener are deliberately NOT swallowed. A write that
# silently fails would leave the database disagreeing with the fleet, and the
# first anyone would know of it is a recovery decision made on stale state.
Listener = Callable[[str, dict[str, Any]], None]


class SimulationError(RuntimeError):
    """Raised when an action is impossible in the current world state."""


class UnknownEntityError(SimulationError):
    """Raised when an id does not exist."""


class InvalidTransitionError(SimulationError):
    """Raised when a state change is not permitted from the current state."""


# ---------------------------------------------------------------------------
# Legal state transitions
#
# Written out explicitly rather than inferred, so that "can a WARNING drone be
# sent to a safe pad?" is answered by reading a table instead of tracing code.
# ---------------------------------------------------------------------------

DRONE_TRANSITIONS: dict[DroneStatus, set[DroneStatus]] = {
    DroneStatus.AVAILABLE: {
        DroneStatus.ASSIGNED,
        DroneStatus.CHARGING,
        DroneStatus.WARNING,
        DroneStatus.MAINTENANCE_REQUIRED,
    },
    DroneStatus.ASSIGNED: {
        DroneStatus.ACTIVE,
        DroneStatus.AVAILABLE,
        DroneStatus.WARNING,
        DroneStatus.MAINTENANCE_REQUIRED,
    },
    DroneStatus.ACTIVE: {
        DroneStatus.WARNING,
        DroneStatus.RETURNING,
        DroneStatus.LANDED,
        DroneStatus.AVAILABLE,
        DroneStatus.MAINTENANCE_REQUIRED,
    },
    DroneStatus.WARNING: {
        DroneStatus.ACTIVE,
        DroneStatus.RETURNING,
        DroneStatus.LANDED,
        DroneStatus.AVAILABLE,
        DroneStatus.MAINTENANCE_REQUIRED,
    },
    DroneStatus.RETURNING: {
        DroneStatus.LANDED,
        DroneStatus.CHARGING,
        DroneStatus.AVAILABLE,
        DroneStatus.WARNING,
        DroneStatus.MAINTENANCE_REQUIRED,
    },
    DroneStatus.LANDED: {
        DroneStatus.CHARGING,
        DroneStatus.RETURNING,
        DroneStatus.AVAILABLE,
        DroneStatus.MAINTENANCE_REQUIRED,
    },
    DroneStatus.CHARGING: {
        DroneStatus.AVAILABLE,
        DroneStatus.RETURNING,
        DroneStatus.WARNING,
        DroneStatus.MAINTENANCE_REQUIRED,
    },
    DroneStatus.MAINTENANCE_REQUIRED: {
        DroneStatus.AVAILABLE,
        DroneStatus.CHARGING,
    },
}

MISSION_TRANSITIONS: dict[MissionStatus, set[MissionStatus]] = {
    MissionStatus.PENDING: {MissionStatus.ACTIVE, MissionStatus.INTERRUPTED},
    MissionStatus.ACTIVE: {
        MissionStatus.INTERRUPTED,
        MissionStatus.COMPLETED,
    },
    MissionStatus.INTERRUPTED: {
        MissionStatus.RECOVERING,
        MissionStatus.ACTIVE,
        MissionStatus.COMPLETED,
    },
    MissionStatus.RECOVERING: {
        MissionStatus.RESUMED,
        MissionStatus.INTERRUPTED,
    },
    MissionStatus.RESUMED: {
        MissionStatus.COMPLETED,
        MissionStatus.INTERRUPTED,
    },
    MissionStatus.COMPLETED: set(),
}

# Mission states in which work is actually being done.
WORKING_MISSION_STATES = {MissionStatus.ACTIVE, MissionStatus.RESUMED}


class DroneSimulator:
    """In-memory world state plus the operations that may change it.

    Phase 2 will mirror this state into PostgreSQL; the simulator stays the
    authority on *how* state may change, and the database becomes the record
    of what it changed to.
    """

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        epoch: datetime = DEFAULT_EPOCH,
    ) -> None:
        self.settings = settings or get_settings()
        self.now = epoch
        self.drones: dict[str, Drone] = {}
        self.missions: dict[str, Mission] = {}
        self.sites: dict[str, LandingSite] = {}
        self.incidents: dict[str, Incident] = {}
        self._incident_seq = 0
        # PHASE 2. Empty by default, so Phase 1 behaviour is unchanged.
        self.listeners: list[Listener] = []

    # -- change notification (Phase 2) --------------------------------------

    def add_listener(self, listener: Listener) -> Listener:
        """Register a callback fired after every state change."""
        self.listeners.append(listener)
        return listener

    def remove_listener(self, listener: Listener) -> None:
        if listener in self.listeners:
            self.listeners.remove(listener)

    def _emit(self, event: str, **payload: Any) -> None:
        for listener in self.listeners:
            listener(event, payload)

    def _touch_drone(self, drone: Drone) -> Drone:
        self._emit("drone_changed", drone=drone)
        return drone

    def _touch_mission(self, mission: Mission) -> Mission:
        self._emit("mission_changed", mission=mission)
        return mission

    # -- construction -------------------------------------------------------

    def add_drone(self, drone: Drone) -> Drone:
        if drone.id in self.drones:
            raise SimulationError(f"Drone {drone.id} already exists.")
        self.drones[drone.id] = drone
        return self._touch_drone(drone)

    def add_mission(self, mission: Mission) -> Mission:
        if mission.id in self.missions:
            raise SimulationError(f"Mission {mission.id} already exists.")
        self.missions[mission.id] = mission
        return self._touch_mission(mission)

    def add_site(self, site: LandingSite) -> LandingSite:
        if site.id in self.sites:
            raise SimulationError(f"Site {site.id} already exists.")
        self.sites[site.id] = site
        return site

    # -- lookups ------------------------------------------------------------

    def get_drone(self, drone_id: str) -> Drone:
        try:
            return self.drones[drone_id]
        except KeyError as exc:
            raise UnknownEntityError(f"No such drone: {drone_id}") from exc

    def get_mission(self, mission_id: str) -> Mission:
        try:
            return self.missions[mission_id]
        except KeyError as exc:
            raise UnknownEntityError(f"No such mission: {mission_id}") from exc

    def get_site(self, site_id: str) -> LandingSite:
        try:
            return self.sites[site_id]
        except KeyError as exc:
            raise UnknownEntityError(f"No such site: {site_id}") from exc

    def get_incident(self, incident_id: str) -> Incident:
        try:
            return self.incidents[incident_id]
        except KeyError as exc:
            raise UnknownEntityError(f"No such incident: {incident_id}") from exc

    @property
    def main_dock(self) -> LandingSite:
        """The primary charging dock.

        Exactly one is expected; a world with none is a seeding error, and one
        with several would make "return to the dock" ambiguous.
        """
        docks = [s for s in self.sites.values() if s.kind is SiteKind.MAIN_DOCK]
        if len(docks) != 1:
            raise SimulationError(f"Expected exactly one main dock, found {len(docks)}.")
        return docks[0]

    def available_drones(
        self,
        *,
        required_capabilities: Optional[Iterable[DroneCapability]] = None,
        exclude: Optional[Iterable[str]] = None,
    ) -> list[Drone]:
        """Drones that may be given new work, newest state first filtered.

        This is the single chokepoint the resource agent (Phase 4) uses, which
        is why a MAINTENANCE_REQUIRED drone disappears from consideration the
        moment the maintenance agent flags it — see ``Drone.is_assignable``.
        """
        excluded = set(exclude or ())
        required = list(required_capabilities or ())
        return [
            drone
            for drone in self.drones.values()
            if drone.is_assignable
            and drone.id not in excluded
            and (not required or drone.has_capabilities(required))
        ]

    def safe_landing_sites(self, *, usable_only: bool = True) -> list[LandingSite]:
        sites = [s for s in self.sites.values() if s.kind is SiteKind.SAFE_LANDING]
        return [s for s in sites if s.is_usable] if usable_only else sites

    # -- clock --------------------------------------------------------------

    def advance_clock(self, minutes: float) -> datetime:
        """Move the world clock forward. Nothing else happens implicitly."""
        self.now = self.now + timedelta(minutes=minutes)
        return self.now

    # -- state transitions --------------------------------------------------

    def set_drone_status(self, drone_id: str, status: DroneStatus) -> Drone:
        """Change a drone's status, refusing illegal transitions."""
        drone = self.get_drone(drone_id)
        if status is drone.status:
            return drone
        allowed = DRONE_TRANSITIONS[drone.status]
        if status not in allowed:
            raise InvalidTransitionError(
                f"Drone {drone_id}: {drone.status.value} -> {status.value} is not allowed. "
                f"Allowed: {sorted(s.value for s in allowed)}."
            )
        drone.status = status
        drone.last_seen = self.now
        logger.debug("drone %s -> %s", drone_id, status.value)
        return self._touch_drone(drone)

    def set_mission_status(self, mission_id: str, status: MissionStatus) -> Mission:
        mission = self.get_mission(mission_id)
        if status is mission.status:
            return mission
        allowed = MISSION_TRANSITIONS[mission.status]
        if status not in allowed:
            raise InvalidTransitionError(
                f"Mission {mission_id}: {mission.status.value} -> {status.value} is not "
                f"allowed. Allowed: {sorted(s.value for s in allowed)}."
            )
        mission.status = status
        logger.debug("mission %s -> %s", mission_id, status.value)
        return self._touch_mission(mission)

    # -- mission lifecycle --------------------------------------------------

    def assign_mission(self, mission_id: str, drone_id: str) -> Mission:
        """Reserve a drone for a mission.

        Capability and availability are checked here because they are hard
        constraints, not judgement calls. The safety engine (Phase 6) will run
        the same checks before approving a reassignment; this is the backstop
        that catches anything that reaches the simulator anyway.
        """
        mission = self.get_mission(mission_id)
        drone = self.get_drone(drone_id)

        if not drone.is_assignable:
            raise SimulationError(
                f"Drone {drone_id} is not assignable (status={drone.status.value}, "
                f"battery={drone.battery:.1f}%)."
            )
        if not drone.has_capabilities(mission.required_capabilities):
            missing = set(mission.required_capabilities) - set(drone.capabilities)
            raise SimulationError(
                f"Drone {drone_id} lacks capabilities for {mission_id}: "
                f"{sorted(c.value for c in missing)}."
            )
        if mission.assigned_drone and mission.assigned_drone != drone_id:
            holder = self.get_drone(mission.assigned_drone)
            if holder.current_mission == mission_id:
                holder.current_mission = None
                if holder.status in DRONE_TRANSITIONS and DroneStatus.AVAILABLE in (
                    DRONE_TRANSITIONS[holder.status]
                ):
                    self.set_drone_status(holder.id, DroneStatus.AVAILABLE)
                self._touch_drone(holder)

        self.set_drone_status(drone_id, DroneStatus.ASSIGNED)
        drone.current_mission = mission_id
        mission.assigned_drone = drone_id
        self._touch_drone(drone)
        return self._touch_mission(mission)

    def start_mission(self, mission_id: str) -> Mission:
        """Fly the assigned drone out to the mission and begin work.

        The transit is charged for here rather than being free. A drone that
        launches from the dock arrives with less than it left with, which is
        what makes "can it get back?" a real question later on.
        """
        mission = self.get_mission(mission_id)
        if mission.assigned_drone is None:
            raise SimulationError(f"Mission {mission_id} has no assigned drone.")
        self.move_drone(mission.assigned_drone, mission.target)
        self.set_drone_status(mission.assigned_drone, DroneStatus.ACTIVE)
        self.set_mission_status(mission_id, MissionStatus.ACTIVE)
        return mission

    def advance_mission(self, mission_id: str, percent: float, *, minutes: Optional[float] = None) -> Mission:
        """Do ``percent`` more of the work, draining battery for the time spent.

        If ``minutes`` is omitted it is derived from the mission's estimated
        duration, so a caller can simply say "another 20% done" and get a
        consistent battery cost.
        """
        if percent < 0:
            raise SimulationError("Mission progress cannot go backwards.")
        mission = self.get_mission(mission_id)
        if mission.status not in WORKING_MISSION_STATES:
            raise SimulationError(
                f"Mission {mission_id} is {mission.status.value}; it is not being worked on."
            )
        if mission.assigned_drone is None:
            raise SimulationError(f"Mission {mission_id} has no assigned drone.")

        drone = self.get_drone(mission.assigned_drone)
        # Anything left of the transit is paid for before the on-station work.
        if drone.coordinates.distance_km(mission.target) > 0.01:
            self.move_drone(drone.id, mission.target)

        elapsed = minutes if minutes is not None else mission.estimated_duration_minutes * percent / 100.0
        self.drain_battery(
            drone.id,
            elapsed * self.settings.battery_percent_per_minute_hover,
            reason="on-station work",
        )
        mission.progress = min(100.0, mission.progress + percent)
        drone.health.flight_hours += elapsed / 60.0
        self.advance_clock(elapsed)
        drone.last_seen = self.now
        self._touch_drone(drone)
        return self._touch_mission(mission)

    def save_checkpoint(
        self,
        mission_id: str,
        label: str,
        *,
        note: Optional[str] = None,
    ) -> MissionCheckpoint:
        """Record a resumable point.

        Called before any interruption that might end in a handover. Without
        this, a replacement drone has nothing to resume from and the mission
        restarts from zero — which is the failure mode the whole recovery
        design exists to avoid.
        """
        mission = self.get_mission(mission_id)
        coordinates = mission.target
        if mission.assigned_drone:
            coordinates = self.get_drone(mission.assigned_drone).coordinates
        checkpoint = MissionCheckpoint(
            label=label,
            progress=mission.progress,
            coordinates=coordinates,
            created_at=self.now,
            note=note,
        )
        mission.checkpoints = [*mission.checkpoints, checkpoint]
        mission.resume_point = label
        self._emit("checkpoint_saved", mission=mission, checkpoint=checkpoint)
        self._touch_mission(mission)
        return checkpoint

    def interrupt_mission(self, mission_id: str, *, checkpoint_label: Optional[str] = None) -> Mission:
        """Stop work, optionally saving a checkpoint on the way out."""
        mission = self.get_mission(mission_id)
        if checkpoint_label:
            self.save_checkpoint(mission_id, checkpoint_label, note="saved on interruption")
        self.set_mission_status(mission_id, MissionStatus.INTERRUPTED)
        return mission

    def handover_mission(
        self,
        mission_id: str,
        new_drone_id: str,
        *,
        checkpoint_label: Optional[str] = None,
    ) -> Mission:
        """Move an interrupted mission to a different drone.

        The replacement inherits ``progress`` and ``resume_point``; it does not
        inherit a clean slate. ``previous_drones`` keeps the chain of custody,
        which the maintenance agent (Phase 11) later reads as a reliability
        signal — a drone that keeps handing work away is a drone worth
        inspecting.
        """
        mission = self.get_mission(mission_id)
        if mission.status not in {MissionStatus.INTERRUPTED, MissionStatus.RECOVERING}:
            raise SimulationError(
                f"Mission {mission_id} is {mission.status.value}; handover needs an "
                "INTERRUPTED or RECOVERING mission."
            )
        if checkpoint_label:
            self.save_checkpoint(mission_id, checkpoint_label, note="saved before handover")
        if mission.resume_point is None:
            raise SimulationError(
                f"Mission {mission_id} has no checkpoint; handover would restart it from zero."
            )

        outgoing = mission.assigned_drone
        if outgoing and outgoing != new_drone_id:
            mission.previous_drones = [*mission.previous_drones, outgoing]
            outgoing_drone = self.get_drone(outgoing)
            outgoing_drone.current_mission = None
            self._touch_drone(outgoing_drone)

        if mission.status is MissionStatus.INTERRUPTED:
            self.set_mission_status(mission_id, MissionStatus.RECOVERING)

        new_drone = self.get_drone(new_drone_id)
        if not new_drone.is_assignable:
            raise SimulationError(
                f"Replacement drone {new_drone_id} is not assignable "
                f"(status={new_drone.status.value})."
            )
        if not new_drone.has_capabilities(mission.required_capabilities):
            missing = set(mission.required_capabilities) - set(new_drone.capabilities)
            raise SimulationError(
                f"Replacement drone {new_drone_id} lacks: {sorted(c.value for c in missing)}."
            )

        self.set_drone_status(new_drone_id, DroneStatus.ASSIGNED)
        new_drone.current_mission = mission_id
        mission.assigned_drone = new_drone_id
        self._touch_drone(new_drone)
        return self._touch_mission(mission)

    def resume_mission(self, mission_id: str, resume_point: Optional[str] = None) -> Mission:
        """Restart work from the saved checkpoint.

        ``resume_point`` is accepted so the tool layer can pass the label it
        was approved to resume from; a mismatch is refused rather than assumed
        to be a typo.
        """
        mission = self.get_mission(mission_id)
        if mission.assigned_drone is None:
            raise SimulationError(f"Mission {mission_id} has no assigned drone to resume with.")
        if resume_point is not None and resume_point != mission.resume_point:
            raise SimulationError(
                f"Resume point mismatch for {mission_id}: asked for {resume_point!r}, "
                f"saved checkpoint is {mission.resume_point!r}."
            )

        checkpoint = mission.latest_checkpoint
        if checkpoint is not None:
            mission.progress = checkpoint.progress
            # Fly the (possibly new) drone out to where the work stopped. A
            # replacement launching from the dock pays for that transit, which
            # is exactly what the safety engine had to budget for when it
            # approved the handover.
            self.move_drone(mission.assigned_drone, checkpoint.coordinates)

        if mission.status is MissionStatus.INTERRUPTED:
            self.set_mission_status(mission_id, MissionStatus.ACTIVE)
        else:
            self.set_mission_status(mission_id, MissionStatus.RESUMED)
        self.set_drone_status(mission.assigned_drone, DroneStatus.ACTIVE)
        return self._touch_mission(mission)

    def complete_mission(self, mission_id: str) -> Mission:
        mission = self.get_mission(mission_id)
        mission.progress = 100.0
        mission.completed_at = self.now
        self.set_mission_status(mission_id, MissionStatus.COMPLETED)
        if mission.assigned_drone:
            drone = self.get_drone(mission.assigned_drone)
            drone.current_mission = None
            self.set_drone_status(drone.id, DroneStatus.AVAILABLE)
            self._touch_drone(drone)
        return self._touch_mission(mission)

    # -- movement, battery, landing ----------------------------------------

    def drain_battery(self, drone_id: str, amount: float, *, reason: str = "") -> Drone:
        """Remove charge, floored at zero.

        Floored rather than raising: a real pack goes flat, and the recovery
        logic has to cope with a drone that got it wrong. Tests that want to
        prove a trip was infeasible assert on the feasibility estimate, not on
        an exception from here.
        """
        drone = self.get_drone(drone_id)
        drone.battery = max(0.0, drone.battery - max(0.0, amount))
        drone.last_seen = self.now
        if reason:
            logger.debug("drone %s -%.1f%% (%s) -> %.1f%%", drone_id, amount, reason, drone.battery)
        return self._touch_drone(drone)

    def charge_battery(self, drone_id: str, minutes: float, *, site_id: Optional[str] = None) -> Drone:
        """Recharge for ``minutes`` at the drone's current site."""
        drone = self.get_drone(drone_id)
        site = self.get_site(site_id) if site_id else self._site_at(drone.coordinates)
        if site is None or not site.has_charging:
            raise SimulationError(
                f"Drone {drone_id} is not at a site with charging; cannot recharge."
            )
        if drone.status is not DroneStatus.CHARGING:
            self.set_drone_status(drone_id, DroneStatus.CHARGING)
        gained = minutes * site.charge_percent_per_minute
        before = drone.battery
        drone.battery = min(100.0, drone.battery + gained)
        if before < 100.0 and drone.battery >= 100.0:
            drone.health.charge_cycles += 1
        self.advance_clock(minutes)
        drone.last_seen = self.now
        return self._touch_drone(drone)

    def move_drone(self, drone_id: str, destination: Coordinates) -> Drone:
        """Fly to a point, spending battery for the distance.

        No feasibility check here on purpose. The simulator executes; the
        safety engine decides. Keeping the two apart is what lets the
        evaluation harness deliberately run an unsafe action and measure that
        the safety engine would have stopped it.
        """
        drone = self.get_drone(drone_id)
        distance = drone.coordinates.distance_km(destination)
        cost = distance * self.settings.battery_percent_per_km
        self.drain_battery(drone_id, cost, reason=f"travel {distance:.2f} km")
        drone.coordinates = destination
        drone.health.flight_hours += distance / 40.0  # ~40 km/h cruise
        return self._touch_drone(drone)

    def return_to_site(self, drone_id: str, site_id: str) -> Drone:
        """Fly to a landing site and land there.

        Used for both ``return_to_main_dock`` and ``return_to_safe_location``
        in Phase 6 — the difference between them is which site the decision
        layer picked, not a different mechanism.
        """
        drone = self.get_drone(drone_id)
        site = self.get_site(site_id)
        if drone.status is not DroneStatus.RETURNING:
            self.set_drone_status(drone_id, DroneStatus.RETURNING)
        self.move_drone(drone_id, site.coordinates)
        self.drain_battery(drone_id, site.approach_battery_cost, reason=f"approach {site.id}")
        self.set_drone_status(drone_id, DroneStatus.LANDED)
        if drone.current_mission:
            mission = self.get_mission(drone.current_mission)
            if mission.status in WORKING_MISSION_STATES:
                self.set_mission_status(mission.id, MissionStatus.INTERRUPTED)
        return drone

    def _site_at(self, coordinates: Coordinates, *, tolerance_km: float = 0.05) -> Optional[LandingSite]:
        """The site a drone is standing on, if any."""
        for site in self.sites.values():
            if site.coordinates.distance_km(coordinates) <= tolerance_km:
                return site
        return None

    # -- reliability --------------------------------------------------------

    def flag_maintenance(self, drone_id: str, reason: str) -> Drone:
        """Take a drone out of the assignable pool.

        The maintenance agent (Phase 11) recommends; this is the deterministic
        action that carries the recommendation out. A drone in the air is
        brought down first — flagging does not teleport it home.
        """
        drone = self.get_drone(drone_id)
        if drone.status in {DroneStatus.ACTIVE, DroneStatus.WARNING}:
            raise SimulationError(
                f"Drone {drone_id} is {drone.status.value}; recover it before flagging "
                "it for maintenance."
            )
        self.set_drone_status(drone_id, DroneStatus.MAINTENANCE_REQUIRED)
        logger.info("drone %s flagged for maintenance: %s", drone_id, reason)
        self._emit("maintenance_flagged", drone=drone, reason=reason)
        return drone

    def clear_maintenance(self, drone_id: str) -> Drone:
        drone = self.get_drone(drone_id)
        if drone.status is not DroneStatus.MAINTENANCE_REQUIRED:
            raise SimulationError(f"Drone {drone_id} is not flagged for maintenance.")
        drone.health.last_maintenance_at = self.now
        return self.set_drone_status(drone_id, DroneStatus.AVAILABLE)

    # -- incidents ----------------------------------------------------------

    def next_incident_id(self) -> str:
        self._incident_seq += 1
        return f"INC-{self._incident_seq:04d}"

    def set_incident_sequence(self, value: int) -> None:
        """Resume the incident counter at ``value``.

        PHASE 2. A world reloaded from the database must continue the sequence
        rather than restart it, or the next incident would collide with one
        already stored.
        """
        if value < 0:
            raise SimulationError("Incident sequence cannot be negative.")
        self._incident_seq = value

    def record_incident(self, incident: Incident) -> Incident:
        self.incidents[incident.id] = incident
        self._emit("incident_recorded", incident=incident)
        return incident

    def resolve_incident(self, incident_id: str, *, status: IncidentStatus = IncidentStatus.RESOLVED) -> Incident:
        incident = self.get_incident(incident_id)
        incident.status = status
        incident.resolved_at = self.now
        self._emit("incident_resolved", incident=incident)
        return incident

    def open_incidents(self) -> list[Incident]:
        return [
            incident
            for incident in self.incidents.values()
            if incident.status not in {IncidentStatus.RESOLVED, IncidentStatus.FAILED}
        ]

    # -- snapshot -----------------------------------------------------------

    def snapshot(self) -> dict:
        """A plain-dict view of the world.

        Handy in tests and, in Phase 14, as the payload the dashboard polls.
        """
        return {
            "now": self.now.isoformat(),
            "drones": {d.id: d.model_dump(mode="json") for d in self.drones.values()},
            "missions": {m.id: m.model_dump(mode="json") for m in self.missions.values()},
            "sites": {s.id: s.model_dump(mode="json") for s in self.sites.values()},
            "incidents": {i.id: i.model_dump(mode="json") for i in self.incidents.values()},
        }
