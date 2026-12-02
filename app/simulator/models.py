"""Domain models for the AeroMind simulator.

These Pydantic models are the vocabulary of the whole system: the LangGraph
state (Phase 3), the agents (Phases 4-5), the safety engine (Phase 6) and the
PostgreSQL tables (Phase 2) all describe the same objects defined here. Getting
them right first is why Phase 1 exists.

Two design notes worth being able to defend in an interview:

* **The battery model lives on the drone, not in the safety engine.** A drone
  knows how much charge a trip costs it. The safety engine asks the question
  ("can you reach this site with reserve to spare?") and makes the ruling; it
  does not re-derive the physics. One model, one place.

* **Reachability is a calculation, not a threshold.** ``battery < 20% -> land``
  is a rule that is wrong in both directions: a drone at 18% parked over its
  dock is fine, and a drone at 45% eight kilometres out in a headwind is not.
  See :meth:`Drone.can_reach`.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utcnow() -> datetime:
    """Timezone-aware UTC now.

    Used everywhere instead of ``datetime.utcnow()`` so that timestamps
    round-trip through PostgreSQL (Phase 2) without losing their offset.
    """
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class DroneStatus(str, Enum):
    """Lifecycle states of a drone. Transitions are policed by the simulator."""

    AVAILABLE = "AVAILABLE"
    ASSIGNED = "ASSIGNED"
    ACTIVE = "ACTIVE"
    WARNING = "WARNING"
    RETURNING = "RETURNING"
    LANDED = "LANDED"
    CHARGING = "CHARGING"
    MAINTENANCE_REQUIRED = "MAINTENANCE_REQUIRED"


class MissionStatus(str, Enum):
    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    INTERRUPTED = "INTERRUPTED"
    RECOVERING = "RECOVERING"
    RESUMED = "RESUMED"
    COMPLETED = "COMPLETED"


class MissionPriority(str, Enum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class IncidentType(str, Enum):
    LOW_BATTERY = "LOW_BATTERY"
    GPS_DEGRADED = "GPS_DEGRADED"
    COMMUNICATION_LOST = "COMMUNICATION_LOST"
    OBSTACLE_DETECTED = "OBSTACLE_DETECTED"
    DRONE_FAILURE = "DRONE_FAILURE"
    EQUIPMENT_DAMAGE = "EQUIPMENT_DAMAGE"
    UNUSUAL_ACTIVITY = "UNUSUAL_ACTIVITY"


class IncidentSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class IncidentStatus(str, Enum):
    OPEN = "OPEN"
    ANALYZING = "ANALYZING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    RESOLVED = "RESOLVED"
    FAILED = "FAILED"


class DroneCapability(str, Enum):
    """What a drone is equipped to do.

    The resource agent (Phase 4) and the safety engine (Phase 6) both check
    these: a thermal inspection mission cannot be handed to an airframe with
    no thermal camera, however much battery it has.
    """

    RGB_CAMERA = "RGB_CAMERA"
    THERMAL_CAMERA = "THERMAL_CAMERA"
    ZOOM_CAMERA = "ZOOM_CAMERA"
    LIDAR = "LIDAR"
    SPEAKER = "SPEAKER"
    SPOTLIGHT = "SPOTLIGHT"
    NIGHT_FLIGHT = "NIGHT_FLIGHT"


class SiteKind(str, Enum):
    """Kinds of ground site a drone can put itself down on."""

    MAIN_DOCK = "MAIN_DOCK"
    SAFE_LANDING = "SAFE_LANDING"


class SiteOperationalStatus(str, Enum):
    OPERATIONAL = "OPERATIONAL"
    OCCUPIED = "OCCUPIED"
    OFFLINE = "OFFLINE"


class SiteSafetyStatus(str, Enum):
    APPROVED = "APPROVED"
    RESTRICTED = "RESTRICTED"
    UNSAFE = "UNSAFE"


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


class Coordinates(BaseModel):
    """A WGS-84 point."""

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)

    def distance_km(self, other: "Coordinates") -> float:
        """Great-circle distance in kilometres (haversine).

        Haversine rather than a flat-earth approximation because the evaluation
        harness (Phase 12) places sites several kilometres apart, which is far
        enough for a naive degrees-to-metres conversion to drift noticeably.
        """
        earth_radius_km = 6371.0088
        lat1, lon1, lat2, lon2 = map(
            math.radians,
            (self.latitude, self.longitude, other.latitude, other.longitude),
        )
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        return 2 * earth_radius_km * math.asin(math.sqrt(a))


class DroneHealth(BaseModel):
    """Slow-moving reliability signals consumed by the maintenance agent.

    Deliberately not a predictive-maintenance model — just the counters an
    operations team would already have. Phase 11 reasons over these plus the
    incident history; it does not train anything.
    """

    flight_hours: float = Field(default=0.0, ge=0)
    charge_cycles: int = Field(default=0, ge=0)
    last_maintenance_at: Optional[datetime] = None
    motor_vibration_index: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="0 = nominal, 1 = out of tolerance. Vendor-reported, not inferred.",
    )
    gps_fix_quality: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="Rolling average fix quality, 1 = clean lock.",
    )


class FeasibilityEstimate(BaseModel):
    """Why a trip is or is not possible.

    The safety engine returns verdicts; this carries the arithmetic behind
    them, so a rejection can be explained to a human reviewer in the dashboard
    (Phase 14) without re-running anything.
    """

    distance_km: float
    battery_required: float
    battery_available: float
    reserve_required: float
    battery_on_arrival: float
    feasible: bool
    reason: str


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------


class LandingSite(BaseModel):
    """A place a drone can land: the main charging dock or an approved pad.

    ``SiteKind.MAIN_DOCK`` is where drones normally return and recharge.
    ``SiteKind.SAFE_LANDING`` sites are pre-surveyed pads used when the dock is
    out of reach — some have charging, some are just somewhere safe to sit
    down. The safety engine treats "has charging" as decision-relevant: landing
    a drone somewhere it cannot recover from is a last resort, not a plan.
    """

    model_config = ConfigDict(validate_assignment=True)

    id: str
    name: str
    kind: SiteKind
    coordinates: Coordinates
    operational_status: SiteOperationalStatus = SiteOperationalStatus.OPERATIONAL
    safety_status: SiteSafetyStatus = SiteSafetyStatus.APPROVED
    has_charging: bool = False
    charge_percent_per_minute: float = Field(
        default=1.5,
        ge=0,
        description="Recharge rate when has_charging is true.",
    )
    approach_battery_cost: float = Field(
        default=2.0,
        ge=0,
        description=(
            "Extra battery spent on descent and touchdown at this site, over "
            "and above the cost of flying there. Rooftop and confined pads "
            "cost more than an open dock."
        ),
    )

    @property
    def is_usable(self) -> bool:
        """True when a drone may be sent here at all.

        A site that is offline, occupied or not safety-approved is not a
        candidate, regardless of how close it is.
        """
        return (
            self.operational_status is SiteOperationalStatus.OPERATIONAL
            and self.safety_status is SiteSafetyStatus.APPROVED
        )


class Drone(BaseModel):
    """A simulated drone and everything the decision layer needs to know."""

    model_config = ConfigDict(validate_assignment=True)

    id: str
    name: str
    battery: float = Field(default=100.0, ge=0, le=100)
    coordinates: Coordinates
    status: DroneStatus = DroneStatus.AVAILABLE
    capabilities: list[DroneCapability] = Field(default_factory=list)
    current_mission: Optional[str] = None
    home_site_id: Optional[str] = None
    last_seen: datetime = Field(default_factory=utcnow)
    health: DroneHealth = Field(default_factory=DroneHealth)

    @field_validator("capabilities")
    @classmethod
    def _dedupe_capabilities(cls, value: list[DroneCapability]) -> list[DroneCapability]:
        seen: list[DroneCapability] = []
        for capability in value:
            if capability not in seen:
                seen.append(capability)
        return seen

    # -- availability -------------------------------------------------------

    @property
    def is_assignable(self) -> bool:
        """True when this drone may be given new work.

        Note that ``MAINTENANCE_REQUIRED`` excludes a drone here. That single
        property is how the maintenance agent's recommendation (Phase 11)
        actually bites: the resource agent asks this question and the flagged
        drone stops being offered.
        """
        return self.status in {DroneStatus.AVAILABLE, DroneStatus.CHARGING} and self.battery > 0

    def has_capabilities(self, required: list[DroneCapability]) -> bool:
        """True when the drone carries every listed capability."""
        return set(required).issubset(set(self.capabilities))

    # -- battery model ------------------------------------------------------

    def battery_for_distance(self, distance_km: float, percent_per_km: float) -> float:
        """Battery percent consumed flying ``distance_km``."""
        return distance_km * percent_per_km

    def estimate_trip(
        self,
        destination: Coordinates,
        *,
        percent_per_km: float,
        reserve: float,
        extra_cost: float = 0.0,
    ) -> FeasibilityEstimate:
        """Cost out a one-way trip to ``destination``.

        ``extra_cost`` covers anything beyond straight-line travel — a site's
        descent cost, or hover time budgeted at the far end.

        The trip is feasible when the drone arrives with at least ``reserve``
        percent still in the pack. Reserve is not optional padding: it is what
        pays for a missed approach, a go-around, or wind that was not in the
        estimate.
        """
        distance = self.coordinates.distance_km(destination)
        required = self.battery_for_distance(distance, percent_per_km) + extra_cost
        on_arrival = self.battery - required
        feasible = on_arrival >= reserve

        if feasible:
            reason = (
                f"{distance:.2f} km costs {required:.1f}%; arrives with "
                f"{on_arrival:.1f}% against a {reserve:.1f}% reserve."
            )
        else:
            shortfall = reserve - on_arrival
            reason = (
                f"{distance:.2f} km costs {required:.1f}% but only {self.battery:.1f}% "
                f"is available; short by {shortfall:.1f}% against a {reserve:.1f}% reserve."
            )

        return FeasibilityEstimate(
            distance_km=distance,
            battery_required=required,
            battery_available=self.battery,
            reserve_required=reserve,
            battery_on_arrival=on_arrival,
            feasible=feasible,
            reason=reason,
        )

    def can_reach(
        self,
        site: LandingSite,
        *,
        percent_per_km: float,
        reserve: float,
    ) -> FeasibilityEstimate:
        """Cost out a trip to a landing site, including its approach cost.

        An unusable site (offline, occupied, not safety-approved) is reported
        infeasible with that as the reason, so the caller never has to check
        usability separately and then forget to.
        """
        if not site.is_usable:
            distance = self.coordinates.distance_km(site.coordinates)
            return FeasibilityEstimate(
                distance_km=distance,
                battery_required=0.0,
                battery_available=self.battery,
                reserve_required=reserve,
                battery_on_arrival=self.battery,
                feasible=False,
                reason=(
                    f"Site {site.id} is not usable "
                    f"(operational={site.operational_status.value}, "
                    f"safety={site.safety_status.value})."
                ),
            )

        return self.estimate_trip(
            site.coordinates,
            percent_per_km=percent_per_km,
            reserve=reserve,
            extra_cost=site.approach_battery_cost,
        )


class MissionCheckpoint(BaseModel):
    """A resumable point in a mission.

    The whole reason a handover does not restart the mission from zero. The
    label is operational shorthand the dashboard can show verbatim — for
    example ``ZONE_B_GRID_14``.
    """

    label: str
    progress: float = Field(ge=0, le=100)
    coordinates: Coordinates
    created_at: datetime = Field(default_factory=utcnow)
    note: Optional[str] = None


class Mission(BaseModel):
    """A unit of work assigned to one drone at a time."""

    model_config = ConfigDict(validate_assignment=True)

    id: str
    name: str
    priority: MissionPriority = MissionPriority.NORMAL
    status: MissionStatus = MissionStatus.PENDING
    assigned_drone: Optional[str] = None
    progress: float = Field(default=0.0, ge=0, le=100)
    target: Coordinates
    required_capabilities: list[DroneCapability] = Field(default_factory=list)
    estimated_duration_minutes: float = Field(default=30.0, gt=0)
    deadline: Optional[datetime] = None
    resume_point: Optional[str] = None
    checkpoints: list[MissionCheckpoint] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    completed_at: Optional[datetime] = None
    previous_drones: list[str] = Field(
        default_factory=list,
        description="Drones that held this mission before the current one, in order.",
    )

    @property
    def remaining_work(self) -> float:
        """Percent of the mission still outstanding."""
        return max(0.0, 100.0 - self.progress)

    @property
    def remaining_minutes(self) -> float:
        """Rough on-station time still needed, used for battery budgeting."""
        return self.estimated_duration_minutes * (self.remaining_work / 100.0)

    @property
    def latest_checkpoint(self) -> Optional[MissionCheckpoint]:
        return self.checkpoints[-1] if self.checkpoints else None

    @property
    def is_overdue(self) -> bool:
        return self.deadline is not None and utcnow() > self.deadline


class Incident(BaseModel):
    """Something that went wrong, as observed by the simulator.

    Note what is *not* here: ``severity`` and ``confidence`` are set by the
    simulator's crude rules at detection time, and the perception agent
    (Phase 4) is free to revise them. The raw event and the interpretation are
    separate on purpose — that separation is what makes the perception agent
    worth having rather than a lookup table.
    """

    model_config = ConfigDict(validate_assignment=True)

    id: str
    type: IncidentType
    drone_id: str
    mission_id: Optional[str] = None
    severity: IncidentSeverity = IncidentSeverity.WARNING
    confidence: float = Field(default=1.0, ge=0, le=1)
    status: IncidentStatus = IncidentStatus.OPEN
    coordinates: Optional[Coordinates] = None
    evidence: dict = Field(
        default_factory=dict,
        description="Raw telemetry or sensor context. Image references land here in Phase 10.",
    )
    image_path: Optional[str] = None
    detected_at: datetime = Field(default_factory=utcnow)
    resolved_at: Optional[datetime] = None
