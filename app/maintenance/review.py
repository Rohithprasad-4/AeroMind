"""PHASE 11 — the periodic review: one pass over the fleet's history.

    review = run_maintenance_review(sim, factory=factory)

That is the whole entry point. It is a function, not a scheduler: section 15
is explicit that the scheduling mechanism is out of scope, and adding Celery
or a cron container to call one function would be infrastructure standing in
for a feature. In production this runs daily; here it runs when something
calls it.

What one pass does::

    for each drone
        collect signals from history          (app.maintenance.signals)
        decide, deterministically             (app.maintenance.policy)
        explain, if a model is configured     (app.agents.maintenance)
        persist — creating or updating        (maintenance_events)
        ground the drone, if it can be        (DroneSimulator.flag_maintenance)

Two properties it is responsible for:

**Idempotent.** A second pass over unchanged history updates the existing
recommendation rather than adding another. A daily review that accumulated a
row a day would bury the one thing it was supposed to surface.

**It does not pull aircraft out of the sky.** A drone that is flying is
recorded and constrained for its *next* assignment, not grounded mid-mission.
Section 13, and the reason ``deferred_flagging`` exists. Maintenance asks
"should this drone be used for future missions?"; whether an aircraft is safe
right now is the safety engine's question and stays there.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Iterable, Optional, Sequence

from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.maintenance.models import (
    MaintenanceRecommendation,
    MaintenanceReview,
    MaintenanceStatus,
)
from app.maintenance.policy import assess
from app.maintenance.signals import Thresholds, collect_signals
from app.memory.session import UnitOfWork
from app.simulator.models import DroneStatus
from app.simulator.simulator import DroneSimulator, SimulationError

logger = logging.getLogger(__name__)

# Statuses from which a drone can be taken out of the pool without
# interrupting anything it is doing. Anything else — ACTIVE, WARNING,
# RETURNING — is a drone with work in progress, and the recommendation waits.
FLAGGABLE_STATUSES = frozenset(
    {
        DroneStatus.AVAILABLE,
        DroneStatus.ASSIGNED,
        DroneStatus.LANDED,
        DroneStatus.CHARGING,
    }
)


def run_maintenance_review(
    sim: DroneSimulator,
    *,
    factory: Optional[sessionmaker[Session]] = None,
    settings: Optional[Settings] = None,
    llm: Optional[object] = None,
    drone_ids: Optional[Iterable[str]] = None,
    now: Optional[datetime] = None,
    apply_flags: bool = True,
) -> MaintenanceReview:
    """Review the fleet and record what it finds.

    ``llm`` is optional and only ever rewrites prose; with none configured the
    review still produces a complete, explainable result, which is the point
    of the deterministic path.

    ``apply_flags=False`` assesses and persists without touching drone state —
    what a dry run wants, and what the tests use to check a recommendation was
    recorded without also checking the fleet moved.
    """
    settings = settings or get_settings()
    now = now or sim.now

    if not settings.maintenance_enabled:
        logger.info("maintenance review skipped: disabled by configuration")
        return MaintenanceReview(reviewed_at=now, window_days=0)

    thresholds = Thresholds.from_settings(settings)
    targets = list(drone_ids) if drone_ids is not None else sorted(sim.drones)

    review = MaintenanceReview(reviewed_at=now, window_days=thresholds.window_days)

    for drone_id in targets:
        recommendation = _assess_one(
            sim, drone_id, factory=factory, thresholds=thresholds, now=now, llm=llm
        )
        review.assessed.append(recommendation)

        if not recommendation.recommended:
            _close_stale(factory, drone_id, recommendation, now=now)
            continue

        # Whether this is a new finding is decided before anything is
        # flagged, because flagging writes a row of its own: the Phase 2
        # persister listens for ``maintenance_flagged`` and records it. That
        # row is the same finding, so the order here is flag first and then
        # reconcile — which leaves exactly one open recommendation per drone
        # however the review is reached.
        was_open = _has_open(factory, drone_id)

        if apply_flags and recommendation.grounds_the_drone:
            if _flag(sim, drone_id, recommendation):
                review.flagged.append(drone_id)
            else:
                recommendation.deferred_flagging = True
                review.deferred.append(drone_id)

        _persist(factory, recommendation, now=now)
        review.persisted += int(not was_open)
        review.reused += int(was_open)

    logger.info("maintenance review: %s", review.summary())
    return review


# ---------------------------------------------------------------------------
# One drone
# ---------------------------------------------------------------------------


def _assess_one(
    sim: DroneSimulator,
    drone_id: str,
    *,
    factory,
    thresholds: Thresholds,
    now: datetime,
    llm: Optional[object],
) -> MaintenanceRecommendation:
    """Signals, then the deterministic decision, then — optionally — words."""
    try:
        with UnitOfWork(factory) as uow:
            signals = collect_signals(uow, drone_id, now=now, thresholds=thresholds)
    except Exception as exc:  # noqa: BLE001 - a review must not break a fleet
        logger.warning("maintenance: could not read history for %s: %s", drone_id, exc)
        return MaintenanceRecommendation(
            drone_id=drone_id,
            recommended=False,
            reason=f"History was unavailable for {drone_id}: {exc}",
            generated_at=now,
        )

    recommendation = assess(drone_id, signals, now=now)

    if llm is None or not recommendation.recommended:
        return recommendation

    # The model explains a decision that has already been made. If it fails,
    # the deterministic reason stands — which is a complete answer, not a
    # degraded one.
    from app.agents.maintenance import MaintenanceAgent, maintenance_facts

    try:
        return MaintenanceAgent(llm).explain(
            maintenance_facts(recommendation), recommendation=recommendation
        )
    except Exception as exc:  # noqa: BLE001 - prose is not load-bearing
        logger.warning("maintenance: the agent could not explain %s: %s", drone_id, exc)
        return recommendation


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _has_open(factory, drone_id: str) -> bool:
    """Whether an active recommendation already stands against this drone."""
    try:
        with UnitOfWork(factory) as uow:
            return uow.maintenance.latest_open(drone_id) is not None
    except Exception:  # noqa: BLE001 - treated as "not known to be open"
        logger.exception("could not read open maintenance events for %s", drone_id)
        return False


def _persist(factory, recommendation: MaintenanceRecommendation, *, now: datetime) -> bool:
    """Write the recommendation, creating a row or updating the open one.

    An active recommendation for the same drone is updated rather than
    duplicated, and its ``created_at`` is left alone: the problem was first
    seen when it was first seen, and a daily review must not keep resetting
    how long an airframe has been waiting.

    Returns True when a row was inserted. Note that the caller does *not* use
    this to decide whether the finding is new — flagging may have inserted the
    row moments earlier — which is why ``_has_open`` is consulted first.
    """
    try:
        with UnitOfWork(factory) as uow:
            existing = uow.maintenance.latest_open(recommendation.drone_id)
            if existing is not None:
                uow.maintenance.refresh(
                    existing.id,
                    reason=recommendation.reason,
                    severity=recommendation.severity.value,
                    evidence=recommendation.to_evidence_payload(),
                )
                logger.info(
                    "maintenance: updated the open recommendation for %s",
                    recommendation.drone_id,
                )
                return False

            uow.maintenance.create(
                drone_id=recommendation.drone_id,
                reason=recommendation.reason,
                severity=recommendation.severity.value,
                status=MaintenanceStatus.RECOMMENDED.value,
                evidence=recommendation.to_evidence_payload(),
                created_at=now,
            )
            logger.info("maintenance: recorded a recommendation for %s", recommendation.drone_id)
            return True
    except Exception:  # noqa: BLE001 - persistence must not break the review
        logger.exception("could not persist the maintenance recommendation")
        return False


def _close_stale(
    factory,
    drone_id: str,
    recommendation: MaintenanceRecommendation,
    *,
    now: datetime,
) -> None:
    """Nothing fired for this drone this time.

    Deliberately a no-op. An open recommendation is *not* closed because the
    incidents behind it aged out of the window — the window expiring is not
    the same as an engineer having looked at the aircraft, and clearing a flag
    on a timer would quietly undo the phase. Resolution is a human act, and
    the ``open_recommendation`` signal is what keeps the drone flagged in the
    meantime.
    """
    return None


# ---------------------------------------------------------------------------
# The fleet
# ---------------------------------------------------------------------------


def _flag(sim: DroneSimulator, drone_id: str, recommendation) -> bool:
    """Take the drone out of the pool, if it can be taken out safely.

    Returns False when it cannot — a drone in the air, or one the simulator
    refuses for its own reasons. That is not a failure: the recommendation is
    already recorded, and :class:`~app.maintenance.constraint.MaintenanceConstraint`
    applies it to the drone's next assignment without anyone having to
    interrupt its current one.
    """
    drone = sim.get_drone(drone_id)
    if drone.status is DroneStatus.MAINTENANCE_REQUIRED:
        return True
    if drone.status not in FLAGGABLE_STATUSES:
        logger.info(
            "maintenance: %s is %s; leaving it alone and constraining its next assignment",
            drone_id,
            drone.status.value,
        )
        return False

    try:
        sim.flag_maintenance(drone_id, reason=recommendation.reason)
    except SimulationError as exc:
        logger.info("maintenance: could not flag %s now (%s)", drone_id, exc)
        return False
    return True


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def resolve_maintenance(
    sim: DroneSimulator,
    drone_id: str,
    *,
    factory: Optional[sessionmaker[Session]] = None,
    now: Optional[datetime] = None,
    constraint: Optional[object] = None,
) -> int:
    """An engineer has looked at the aircraft. Give it back to the fleet.

    Closes every active recommendation for the drone and clears the simulator
    flag, so it becomes eligible for future assignments again — subject to
    every other resource constraint, which is untouched by any of this.

    The rows are not deleted. Resolving records *that* it was resolved and
    when; erasing the history of what was flagged would make the next
    recurrence look like the first.
    """
    now = now or sim.now
    closed = 0

    with UnitOfWork(factory) as uow:
        for row in uow.maintenance.open_events(drone_id):
            uow.maintenance.resolve(row.id, now)
            closed += 1

    if sim.get_drone(drone_id).status is DroneStatus.MAINTENANCE_REQUIRED:
        sim.clear_maintenance(drone_id)

    if constraint is not None and hasattr(constraint, "refresh"):
        constraint.refresh()

    logger.info("maintenance: resolved %d recommendation(s) for %s", closed, drone_id)
    return closed


def acknowledge_maintenance(
    drone_id: str,
    *,
    factory: Optional[sessionmaker[Session]] = None,
) -> int:
    """A person has seen the recommendation. The drone stays out of the pool.

    Acknowledgement is the middle of the lifecycle and changes nothing
    operationally — it records that somebody is aware, which is different from
    somebody having fixed it.
    """
    acknowledged = 0
    with UnitOfWork(factory) as uow:
        for row in uow.maintenance.open_events(drone_id):
            uow.maintenance.acknowledge(row.id)
            acknowledged += 1
    return acknowledged
