"""PHASE 11 — the fleet constraint: who may be given new work.

One question, asked deterministically at selection time::

    does this drone have an active maintenance recommendation?

Section 12 is emphatic that the answer is not a model's to give, so there is
no model here — a dictionary lookup against rows the review wrote, and the
resource scoring disqualifies on it like any other hard gate.

Why this exists at all, when ``flag_maintenance`` already drops a drone out of
``available_drones``: an aircraft that was **flying** when the review ran
cannot be flagged, because flagging grounds it and section 13 forbids pulling
a mission out of the sky over a reliability finding. The recommendation is
still recorded, and this is what makes it bite the moment that drone is
considered for its *next* assignment rather than its current one.

Read-only by construction. It holds a session factory and a cache, and its
whole interface is two lookups.
"""

from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.maintenance.models import ACTIVE_STATUSES, GROUNDING_SEVERITIES
from app.memory.session import UnitOfWork

logger = logging.getLogger(__name__)


class MaintenanceConstraint:
    """Which drones are out of the running, and why.

        constraint = MaintenanceConstraint(factory)
        reason = constraint.grounded_reason("D1")   # None, or a sentence

    The reason is returned rather than a bare boolean because it ends up in
    ``ResourceCandidate.disqualified_because``, which is what a reviewer reads
    when they ask why a perfectly charged drone was passed over.
    """

    def __init__(
        self,
        factory: Optional[sessionmaker[Session]] = None,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        self.factory = factory
        self.settings = settings or get_settings()
        self._cache: Optional[dict[str, str]] = None

    # -- the interface ------------------------------------------------------

    def grounded_reason(self, drone_id: Optional[str]) -> Optional[str]:
        """Why this drone may not take new work, or ``None`` if it may.

        Never raises. A database that is unreachable means the constraint
        cannot be applied, and the honest failure there is to apply nothing
        rather than to ground the whole fleet — the drone's own status, which
        the simulator holds, still gates it.
        """
        if drone_id is None or not self.settings.maintenance_enabled:
            return None
        return self._grounded().get(drone_id)

    def grounded_drones(self) -> dict[str, str]:
        """Every drone with an active grounding recommendation, and its reason."""
        return dict(self._grounded())

    def refresh(self) -> None:
        """Drop the cache.

        The constraint is read once per workflow run and reused across every
        candidate in it, because a query inside a scoring loop is a query per
        drone. Call this after a review, or between runs on a long-lived
        context.
        """
        self._cache = None

    # -- internals ----------------------------------------------------------

    def _grounded(self) -> dict[str, str]:
        if self._cache is not None:
            return self._cache

        try:
            with UnitOfWork(self.factory) as uow:
                rows = uow.maintenance.open_by_drone()
                grounded = {
                    drone_id: _reason_for(row)
                    for drone_id, row in rows.items()
                    if _grounds(row)
                }
        except Exception as exc:  # noqa: BLE001 - surfaced, never fatal
            logger.warning("maintenance constraint unavailable: %s", exc)
            self._cache = {}
            return self._cache

        if grounded:
            logger.info(
                "maintenance: %d drone(s) held out of assignment: %s",
                len(grounded),
                ", ".join(sorted(grounded)),
            )
        self._cache = grounded
        return grounded


def _grounds(row) -> bool:
    """Whether this row keeps its drone out of future assignments.

    An advisory does not. Neither does a resolved one — though
    ``open_events`` has already excluded those, this is stated rather than
    assumed, because "resolved restores eligibility" is a property worth being
    able to point at.
    """
    if row.resolved_at is not None:
        return False
    if row.status not in {status.value for status in ACTIVE_STATUSES}:
        return False
    return row.severity in {severity.value for severity in GROUNDING_SEVERITIES}


def _reason_for(row) -> str:
    return f"maintenance {row.severity.lower()} recommended: {row.reason}"


def try_build_constraint(
    factory: Optional[sessionmaker[Session]] = None,
    settings: Optional[Settings] = None,
) -> Optional[MaintenanceConstraint]:
    """A constraint, or ``None`` when maintenance is switched off.

    ``None`` means the resource layer applies no maintenance gate at all and
    behaves exactly as it did in Phase 10 — which is how every test that does
    not care about maintenance keeps passing untouched.
    """
    settings = settings or get_settings()
    if not settings.maintenance_enabled:
        return None
    return MaintenanceConstraint(factory, settings=settings)
