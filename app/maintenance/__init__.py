"""PHASE 11 — fleet maintenance and reliability.

A periodic layer, deliberately outside the incident graph. It answers a
different question from everything else in this project:

    Safety engine:  "is this action safe RIGHT NOW?"
    Maintenance:    "should this drone be used for FUTURE missions?"

Those are not the same question and are not combined. An incident runs through
perception, decision, safety and tools exactly as it did before this package
existed; nothing here is called during one.

    signals.py      what happened, counted — seven of them, plain functions
    policy.py       the deterministic rule that decides, authoritative
    review.py       run_maintenance_review(): one pass over the fleet
    constraint.py   the exclusion, applied at assignment time
    models.py       the contracts

No prediction, no model required, and no new store: every number comes from
the incident memory, recovery history and maintenance tables that already
exist. An LLM may rewrite the prose of a recommendation and may lower its
confidence; it cannot make one, unmake one, or ground a drone.
"""

from app.maintenance.constraint import MaintenanceConstraint, try_build_constraint
from app.maintenance.models import (
    ACTIVE_STATUSES,
    GROUNDING_SEVERITIES,
    MaintenanceRecommendation,
    MaintenanceReview,
    MaintenanceSeverity,
    MaintenanceSignal,
    MaintenanceStatus,
)
from app.maintenance.policy import assess
from app.maintenance.review import (
    acknowledge_maintenance,
    resolve_maintenance,
    run_maintenance_review,
)
from app.maintenance.signals import Thresholds, collect_signals, signal_named

__all__ = [
    "ACTIVE_STATUSES",
    "GROUNDING_SEVERITIES",
    "MaintenanceConstraint",
    "MaintenanceRecommendation",
    "MaintenanceReview",
    "MaintenanceSeverity",
    "MaintenanceSignal",
    "MaintenanceStatus",
    "Thresholds",
    "acknowledge_maintenance",
    "assess",
    "collect_signals",
    "resolve_maintenance",
    "run_maintenance_review",
    "signal_named",
    "try_build_constraint",
]
