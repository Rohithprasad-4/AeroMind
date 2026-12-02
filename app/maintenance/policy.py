"""PHASE 11 — the rule that decides, and it is not a model.

Given the signals, this says whether a drone should be inspected. It is
ordinary Python with named thresholds, it runs with no API key, and it is
**authoritative**: :mod:`app.agents.maintenance` may rewrite the prose of a
recommendation and may lower its confidence, but it cannot turn ``recommended``
from False to True or from True to False. Section 8, enforced by this being
the only place the field is set.

There is no prediction here. Nothing is regressed, forecast, or scored against
a learned model. Every conclusion is "this many of these happened, and the
threshold was that" — which is what makes the output arguable, and what makes
"why was D1 flagged?" answerable without asking anybody anything.

Severity is a count of *independent* signals rather than the magnitude of any
one of them. One recurring fault is a reason to look at a subsystem; three
different ones at once are a reason to look at the aircraft.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Sequence

from app.maintenance.models import (
    MaintenanceRecommendation,
    MaintenanceSeverity,
    MaintenanceSignal,
)

logger = logging.getLogger(__name__)

# Signals that on their own justify keeping a drone on the ground. Each one is
# a repeated failure of the same thing, which is the case where "look at it
# before flying it again" is plainly right.
GROUNDING_SIGNALS = frozenset(
    {
        "repeated_communication_failures",
        "repeated_gps_degradation",
        "repeated_battery_incidents",
        "incomplete_missions",
        "recovery_burden",
        "distinct_critical_faults",
        "open_recommendation",
    }
)

# Fired signals at or above which the recommendation escalates from "inspect"
# to "ground". Several unrelated faults at once is a different problem from
# one fault repeating.
GROUND_AT_SIGNALS = 3

# Confidence is a statement about the evidence, not about a model. One signal
# firing is a real but narrow case; several agreeing is harder to dismiss.
CONFIDENCE_BY_COUNT = {0: 0.0, 1: 0.6, 2: 0.75, 3: 0.85}
MAX_CONFIDENCE = 0.95


def assess(
    drone_id: str,
    signals: Sequence[MaintenanceSignal],
    *,
    now: datetime,
) -> MaintenanceRecommendation:
    """Turn signals into a recommendation. Deterministic, and final.

    The same signals always produce the same recommendation: there is no
    randomness, no clock-dependence beyond ``generated_at``, and no model.
    """
    signals = list(signals)
    fired = [signal for signal in signals if signal.fired and signal.name in GROUNDING_SIGNALS]

    if not fired:
        return MaintenanceRecommendation(
            drone_id=drone_id,
            recommended=False,
            severity=MaintenanceSeverity.ADVISORY,
            reason=_no_reason(drone_id, signals),
            evidence=[signal.summarise() for signal in signals],
            signals=signals,
            confidence=0.0,
            generated_at=now,
        )

    severity = (
        MaintenanceSeverity.GROUND
        if len(fired) >= GROUND_AT_SIGNALS
        else MaintenanceSeverity.INSPECT
    )
    incident_ids = sorted({id_ for signal in fired for id_ in signal.incident_ids})

    recommendation = MaintenanceRecommendation(
        drone_id=drone_id,
        recommended=True,
        severity=severity,
        reason=_reason(drone_id, fired, severity),
        evidence=[signal.detail for signal in fired],
        signals=signals,
        incident_ids=incident_ids,
        confidence=_confidence(len(fired)),
        generated_at=now,
    )

    logger.info(
        "maintenance: %s -> %s (%s) on %d signals",
        drone_id,
        severity.value,
        recommendation.reason[:60],
        len(fired),
    )
    return recommendation


# ---------------------------------------------------------------------------
# The prose, written deterministically
# ---------------------------------------------------------------------------


def _reason(drone_id: str, fired: Sequence[MaintenanceSignal], severity) -> str:
    """A sentence a reviewer can act on, assembled from the counts.

    Written here rather than left to a model, because the deterministic path
    has to produce a *useful* result with no API key — not a placeholder that
    only becomes readable when one is configured.
    """
    phrases = [f"{signal.observations} {signal.description}" for signal in fired]
    listed = _join(phrases)

    if severity is MaintenanceSeverity.GROUND:
        return (
            f"{drone_id} shows {listed} within the review window. Several "
            "independent problems on one airframe point at the aircraft rather "
            "than at any one subsystem; it should be inspected before it is "
            "assigned further work."
        )
    return (
        f"{drone_id} shows {listed} within the review window. The pattern "
        "suggests the affected subsystem should be inspected before the drone "
        "is assigned another mission."
    )


def _no_reason(drone_id: str, signals: Sequence[MaintenanceSignal]) -> str:
    """Why nothing was recommended — which is also worth saying plainly."""
    near = [
        signal
        for signal in signals
        if signal.observations and not signal.fired and signal.name in GROUNDING_SIGNALS
    ]
    if not near:
        return f"No maintenance signals fired for {drone_id} in the review window."

    listed = _join(
        [f"{s.observations} {s.description} (threshold {s.threshold})" for s in near]
    )
    return (
        f"No maintenance recommended for {drone_id}: {listed} — below the "
        "configured thresholds."
    )


def _confidence(fired: int) -> float:
    return min(MAX_CONFIDENCE, CONFIDENCE_BY_COUNT.get(fired, MAX_CONFIDENCE))


def _join(parts: Sequence[str]) -> str:
    parts = list(parts)
    if len(parts) == 1:
        return parts[0]
    return f"{', '.join(parts[:-1])} and {parts[-1]}"
