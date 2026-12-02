"""PHASE 11 — the countable facts a maintenance recommendation is built from.

Seven signals, each an ordinary function over history that already exists.
There is no model here, no scoring, and nothing learned: a signal is a
``SELECT COUNT(*)`` with a threshold beside it, and that is the whole of it.

Where each one comes from, and why that source:

===========================  ================================================
repeated_communication       Phase 9 incident memory, ``count_occurrences``
repeated_gps                 the same
repeated_battery             the same
incomplete_missions          ``recovery_history.failed_drone`` — a mission
                             this airframe started and could not finish
recovery_burden              incident memory, outcomes RECOVERED / FAILED
distinct_critical_faults     incident memory, CRITICAL rows, distinct types
open_recommendation          ``maintenance_events`` with no ``resolved_at``
===========================  ================================================

The first three, the fifth and the sixth all go through **Phase 9's**
recurrence machinery rather than a second one, which is what section 5 asks
for: ``IncidentMemoryRepository`` is the only thing in this project that
counts how often something happened to a drone.

One consequence worth stating: incident memory holds *concluded* incidents.
An incident still waiting on an operator has not been written yet, so it does
not count toward recurrence — which is the conservative direction to be wrong
in, and is noted as a limitation rather than worked around.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Sequence

from app.config import Settings
from app.maintenance.models import MaintenanceSignal
from app.memory.session import UnitOfWork
from app.simulator.models import IncidentSeverity, IncidentType

logger = logging.getLogger(__name__)

# How many records to pull when a count also needs to name its evidence. Far
# above any threshold, and bounded so a drone with a very bad month cannot
# drag the whole history into memory.
EVIDENCE_LIMIT = 50

# The incident types that get a recurrence signal of their own, and the words
# used for them in a recommendation a person reads.
RECURRING_TYPES = {
    IncidentType.COMMUNICATION_LOST: ("repeated_communication_failures", "communication failures"),
    IncidentType.GPS_DEGRADED: ("repeated_gps_degradation", "GNSS degradation events"),
    IncidentType.LOW_BATTERY: ("repeated_battery_incidents", "battery incidents"),
}

# Memory outcomes that mean this incident needed a recovery to resolve.
RECOVERY_OUTCOMES = ("RECOVERED", "RECOVERY_FAILED")


@dataclass(frozen=True)
class Thresholds:
    """Every number the signals compare against, in one object.

    Read off :class:`~app.config.Settings` rather than written here, so there
    is exactly one place a site changes them and no magic number anywhere in
    this module.
    """

    window_days: int
    recurrence: int
    incomplete_missions: int
    recoveries: int
    distinct_critical: int

    @classmethod
    def from_settings(cls, settings: Settings) -> "Thresholds":
        return cls(
            window_days=settings.maintenance_lookback_days,
            recurrence=settings.maintenance_recurrence_threshold,
            incomplete_missions=settings.maintenance_incomplete_mission_threshold,
            recoveries=settings.maintenance_recovery_threshold,
            distinct_critical=settings.maintenance_distinct_critical_threshold,
        )


def collect_signals(
    uow: UnitOfWork,
    drone_id: str,
    *,
    now: datetime,
    thresholds: Thresholds,
) -> list[MaintenanceSignal]:
    """Every signal for one drone, fired or not.

    Signals that did not fire are returned too. "Two communication failures,
    threshold three" is part of the explanation for why a drone was *not*
    flagged, and a reviewer asking "why is D1 still flying?" deserves the same
    evidence as one asking why it is not.
    """
    since = now - timedelta(days=thresholds.window_days)
    signals = [
        *_recurring_incidents(uow, drone_id, since=since, thresholds=thresholds),
        _incomplete_missions(uow, drone_id, since=since, thresholds=thresholds),
        _recovery_burden(uow, drone_id, since=since, thresholds=thresholds),
        _distinct_critical_faults(uow, drone_id, since=since, thresholds=thresholds),
        _open_recommendation(uow, drone_id, thresholds=thresholds),
    ]

    fired = [signal.name for signal in signals if signal.fired]
    logger.info(
        "maintenance: %s — %d/%d signals fired over %dd%s",
        drone_id,
        len(fired),
        len(signals),
        thresholds.window_days,
        f" ({', '.join(fired)})" if fired else "",
    )
    return signals


# ---------------------------------------------------------------------------
# Signals 1-3: the same fault, again and again
# ---------------------------------------------------------------------------


def _recurring_incidents(
    uow: UnitOfWork,
    drone_id: str,
    *,
    since: datetime,
    thresholds: Thresholds,
) -> list[MaintenanceSignal]:
    """One signal per recurring incident type, via Phase 9's counter."""
    signals: list[MaintenanceSignal] = []

    for incident_type, (name, phrase) in RECURRING_TYPES.items():
        count = uow.memory.count_occurrences(drone_id, incident_type, since=since)
        records = (
            uow.memory.recent(
                drone_id=drone_id,
                incident_type=incident_type,
                since=since,
                limit=EVIDENCE_LIMIT,
            )
            if count
            else []
        )
        signals.append(
            MaintenanceSignal(
                name=name,
                description=phrase,
                observations=count,
                threshold=thresholds.recurrence,
                window_days=thresholds.window_days,
                incident_ids=[row.incident_id for row in records],
                detail=(
                    f"{count} {phrase} recorded on {drone_id}" if count else f"no {phrase}"
                ),
            )
        )

    return signals


# ---------------------------------------------------------------------------
# Signal 4: work this airframe could not finish
# ---------------------------------------------------------------------------


def _incomplete_missions(
    uow: UnitOfWork,
    drone_id: str,
    *,
    since: datetime,
    thresholds: Thresholds,
) -> MaintenanceSignal:
    """Missions started on this drone that someone else had to finish.

    ``recovery_history.failed_drone`` is exactly this, and Phase 2 wrote
    ``count_for_drone`` for it — the comment on that method already called it
    a reliability signal. This is the phase that reads it.
    """
    count = uow.recovery.count_for_drone(drone_id, since=since)
    return MaintenanceSignal(
        name="incomplete_missions",
        description="missions handed away unfinished",
        observations=count,
        threshold=thresholds.incomplete_missions,
        window_days=thresholds.window_days,
        detail=(
            f"{count} missions were taken off {drone_id} before completion"
            if count
            else "no missions were handed away unfinished"
        ),
    )


# ---------------------------------------------------------------------------
# Signal 5: how much recovering this drone has needed
# ---------------------------------------------------------------------------


def _recovery_burden(
    uow: UnitOfWork,
    drone_id: str,
    *,
    since: datetime,
    thresholds: Thresholds,
) -> MaintenanceSignal:
    """Incidents on this drone that needed a recovery to resolve.

    Distinct from the signal above: that one counts missions lost, this one
    counts incidents whose answer was a recovery. A drone can need several
    recoveries on one mission, and a drone can lose a mission without one.
    """
    rows = []
    for outcome in RECOVERY_OUTCOMES:
        rows.extend(
            uow.memory.recent(
                drone_id=drone_id, outcome=outcome, since=since, limit=EVIDENCE_LIMIT
            )
        )

    return MaintenanceSignal(
        name="recovery_burden",
        description="incidents that required a recovery",
        observations=len(rows),
        threshold=thresholds.recoveries,
        window_days=thresholds.window_days,
        incident_ids=sorted({row.incident_id for row in rows}),
        detail=(
            f"{len(rows)} incidents on {drone_id} ended in a recovery"
            if rows
            else "no incidents required a recovery"
        ),
    )


# ---------------------------------------------------------------------------
# Signal 6: several different serious faults
# ---------------------------------------------------------------------------


def _distinct_critical_faults(
    uow: UnitOfWork,
    drone_id: str,
    *,
    since: datetime,
    thresholds: Thresholds,
) -> MaintenanceSignal:
    """How many *kinds* of critical incident this airframe has had.

    Counted distinct on purpose. Three link losses point at one subsystem;
    a link loss, a GNSS failure and a battery fault point at the airframe, and
    that warrants a look on a lower count.
    """
    rows = uow.memory.recent(
        drone_id=drone_id,
        severity=IncidentSeverity.CRITICAL,
        since=since,
        limit=EVIDENCE_LIMIT,
    )
    kinds = sorted({row.incident_type.value for row in rows})

    return MaintenanceSignal(
        name="distinct_critical_faults",
        description="distinct kinds of critical incident",
        observations=len(kinds),
        threshold=thresholds.distinct_critical,
        window_days=thresholds.window_days,
        incident_ids=[row.incident_id for row in rows],
        detail=(
            f"critical incidents of {len(kinds)} kinds: {', '.join(kinds)}"
            if kinds
            else "no critical incidents"
        ),
    )


# ---------------------------------------------------------------------------
# Signal 7: somebody already said so
# ---------------------------------------------------------------------------


def _open_recommendation(
    uow: UnitOfWork,
    drone_id: str,
    *,
    thresholds: Thresholds,
) -> MaintenanceSignal:
    """An unresolved recommendation already on file.

    Not a new problem — a standing one. It keeps a drone flagged across
    reviews even after the incidents that caused it have aged out of the
    window, which is the correct behaviour: the window expiring is not the
    same as an engineer having looked at the aircraft.
    """
    events = uow.maintenance.open_events(drone_id)
    newest = events[0] if events else None

    return MaintenanceSignal(
        name="open_recommendation",
        description="unresolved maintenance recommendations",
        observations=len(events),
        threshold=1,
        window_days=thresholds.window_days,
        detail=(
            f"an unresolved recommendation from {newest.created_at:%Y-%m-%d}: {newest.reason}"
            if newest is not None
            else "no unresolved recommendations"
        ),
    )


def signal_named(signals: Sequence[MaintenanceSignal], name: str) -> Optional[MaintenanceSignal]:
    """Find one signal by name. Used by the policy and by the tests."""
    return next((signal for signal in signals if signal.name == name), None)
