"""PHASE 9 — "have we handled something like this before?"

Structured retrieval over the ``incident_memory`` table. Two deliberate
choices shape the whole module:

**No embeddings.** Phase 8 earned its vector search because a procedure is
prose and prose has no key to match on. A past incident is a row of enums and
foreign keys — incident type, drone, severity — so an exact index lookup is
both faster and more accurate than a similarity score would be. Section 5 of
the brief says to use structured filtering first; there is no second thing
here that needs a vector.

**Specific before general.** "D1 lost its link before" is a far better
precedent than "some drone lost its link before", so the same-airframe query
runs first and the broader one only fills whatever budget is left. Each
returned record says which of the two it came from, so the model can weigh
them differently rather than being handed an undifferentiated list.

Everything in this module reads. There is no write path, no simulator, no
tool, and no way for a retrieved precedent to change anything — which is what
makes "current state wins" (section 11) a structural fact rather than a
convention.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional, Sequence

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.graph.state import PastIncident, RecurrencePattern
from app.memory.orm import IncidentMemoryRow
from app.memory.session import UnitOfWork
from app.simulator.models import Incident

logger = logging.getLogger(__name__)

SAME_DRONE = "same drone and incident type"
SAME_TYPE = "same incident type, another drone"


class MemoryContext(BaseModel):
    """The outcome of one memory lookup. Structured, never a bare list.

    Carries the filters that were applied alongside the results, so a decision
    can be reviewed later without re-running it — and so "nothing similar has
    happened" is distinguishable from "memory was never consulted".
    """

    results: list[PastIncident] = Field(default_factory=list)
    recurrence: Optional[RecurrencePattern] = None
    filters: dict = Field(default_factory=dict)
    considered: int = 0
    available: bool = Field(
        default=True,
        description="False when the database could not be reached.",
    )
    note: str = ""

    @property
    def found(self) -> bool:
        return bool(self.results)

    @property
    def incident_ids(self) -> list[str]:
        """Which memories informed this decision. Logged, and auditable."""
        return [record.incident_id for record in self.results]

    def as_facts(self) -> list[dict]:
        """The shape handed to the decision agent.

        A flat summary per precedent, under its own key in the facts payload
        and clearly separated from both live state and retrieved procedure
        (section 12). The three action fields stay apart, because a proposal
        that was rejected is not a precedent for anything having worked.
        """
        return [
            {
                "incident_id": record.incident_id,
                "when": record.occurred_at.isoformat() if record.occurred_at else None,
                "match": record.match,
                "drone_id": record.drone_id,
                "mission_id": record.mission_id,
                "incident_type": record.incident_type.value,
                "severity": record.severity.value,
                "proposed_action": record.proposed_action,
                "executed_action": record.executed_action,
                "outcome": record.outcome,
                "recovery_status": record.recovery_status,
                "replacement_drone": record.replacement_drone,
                "human_approved": record.human_approved,
                "summary": record.outcome_summary or record.summary,
            }
            for record in self.results
        ]

    def render(self) -> str:
        """The human-readable block, for the demo and the dashboard."""
        if not self.results:
            return "PREVIOUS INCIDENTS\n\n  (no comparable incident on record)"

        lines = ["PREVIOUS INCIDENTS"]
        for record in self.results:
            when = record.occurred_at.strftime("%Y-%m-%d %H:%M") if record.occurred_at else "?"
            lines.append(f"\n  {record.incident_id}  {when}   [{record.match}]")
            lines.append(f"    proposed  {record.proposed_action or '-'}")
            lines.append(f"    executed  {record.executed_action or '(nothing ran)'}")
            lines.append(f"    outcome   {record.outcome or '-'}")
            if record.human_approved is not None:
                lines.append(
                    f"    human     {'approved' if record.human_approved else 'declined'}"
                )
            if record.outcome_summary:
                lines.append(f"    {record.outcome_summary[:70]}")
        return "\n".join(lines)


def to_past_incident(row: IncidentMemoryRow, *, match: str = "") -> PastIncident:
    """One stored row as the project's own contract.

    Section 7: no ORM object is ever handed to the LLM. The conversion happens
    here, once, and everything downstream sees a plain model.
    """
    return PastIncident(
        incident_id=row.incident_id,
        incident_type=row.incident_type,
        severity=row.severity,
        drone_id=row.drone_id,
        mission_id=row.mission_id,
        summary=row.incident_summary,
        proposed_action=row.proposed_action,
        executed_action=row.executed_action,
        decision_reason=row.decision_reason,
        recovery_status=row.recovery_status,
        replacement_drone=row.replacement_drone,
        resume_point=row.resume_point,
        outcome=row.outcome,
        outcome_summary=row.outcome_summary,
        human_approved=row.human_approved,
        occurred_at=row.created_at,
        match=match,
    )


@dataclass
class IncidentMemoryRecall:
    """Reads past incidents. Holds a session factory and nothing else.

        recall = IncidentMemoryRecall(factory)
        context = recall.for_incident(incident)

    It has no simulator, no tools and no write path, which a test asserts. The
    most it can do is return rows.
    """

    factory: Optional[sessionmaker[Session]] = None
    settings: Optional[Settings] = None

    def __post_init__(self) -> None:
        self.settings = self.settings or get_settings()

    # -- the interface ------------------------------------------------------

    def for_incident(
        self,
        incident: Incident,
        *,
        limit: Optional[int] = None,
        lookback_days: Optional[int] = None,
    ) -> MemoryContext:
        """Precedents for this incident, most specific first.

        Two queries, in order: this drone with this kind of incident, then any
        drone with this kind of incident. The second only fills whatever
        budget the first left, and never re-offers a record the first already
        returned.
        """
        limit = limit if limit is not None else self.settings.memory_top_k
        lookback_days = (
            lookback_days if lookback_days is not None else self.settings.memory_lookback_days
        )
        since = incident.detected_at - timedelta(days=lookback_days)

        filters = {
            "incident_type": incident.type.value,
            "drone_id": incident.drone_id,
            "lookback_days": lookback_days,
            "limit": limit,
        }

        try:
            with UnitOfWork(self.factory) as uow:
                same_drone = uow.memory.recent(
                    incident_type=incident.type,
                    drone_id=incident.drone_id,
                    exclude_incident=incident.id,
                    since=since,
                    limit=limit,
                )
                remaining = limit - len(same_drone)
                broader: list[IncidentMemoryRow] = []
                if remaining > 0:
                    seen = {row.incident_id for row in same_drone}
                    candidates = uow.memory.recent(
                        incident_type=incident.type,
                        exclude_incident=incident.id,
                        since=since,
                        limit=limit + len(same_drone),
                    )
                    broader = [row for row in candidates if row.incident_id not in seen][
                        :remaining
                    ]

                recurrence = self._recurrence(uow, incident, since=since)
                results = [to_past_incident(row, match=SAME_DRONE) for row in same_drone] + [
                    to_past_incident(row, match=SAME_TYPE) for row in broader
                ]
        except Exception as exc:  # noqa: BLE001 - surfaced, never fatal
            # A database that is down must not stop an aircraft being
            # recovered. The decision agent proceeds on current state, and
            # this note is what tells a reviewer it had no history.
            logger.warning("memory recall unavailable: %s", exc)
            return MemoryContext(
                filters=filters,
                available=False,
                note=f"Incident memory was unavailable: {exc}",
            )

        logger.info(
            "memory: %d precedents for %s (%s on %s) — same drone %d, same type %d, ids=%s",
            len(results),
            incident.id,
            incident.type.value,
            incident.drone_id or "-",
            len(same_drone),
            len(broader),
            [r.incident_id for r in results] or "none",
        )

        return MemoryContext(
            results=results,
            recurrence=recurrence,
            filters=filters,
            considered=len(results),
            note="" if results else "No comparable incident is on record.",
        )

    # -- internals ----------------------------------------------------------

    def _recurrence(self, uow: UnitOfWork, incident: Incident, *, since) -> RecurrencePattern:
        """How often this airframe has had this kind of incident lately.

        Counted over the recurrence window, which is deliberately shorter than
        the retrieval lookback: a precedent from three months ago is still
        useful context, while "three times in three months" is not a pattern
        worth acting on.
        """
        if not incident.drone_id:
            return RecurrencePattern(incident_type=incident.type, window_days=0)

        window = self.settings.memory_recurrence_window_days
        occurrences = uow.memory.count_occurrences(
            incident.drone_id,
            incident.type,
            since=incident.detected_at - timedelta(days=window),
        )
        return RecurrencePattern(
            drone_id=incident.drone_id,
            incident_type=incident.type,
            occurrences=occurrences,
            window_days=window,
            is_recurring=occurrences >= self.settings.memory_recurrence_threshold,
        )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def try_build_recall(
    factory: Optional[sessionmaker[Session]] = None,
    settings: Optional[Settings] = None,
) -> Optional[IncidentMemoryRecall]:
    """A recall component, or ``None`` when memory is switched off.

    ``None`` is a supported mode, not an error: the workflow then has no
    memory node at all and the decision agent reasons from current state and
    retrieved procedure, exactly as it did in Phase 8.
    """
    settings = settings or get_settings()
    if not settings.memory_enabled:
        logger.info("incident memory is disabled; no precedents will be retrieved")
        return None
    return IncidentMemoryRecall(factory=factory, settings=settings)
