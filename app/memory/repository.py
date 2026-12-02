"""PHASE 2 — repositories. PHASE 9 — the memory query.

Each repository wraps one aggregate and takes a ``Session`` it does not own.
That is the whole trick behind the transaction requirement: several
repositories can share one session, so a handover's four writes commit or roll
back together. A repository that opened its own session would make that
impossible.

Two shapes of table, two shapes of repository:

* **Current state** (drones, missions) — ``upsert``. The simulator changes the
  same rows constantly, and the row is the current truth.
* **History** (incidents, decisions, actions, recovery, maintenance) —
  ``record``/``add``, append-only. Rewriting history would destroy the signal
  Phase 11 and Phase 12 both depend on.

Phase 9's operational memory ("have we handled this before?") is
:meth:`IncidentRepository.similar_past_incidents`. It is a filtered SQL query,
not a semantic-memory framework — the fields are structured and the filter is
exact, so an index does the job an embedding would do worse.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Optional, Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, selectinload

from app.memory.mapping import (
    checkpoint_to_values,
    drone_to_values,
    incident_to_values,
    mission_to_values,
    row_to_drone,
    row_to_incident,
    row_to_mission,
)
from app.memory.orm import (
    ActionRow,
    DecisionRow,
    DroneRow,
    IncidentMemoryRow,
    IncidentRow,
    MaintenanceEventRow,
    MissionCheckpointRow,
    MissionRow,
    RecoveryHistoryRow,
)
from app.simulator.models import (
    Drone,
    DroneStatus,
    Incident,
    IncidentType,
    Mission,
    MissionCheckpoint,
    MissionStatus,
)

logger = logging.getLogger(__name__)


class Repository:
    """Base class. Holds a session; never opens or closes one."""

    def __init__(self, session: Session) -> None:
        self.session = session


# ---------------------------------------------------------------------------
# Current state
# ---------------------------------------------------------------------------


class DroneRepository(Repository):
    """Current drone state."""

    def create(self, drone: Drone) -> Drone:
        self.session.add(DroneRow(**drone_to_values(drone)))
        self.session.flush()
        return drone

    def upsert(self, drone: Drone) -> Drone:
        """Insert, or overwrite every column if the id already exists.

        A single ``INSERT ... ON CONFLICT DO UPDATE`` rather than a SELECT
        followed by an INSERT or UPDATE: one round trip, and no window between
        the read and the write for another writer to slip into.
        """
        values = drone_to_values(drone)
        statement = pg_insert(DroneRow).values(**values)
        statement = statement.on_conflict_do_update(
            index_elements=[DroneRow.id],
            set_={key: statement.excluded[key] for key in values if key != "id"},
        )
        self.session.execute(statement)
        return drone

    def upsert_many(self, drones: Sequence[Drone]) -> None:
        for drone in drones:
            self.upsert(drone)

    def get(self, drone_id: str) -> Optional[Drone]:
        row = self.session.get(DroneRow, drone_id)
        return row_to_drone(row) if row else None

    def list(self, *, status: Optional[DroneStatus] = None) -> list[Drone]:
        statement = select(DroneRow).order_by(DroneRow.id)
        if status is not None:
            statement = statement.where(DroneRow.status == status)
        return [row_to_drone(row) for row in self.session.scalars(statement)]

    def update_battery(self, drone_id: str, battery: float) -> None:
        """Targeted update for the change that happens most often.

        The generic ``upsert`` would do, but battery moves on almost every
        simulator tick and writing eleven columns to change one is wasteful.
        """
        row = self.session.get(DroneRow, drone_id)
        if row is None:
            raise LookupError(f"No such drone: {drone_id}")
        row.battery = float(battery)

    def set_status(self, drone_id: str, status: DroneStatus) -> None:
        row = self.session.get(DroneRow, drone_id)
        if row is None:
            raise LookupError(f"No such drone: {drone_id}")
        row.status = status

    def count(self) -> int:
        return self.session.scalar(select(func.count()).select_from(DroneRow)) or 0


class MissionRepository(Repository):
    """Current mission state, plus its checkpoints."""

    def create(self, mission: Mission) -> Mission:
        self.session.add(MissionRow(**mission_to_values(mission)))
        self.session.flush()
        for checkpoint in mission.checkpoints:
            self.add_checkpoint(mission.id, checkpoint)
        return mission

    def upsert(self, mission: Mission) -> Mission:
        values = mission_to_values(mission)
        statement = pg_insert(MissionRow).values(**values)
        statement = statement.on_conflict_do_update(
            index_elements=[MissionRow.id],
            set_={key: statement.excluded[key] for key in values if key != "id"},
        )
        self.session.execute(statement)
        return mission

    def get(self, mission_id: str) -> Optional[Mission]:
        statement = (
            select(MissionRow)
            .options(selectinload(MissionRow.checkpoints))
            .where(MissionRow.id == mission_id)
        )
        row = self.session.scalars(statement).one_or_none()
        return row_to_mission(row) if row else None

    def list(self, *, status: Optional[MissionStatus] = None) -> list[Mission]:
        statement = (
            select(MissionRow)
            .options(selectinload(MissionRow.checkpoints))
            .order_by(MissionRow.id)
        )
        if status is not None:
            statement = statement.where(MissionRow.status == status)
        return [row_to_mission(row) for row in self.session.scalars(statement)]

    def assign(self, mission_id: str, drone_id: Optional[str]) -> None:
        """Set both sides of the drone/mission link.

        Kept as one method because the two writes are one fact. Doing them
        separately is how ``missions.assigned_drone`` and
        ``drones.current_mission`` end up disagreeing.
        """
        mission = self.session.get(MissionRow, mission_id)
        if mission is None:
            raise LookupError(f"No such mission: {mission_id}")

        if mission.assigned_drone and mission.assigned_drone != drone_id:
            previous = self.session.get(DroneRow, mission.assigned_drone)
            if previous is not None and previous.current_mission == mission_id:
                previous.current_mission = None

        mission.assigned_drone = drone_id
        if drone_id is not None:
            drone = self.session.get(DroneRow, drone_id)
            if drone is None:
                raise LookupError(f"No such drone: {drone_id}")
            drone.current_mission = mission_id

    def update_progress(self, mission_id: str, progress: float) -> None:
        row = self.session.get(MissionRow, mission_id)
        if row is None:
            raise LookupError(f"No such mission: {mission_id}")
        row.progress = float(progress)

    def add_checkpoint(self, mission_id: str, checkpoint: MissionCheckpoint) -> None:
        """Append a checkpoint and point ``resume_point`` at it."""
        self.session.add(MissionCheckpointRow(**checkpoint_to_values(mission_id, checkpoint)))
        row = self.session.get(MissionRow, mission_id)
        if row is not None:
            row.resume_point = checkpoint.label

    def replace_checkpoints(self, mission: Mission) -> None:
        """Make the stored checkpoints match the mission's exactly.

        For full-snapshot writes (``StatePersister.save_world``), where
        appending would duplicate every checkpoint on each save. Incremental
        writes use :meth:`add_checkpoint` instead, which is the normal path.
        """
        self.session.execute(
            delete(MissionCheckpointRow).where(MissionCheckpointRow.mission_id == mission.id)
        )
        for checkpoint in mission.checkpoints:
            self.session.add(
                MissionCheckpointRow(**checkpoint_to_values(mission.id, checkpoint))
            )

    def latest_checkpoint(self, mission_id: str) -> Optional[MissionCheckpoint]:
        from app.memory.mapping import row_to_checkpoint

        statement = (
            select(MissionCheckpointRow)
            .where(MissionCheckpointRow.mission_id == mission_id)
            .order_by(MissionCheckpointRow.created_at.desc(), MissionCheckpointRow.id.desc())
            .limit(1)
        )
        row = self.session.scalars(statement).one_or_none()
        return row_to_checkpoint(row) if row else None

    def remaining_work(self, mission_id: str) -> Optional[float]:
        """Read the generated column straight from PostgreSQL.

        Exists mainly to prove the column is real and kept in step with
        ``progress`` by the database rather than by application code.
        """
        return self.session.scalar(
            select(MissionRow.remaining_work).where(MissionRow.id == mission_id)
        )


# ---------------------------------------------------------------------------
# History (append-only)
# ---------------------------------------------------------------------------


class IncidentRepository(Repository):
    def create(self, incident: Incident) -> Incident:
        self.session.add(IncidentRow(**incident_to_values(incident)))
        self.session.flush()
        return incident

    def upsert(self, incident: Incident) -> Incident:
        """Incidents are append-only in spirit, but their *status* moves.

        OPEN -> ANALYZING -> AWAITING_APPROVAL -> RESOLVED is a lifecycle on
        one row, not five rows. The evidence and detection time never change.
        """
        values = incident_to_values(incident)
        statement = pg_insert(IncidentRow).values(**values)
        statement = statement.on_conflict_do_update(
            index_elements=[IncidentRow.id],
            set_={key: statement.excluded[key] for key in values if key != "id"},
        )
        self.session.execute(statement)
        return incident

    def get(self, incident_id: str) -> Optional[Incident]:
        row = self.session.get(IncidentRow, incident_id)
        return row_to_incident(row) if row else None

    def list(
        self,
        *,
        drone_id: Optional[str] = None,
        mission_id: Optional[str] = None,
        incident_type: Optional[IncidentType] = None,
        limit: int = 100,
    ) -> list[Incident]:
        statement = select(IncidentRow).order_by(IncidentRow.detected_at.desc()).limit(limit)
        if drone_id:
            statement = statement.where(IncidentRow.drone_id == drone_id)
        if mission_id:
            statement = statement.where(IncidentRow.mission_id == mission_id)
        if incident_type:
            statement = statement.where(IncidentRow.type == incident_type)
        return [row_to_incident(row) for row in self.session.scalars(statement)]

    def count_recent(
        self,
        drone_id: str,
        incident_type: IncidentType,
        *,
        since: datetime,
    ) -> int:
        """How often this has happened to this airframe lately.

        The query the Phase 11 maintenance agent is built on. Served by
        ``ix_incidents_drone_detected``.
        """
        return (
            self.session.scalar(
                select(func.count())
                .select_from(IncidentRow)
                .where(
                    IncidentRow.drone_id == drone_id,
                    IncidentRow.type == incident_type,
                    IncidentRow.detected_at >= since,
                )
            )
            or 0
        )

    def similar_past_incidents(
        self,
        incident: Incident,
        *,
        lookback_days: int = 90,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """PHASE 9 — "have we handled something like this before?"

        Returns past incidents of the same type and severity, each with the
        decision taken and how the recovery ended. One join, one index, no
        embeddings: the fields are structured and the match is exact, so a
        vector search would be a slower way to get a worse answer.

        Excludes the incident being asked about, so an incident already written
        to the database cannot be offered as a precedent for itself.
        """
        cutoff = incident.detected_at - timedelta(days=lookback_days)
        statement = (
            select(
                IncidentRow.id,
                IncidentRow.type,
                IncidentRow.severity,
                IncidentRow.detected_at,
                DecisionRow.action,
                DecisionRow.reason,
                DecisionRow.confidence,
                RecoveryHistoryRow.outcome,
                RecoveryHistoryRow.recovery_seconds,
            )
            .select_from(IncidentRow)
            .outerjoin(DecisionRow, DecisionRow.incident_id == IncidentRow.id)
            .outerjoin(RecoveryHistoryRow, RecoveryHistoryRow.incident_id == IncidentRow.id)
            .where(
                IncidentRow.type == incident.type,
                IncidentRow.severity == incident.severity,
                IncidentRow.detected_at >= cutoff,
                IncidentRow.id != incident.id,
            )
            .order_by(IncidentRow.detected_at.desc())
            .limit(limit)
        )
        return [dict(row._mapping) for row in self.session.execute(statement)]


class DecisionRepository(Repository):
    def create(
        self,
        *,
        incident_id: str,
        action: str,
        reason: str,
        confidence: float,
        selected_drone: Optional[str] = None,
        arguments: Optional[dict] = None,
        safety_verdict: Optional[str] = None,
        safety_checks: Optional[dict] = None,
        rag_sources: Optional[Sequence[str]] = None,
        langsmith_run_id: Optional[str] = None,
        created_at: Optional[datetime] = None,
    ) -> DecisionRow:
        """Record a proposed action and its rationale.

        Returns the ORM row rather than a domain model because the caller
        almost always needs the server-generated ``id`` to attach actions to.
        There is no Pydantic decision model yet — Phase 5 defines it, and this
        signature will take it then.
        """
        row = DecisionRow(
            incident_id=incident_id,
            action=action,
            arguments=arguments or {},
            reason=reason,
            confidence=float(confidence),
            selected_drone=selected_drone,
            safety_verdict=safety_verdict,
            safety_checks=safety_checks or {},
            rag_sources=list(rag_sources or []),
            langsmith_run_id=langsmith_run_id,
        )
        if created_at is not None:
            row.created_at = created_at
        self.session.add(row)
        self.session.flush()  # populate row.id for any actions that follow
        return row

    def get(self, decision_id: int) -> Optional[DecisionRow]:
        return self.session.get(DecisionRow, decision_id)

    def set_safety(
        self,
        decision_id: int,
        *,
        verdict: str,
        checks: Optional[dict] = None,
    ) -> None:
        """Record the safety engine's ruling against a proposal (Phase 6).

        The columns have existed since Phase 2 and were left empty until there
        was an engine to fill them. Storing the individual checks, not just the
        verdict, is what lets someone answer "why was that blocked?" a week
        later without re-running anything.
        """
        row = self.session.get(DecisionRow, decision_id)
        if row is None:
            raise LookupError(f"No such decision: {decision_id}")
        row.safety_verdict = verdict
        row.safety_checks = checks or {}

    def for_incident(self, incident_id: str) -> list[DecisionRow]:
        statement = (
            select(DecisionRow)
            .where(DecisionRow.incident_id == incident_id)
            .order_by(DecisionRow.created_at)
        )
        return list(self.session.scalars(statement))


class ActionRepository(Repository):
    def create(
        self,
        *,
        decision_id: int,
        tool_name: str,
        status: str,
        arguments: Optional[dict] = None,
        result: Optional[dict] = None,
        created_at: Optional[datetime] = None,
    ) -> ActionRow:
        row = ActionRow(
            decision_id=decision_id,
            tool_name=tool_name,
            arguments=arguments or {},
            status=status,
            result=result or {},
        )
        if created_at is not None:
            row.created_at = created_at
        self.session.add(row)
        self.session.flush()
        return row

    def for_decision(self, decision_id: int) -> list[ActionRow]:
        statement = (
            select(ActionRow)
            .where(ActionRow.decision_id == decision_id)
            .order_by(ActionRow.created_at)
        )
        return list(self.session.scalars(statement))


class RecoveryRepository(Repository):
    def record(
        self,
        *,
        outcome: str,
        incident_id: Optional[str] = None,
        mission_id: Optional[str] = None,
        failed_drone: Optional[str] = None,
        replacement_drone: Optional[str] = None,
        resume_point: Optional[str] = None,
        recovery_seconds: Optional[float] = None,
        created_at: Optional[datetime] = None,
    ) -> RecoveryHistoryRow:
        row = RecoveryHistoryRow(
            incident_id=incident_id,
            mission_id=mission_id,
            failed_drone=failed_drone,
            replacement_drone=replacement_drone,
            resume_point=resume_point,
            outcome=outcome,
            recovery_seconds=recovery_seconds,
        )
        if created_at is not None:
            row.created_at = created_at
        self.session.add(row)
        self.session.flush()
        return row

    def for_mission(self, mission_id: str) -> list[RecoveryHistoryRow]:
        statement = (
            select(RecoveryHistoryRow)
            .where(RecoveryHistoryRow.mission_id == mission_id)
            .order_by(RecoveryHistoryRow.created_at)
        )
        return list(self.session.scalars(statement))

    def count_for_drone(self, drone_id: str, *, since: Optional[datetime] = None) -> int:
        """How often this drone has had to be recovered.

        A Phase 11 reliability signal: an airframe that keeps handing its work
        away is worth inspecting even if no single incident looked serious.
        """
        statement = (
            select(func.count())
            .select_from(RecoveryHistoryRow)
            .where(RecoveryHistoryRow.failed_drone == drone_id)
        )
        if since is not None:
            statement = statement.where(RecoveryHistoryRow.created_at >= since)
        return self.session.scalar(statement) or 0


class IncidentMemoryRepository(Repository):
    """PHASE 9 — the persistent record of how past incidents turned out.

    Structured retrieval, not semantic. The fields being matched on —
    incident type, drone, severity — are enums and foreign keys, so an exact
    index lookup is both faster and more accurate than an embedding would be.
    Phase 8 earned its vector search because prose has no key to match on;
    this does not, and adding one would be a slower way to get a worse answer.

    Everything here is read-only except :meth:`remember`, and nothing here
    touches the simulator.
    """

    def remember(
        self,
        *,
        incident_id: str,
        incident_type: IncidentType,
        severity: IncidentSeverity,
        proposed_action: str,
        outcome: str,
        mission_id: Optional[str] = None,
        drone_id: Optional[str] = None,
        incident_summary: str = "",
        executed_action: Optional[str] = None,
        decision_reason: str = "",
        decision_confidence: Optional[float] = None,
        safety_verdict: Optional[str] = None,
        human_approved: Optional[bool] = None,
        human_responder: Optional[str] = None,
        recovery_status: Optional[str] = None,
        replacement_drone: Optional[str] = None,
        resume_point: Optional[str] = None,
        outcome_summary: str = "",
        visual_summary: Optional[str] = None,
        created_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
    ) -> IncidentMemoryRow:
        """Write, or overwrite, the memory of one incident.

        An upsert on ``incident_id``, which is unique. Concluding the same
        incident twice updates its row rather than recording a second history
        for one event — so a replayed run, a retried write or a resumed
        human-approval thread all leave exactly one memory behind.

        Note what is *not* stored: no prompt, no model transcript, no
        credential, no telemetry, and from Phase 10 no image — a visual
        finding is stored as a sentence, never as pixels.
        """
        values = {
            "incident_id": incident_id,
            "mission_id": mission_id,
            "drone_id": drone_id,
            "incident_type": incident_type,
            "severity": severity,
            "incident_summary": incident_summary,
            "proposed_action": proposed_action,
            "executed_action": executed_action,
            "decision_reason": decision_reason,
            "decision_confidence": decision_confidence,
            "safety_verdict": safety_verdict,
            "human_approved": human_approved,
            "human_responder": human_responder,
            "recovery_status": recovery_status,
            "replacement_drone": replacement_drone,
            "resume_point": resume_point,
            "outcome": outcome,
            "outcome_summary": outcome_summary,
            "visual_summary": visual_summary,
            "completed_at": completed_at,
        }
        if created_at is not None:
            values["created_at"] = created_at

        statement = (
            pg_insert(IncidentMemoryRow)
            .values(**values)
            .on_conflict_do_update(
                index_elements=[IncidentMemoryRow.incident_id],
                # created_at is deliberately absent from the update: when an
                # incident is concluded again, it did not happen again.
                set_={k: v for k, v in values.items() if k not in {"incident_id", "created_at"}},
            )
            .returning(IncidentMemoryRow)
        )
        row = self.session.scalars(statement).one()
        self.session.flush()
        logger.info(
            "memory: stored %s (%s on %s) -> %s",
            incident_id,
            incident_type.value,
            drone_id or "-",
            outcome,
        )
        return row

    # -- reads --------------------------------------------------------------

    def get(self, incident_id: str) -> Optional[IncidentMemoryRow]:
        return self.session.scalars(
            select(IncidentMemoryRow).where(IncidentMemoryRow.incident_id == incident_id)
        ).one_or_none()

    def count(self) -> int:
        return self.session.scalar(select(func.count()).select_from(IncidentMemoryRow)) or 0

    def recent(
        self,
        *,
        incident_type: Optional[IncidentType] = None,
        drone_id: Optional[str] = None,
        mission_id: Optional[str] = None,
        severity: Optional[IncidentSeverity] = None,
        outcome: Optional[str] = None,
        exclude_incident: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: int = 5,
    ) -> list[IncidentMemoryRow]:
        """Matching memories, most recent first.

        Every filter is optional and every one of them is an exact match. The
        caller decides which combination to ask for; this does not guess, does
        not widen a query that returned nothing, and does not rank by anything
        but recency. Choosing *which* queries to run, and in what order, is
        :mod:`app.memory.recall`'s job.
        """
        statement = select(IncidentMemoryRow)

        if incident_type is not None:
            statement = statement.where(IncidentMemoryRow.incident_type == incident_type)
        if drone_id is not None:
            statement = statement.where(IncidentMemoryRow.drone_id == drone_id)
        if mission_id is not None:
            statement = statement.where(IncidentMemoryRow.mission_id == mission_id)
        if severity is not None:
            statement = statement.where(IncidentMemoryRow.severity == severity)
        if outcome is not None:
            statement = statement.where(IncidentMemoryRow.outcome == outcome)
        if exclude_incident is not None:
            # An incident is never its own precedent.
            statement = statement.where(IncidentMemoryRow.incident_id != exclude_incident)
        if since is not None:
            statement = statement.where(IncidentMemoryRow.created_at >= since)

        statement = statement.order_by(
            IncidentMemoryRow.created_at.desc(), IncidentMemoryRow.id.desc()
        ).limit(limit)
        return list(self.session.scalars(statement))

    def count_occurrences(
        self,
        drone_id: str,
        incident_type: IncidentType,
        *,
        since: Optional[datetime] = None,
    ) -> int:
        """How many times this airframe has had this kind of incident.

        Section 14: make the pattern retrievable, and stop there. Deciding
        that three link losses in a week means a radio fault is Phase 11's
        job, not this query's.
        """
        statement = (
            select(func.count())
            .select_from(IncidentMemoryRow)
            .where(
                IncidentMemoryRow.drone_id == drone_id,
                IncidentMemoryRow.incident_type == incident_type,
            )
        )
        if since is not None:
            statement = statement.where(IncidentMemoryRow.created_at >= since)
        return self.session.scalar(statement) or 0


class MaintenanceRepository(Repository):
    """Recommendations to inspect an airframe. Written by the Phase 11 review.

    Append-mostly and never destructive: a recommendation is resolved, not
    deleted, so the history of what was flagged and when survives the fix.
    """

    def create(
        self,
        *,
        drone_id: str,
        reason: str,
        severity: str,
        status: str = "RECOMMENDED",
        evidence: Optional[dict] = None,
        created_at: Optional[datetime] = None,
    ) -> MaintenanceEventRow:
        row = MaintenanceEventRow(
            drone_id=drone_id,
            reason=reason,
            severity=severity,
            status=status,
            evidence=evidence or {},
        )
        if created_at is not None:
            row.created_at = created_at
        self.session.add(row)
        self.session.flush()
        return row

    def open_events(self, drone_id: Optional[str] = None) -> list[MaintenanceEventRow]:
        statement = (
            select(MaintenanceEventRow)
            .where(MaintenanceEventRow.resolved_at.is_(None))
            .order_by(MaintenanceEventRow.created_at.desc())
        )
        if drone_id:
            statement = statement.where(MaintenanceEventRow.drone_id == drone_id)
        return list(self.session.scalars(statement))

    def latest_open(self, drone_id: str) -> Optional[MaintenanceEventRow]:
        """The active recommendation for this drone, if there is one.

        What makes the periodic review idempotent: a second pass over
        unchanged history finds this row and updates it rather than adding a
        second recommendation for the same standing problem.
        """
        events = self.open_events(drone_id)
        return events[0] if events else None

    def open_by_drone(self) -> dict[str, MaintenanceEventRow]:
        """Every drone with an active recommendation, newest per drone.

        One query for the whole fleet, because the assignment constraint asks
        this question for every candidate and a query per drone would put a
        round trip inside a scoring loop.
        """
        latest: dict[str, MaintenanceEventRow] = {}
        for row in self.open_events():
            latest.setdefault(row.drone_id, row)
        return latest

    def refresh(
        self,
        event_id: int,
        *,
        reason: str,
        severity: str,
        evidence: Optional[dict] = None,
        status: Optional[str] = None,
    ) -> MaintenanceEventRow:
        """Update an active recommendation in place.

        ``created_at`` is deliberately untouched: the problem was first seen
        when it was first seen, and a daily review must not keep resetting the
        clock on how long an airframe has been waiting for attention.
        """
        row = self.session.get(MaintenanceEventRow, event_id)
        if row is None:
            raise LookupError(f"No such maintenance event: {event_id}")
        row.reason = reason
        row.severity = severity
        if evidence is not None:
            row.evidence = evidence
        if status is not None:
            row.status = status
        self.session.flush()
        return row

    def acknowledge(self, event_id: int) -> MaintenanceEventRow:
        """A person has seen it. The drone stays out of future assignments."""
        row = self.session.get(MaintenanceEventRow, event_id)
        if row is None:
            raise LookupError(f"No such maintenance event: {event_id}")
        row.status = "ACKNOWLEDGED"
        row.acknowledged = True
        self.session.flush()
        return row

    def resolve(self, event_id: int, resolved_at: datetime) -> None:
        """Close it. The row stays; only its status and timestamp change."""
        row = self.session.get(MaintenanceEventRow, event_id)
        if row is None:
            raise LookupError(f"No such maintenance event: {event_id}")
        row.status = "RESOLVED"
        row.resolved_at = resolved_at

    def history(self, drone_id: str, *, limit: int = 20) -> list[MaintenanceEventRow]:
        """Everything ever recommended for this drone, newest first."""
        statement = (
            select(MaintenanceEventRow)
            .where(MaintenanceEventRow.drone_id == drone_id)
            .order_by(MaintenanceEventRow.created_at.desc(), MaintenanceEventRow.id.desc())
            .limit(limit)
        )
        return list(self.session.scalars(statement))


# ---------------------------------------------------------------------------
# Maintenance of the store itself
# ---------------------------------------------------------------------------


def clear_all(session: Session) -> None:
    """Delete every row, children first.

    For tests and for ``scripts/init_db.py --reset``. Deliberately not exposed
    on a repository: wiping the fleet is not an operation any part of the
    running system should be able to reach for.
    """
    for model in (
        ActionRow,
        DecisionRow,
        RecoveryHistoryRow,
        MaintenanceEventRow,
        MissionCheckpointRow,
        IncidentRow,
        MissionRow,
        DroneRow,
    ):
        session.execute(delete(model))
