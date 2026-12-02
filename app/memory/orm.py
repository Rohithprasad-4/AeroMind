"""PHASE 2 — SQLAlchemy models. The single source of truth for the schema.

``data/schema.sql`` is now *generated* from this metadata
(``python scripts/dump_schema.py``) and Alembic autogenerates migrations from
it. One definition, so the table and the code cannot drift apart.

Three decisions worth being able to defend:

**Enums are VARCHAR with a CHECK constraint, not native PostgreSQL enum types.**
``native_enum=False`` gives the same validation at the database level, but
adding a value later is a constraint change rather than an ``ALTER TYPE``,
which in PostgreSQL cannot run inside a transaction and cannot be reversed.
For a system whose status vocabulary will grow, that trade is worth making.

**Structured-but-schemaless payloads are JSONB.** Incident evidence, tool
arguments and tool results have no fixed shape — evidence from a GPS incident
and evidence from an obstacle share nothing. JSONB keeps them queryable without
inventing a column per sensor.

**``missions.remaining_work`` is a generated column.** The brief lists it as a
field; the domain computes it as ``100 - progress``. Storing it as an ordinary
column would let the two disagree after any partial write. ``GENERATED ALWAYS
AS`` makes that impossible: the column is there to be read and queried, and
PostgreSQL keeps it honest.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Index,
    MetaData,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.simulator.models import (
    DroneStatus,
    IncidentSeverity,
    IncidentStatus,
    IncidentType,
    MissionPriority,
    MissionStatus,
)

# Predictable constraint and index names. Without this, Alembic autogenerate
# produces migrations full of unnamed constraints that cannot be dropped later.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _enum(python_enum, name: str) -> SAEnum:
    """A VARCHAR column constrained to the members of a Python enum."""
    return SAEnum(
        python_enum,
        name=name,
        native_enum=False,
        # SQLAlchemy 2.0 defaults this to False, which would give a plain
        # VARCHAR with no database-level validation at all — the application
        # would be the only thing stopping a bad status. On.
        create_constraint=True,
        length=32,
        values_callable=lambda e: [member.value for member in e],
        validate_strings=True,
    )


TS = DateTime(timezone=True)


class DroneRow(Base):
    """Current state of one drone. Updated in place; history lives elsewhere."""

    __tablename__ = "drones"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[DroneStatus] = mapped_column(
        _enum(DroneStatus, "drone_status"), nullable=False
    )
    battery: Mapped[float] = mapped_column(Float, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    capabilities: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default="{}"
    )
    # Intentionally NOT a foreign key to missions. drones.current_mission and
    # missions.assigned_drone would form a circular dependency, making inserts
    # order-sensitive and deletes painful. missions.assigned_drone is the
    # authoritative link; this column is the denormalised reverse view.
    current_mission: Mapped[str | None] = mapped_column(String(32), nullable=True)
    home_site_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    health: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    last_seen: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())

    __table_args__ = (
        CheckConstraint("battery >= 0 AND battery <= 100", name="battery_range"),
        # "Which drones can take work?" runs on every resource decision.
        Index("ix_drones_status", "status"),
    )


class MissionRow(Base):
    __tablename__ = "missions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    priority: Mapped[MissionPriority] = mapped_column(
        _enum(MissionPriority, "mission_priority"), nullable=False
    )
    status: Mapped[MissionStatus] = mapped_column(
        _enum(MissionStatus, "mission_status"), nullable=False
    )
    assigned_drone: Mapped[str | None] = mapped_column(
        ForeignKey("drones.id", ondelete="SET NULL"), nullable=True
    )
    progress: Mapped[float] = mapped_column(Float, nullable=False, server_default="0")
    # Derived, and derived in the database so it cannot drift from progress.
    remaining_work: Mapped[float] = mapped_column(
        Float, Computed("100 - progress", persisted=True), nullable=False
    )
    target_lat: Mapped[float] = mapped_column(Float, nullable=False)
    target_lon: Mapped[float] = mapped_column(Float, nullable=False)
    required_capabilities: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default="{}"
    )
    estimated_duration_minutes: Mapped[float] = mapped_column(
        Float, nullable=False, server_default="30"
    )
    deadline: Mapped[datetime | None] = mapped_column(TS, nullable=True)
    resume_point: Mapped[str | None] = mapped_column(String(64), nullable=True)
    previous_drones: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default="{}"
    )
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(TS, nullable=True)

    checkpoints: Mapped[list["MissionCheckpointRow"]] = relationship(
        back_populates="mission",
        cascade="all, delete-orphan",
        order_by="MissionCheckpointRow.created_at",
    )

    __table_args__ = (
        CheckConstraint("progress >= 0 AND progress <= 100", name="progress_range"),
        # "What is still open?" and "what is this drone committed to?"
        Index("ix_missions_status", "status"),
        Index("ix_missions_assigned_drone", "assigned_drone"),
    )


class MissionCheckpointRow(Base):
    """Resumable points. Append-only — a checkpoint is a historical fact."""

    __tablename__ = "mission_checkpoints"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    mission_id: Mapped[str] = mapped_column(
        ForeignKey("missions.id", ondelete="CASCADE"), nullable=False
    )
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    progress: Mapped[float] = mapped_column(Float, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())

    mission: Mapped[MissionRow] = relationship(back_populates="checkpoints")

    __table_args__ = (
        # "The latest checkpoint for this mission" is read on every recovery.
        Index("ix_checkpoints_mission_created", "mission_id", "created_at"),
    )


class IncidentRow(Base):
    __tablename__ = "incidents"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    mission_id: Mapped[str | None] = mapped_column(
        ForeignKey("missions.id", ondelete="SET NULL"), nullable=True
    )
    drone_id: Mapped[str] = mapped_column(
        ForeignKey("drones.id", ondelete="CASCADE"), nullable=False
    )
    type: Mapped[IncidentType] = mapped_column(_enum(IncidentType, "incident_type"), nullable=False)
    severity: Mapped[IncidentSeverity] = mapped_column(
        _enum(IncidentSeverity, "incident_severity"), nullable=False
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[IncidentStatus] = mapped_column(
        _enum(IncidentStatus, "incident_status"), nullable=False
    )
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    evidence: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    image_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    detected_at: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())
    resolved_at: Mapped[datetime | None] = mapped_column(TS, nullable=True)

    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
        # Both indexes serve real queries, not hypothetical ones:
        #   (type, detected_at)  -> Phase 9 memory: "seen this before?"
        #   (drone_id, detected_at) -> Phase 11 maintenance: "what keeps
        #                              happening to this airframe?"
        Index("ix_incidents_type_detected", "type", "detected_at"),
        Index("ix_incidents_drone_detected", "drone_id", "detected_at"),
        Index("ix_incidents_status", "status"),
    )


class DecisionRow(Base):
    """What the system decided to do about an incident, and why.

    Written by Phase 5 onwards. The table exists now because Phase 2 owns the
    schema, and because the recovery flow already has something to record.
    """

    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(
        ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    arguments: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    selected_drone: Mapped[str | None] = mapped_column(
        ForeignKey("drones.id", ondelete="SET NULL"), nullable=True
    )
    # Filled by the Phase 6 safety engine: APPROVED / REJECTED / HUMAN_REQUIRED
    # plus the individual checks behind the verdict.
    safety_verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)
    safety_checks: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    rag_sources: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default="{}"
    )
    langsmith_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())

    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
        Index("ix_decisions_incident", "incident_id"),
    )


class ActionRow(Base):
    """A tool execution. One decision may produce several."""

    __tablename__ = "actions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    decision_id: Mapped[int] = mapped_column(
        ForeignKey("decisions.id", ondelete="CASCADE"), nullable=False
    )
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    arguments: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    result: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())

    __table_args__ = (Index("ix_actions_decision", "decision_id"),)


class RecoveryHistoryRow(Base):
    """How a mission interruption ended.

    The row Phase 12 measures recovery success from, and Phase 11 reads as a
    reliability signal: a drone that repeatedly appears as ``failed_drone`` is
    a drone worth inspecting.
    """

    __tablename__ = "recovery_history"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    incident_id: Mapped[str | None] = mapped_column(
        ForeignKey("incidents.id", ondelete="SET NULL"), nullable=True
    )
    mission_id: Mapped[str | None] = mapped_column(
        ForeignKey("missions.id", ondelete="SET NULL"), nullable=True
    )
    failed_drone: Mapped[str | None] = mapped_column(
        ForeignKey("drones.id", ondelete="SET NULL"), nullable=True
    )
    replacement_drone: Mapped[str | None] = mapped_column(
        ForeignKey("drones.id", ondelete="SET NULL"), nullable=True
    )
    resume_point: Mapped[str | None] = mapped_column(String(64), nullable=True)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    recovery_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())

    __table_args__ = (
        Index("ix_recovery_mission_created", "mission_id", "created_at"),
        Index("ix_recovery_failed_drone", "failed_drone"),
    )


class IncidentMemoryRow(Base):
    """PHASE 9 — one row per concluded incident: what happened and how it ended.

    Deliberately a *summary*, not a fifth copy of the event log. ``incidents``,
    ``decisions``, ``actions`` and ``recovery_history`` remain the record of
    what occurred, each from its own layer's point of view; reconstructing "how
    did the last D1 link loss turn out?" from them means a four-way join on
    every retrieval, for a question asked on every incident.

    This table answers that question in one row. It holds only what is useful
    for reasoning about a *future* incident — no prompts, no transcripts, no
    credentials, and no live telemetry. Current battery, availability and
    mission status are never read from here.

    ``incident_id`` is unique, which is what makes the write idempotent: the
    same incident concluded twice updates its row rather than adding a second
    history for the same event.
    """

    __tablename__ = "incident_memory"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(
        ForeignKey("incidents.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    mission_id: Mapped[str | None] = mapped_column(
        ForeignKey("missions.id", ondelete="SET NULL"), nullable=True
    )
    drone_id: Mapped[str | None] = mapped_column(
        ForeignKey("drones.id", ondelete="SET NULL"), nullable=True
    )
    incident_type: Mapped[IncidentType] = mapped_column(
        _enum(IncidentType, "incident_type"), nullable=False
    )
    severity: Mapped[IncidentSeverity] = mapped_column(
        _enum(IncidentSeverity, "incident_severity"), nullable=False
    )
    incident_summary: Mapped[str] = mapped_column(Text, nullable=False, server_default="")

    # Three separate columns, because they are three separate facts. A
    # proposal that the safety engine rejected must never read as an action
    # that happened, and an action that ran must never read as a recovery that
    # succeeded.
    proposed_action: Mapped[str] = mapped_column(String(64), nullable=False)
    executed_action: Mapped[str | None] = mapped_column(String(64), nullable=True)
    decision_reason: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    decision_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    safety_verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # Whether a person authorised this, and who. Without it a run that only
    # happened because an operator said yes would be indistinguishable from an
    # autonomous one — which is exactly the claim not to make.
    human_approved: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    human_responder: Mapped[str | None] = mapped_column(String(64), nullable=True)

    recovery_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    replacement_drone: Mapped[str | None] = mapped_column(
        ForeignKey("drones.id", ondelete="SET NULL"), nullable=True
    )
    resume_point: Mapped[str | None] = mapped_column(String(64), nullable=True)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    outcome_summary: Mapped[str] = mapped_column(Text, nullable=False, server_default="")
    # Phase 10. A sentence about what a camera frame showed, when one was
    # analysed — never the frame itself. Images are large, they are not
    # searchable, and none of the questions memory answers need one. The
    # frame's path lives on the incident row if anyone wants to go and look.
    visual_summary: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(TS, nullable=True)

    __table_args__ = (
        CheckConstraint(
            "decision_confidence IS NULL OR (decision_confidence >= 0 AND "
            "decision_confidence <= 1)",
            name="memory_confidence_range",
        ),
        # The retrieval query: same drone and same type, most recent first.
        Index("ix_incident_memory_drone_type", "drone_id", "incident_type", "created_at"),
        # The fallback when that airframe has no history of its own.
        Index("ix_incident_memory_type_created", "incident_type", "created_at"),
        Index("ix_incident_memory_mission", "mission_id"),
    )


class MaintenanceEventRow(Base):
    """A maintenance recommendation.

    The table lands in Phase 2; the agent that writes to it is Phase 11.
    """

    __tablename__ = "maintenance_events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    drone_id: Mapped[str] = mapped_column(
        ForeignKey("drones.id", ondelete="CASCADE"), nullable=False
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    evidence: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    created_at: Mapped[datetime] = mapped_column(TS, nullable=False, server_default=func.now())
    resolved_at: Mapped[datetime | None] = mapped_column(TS, nullable=True)

    __table_args__ = (Index("ix_maintenance_drone_created", "drone_id", "created_at"),)


# Tables in dependency order. Used by the test fixture to truncate between
# cases and by scripts/dump_schema.py.
ALL_TABLES = [
    DroneRow.__table__,
    MissionRow.__table__,
    MissionCheckpointRow.__table__,
    IncidentRow.__table__,
    DecisionRow.__table__,
    ActionRow.__table__,
    RecoveryHistoryRow.__table__,
    IncidentMemoryRow.__table__,
    MaintenanceEventRow.__table__,
]
