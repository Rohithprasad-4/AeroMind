"""PHASE 9 — writing down how an incident ended.

The other half of :mod:`app.memory.recall`. One function builds a memory
record from a finished run's state, and one writes it.

The distinction the whole phase turns on is made here, in
:func:`summarise_outcome`: a **proposal** is not an **execution** and an
execution is not an **outcome**. A handover the safety engine rejected, a
handover a human declined, a handover that ran and then failed halfway, and a
handover that completed are four different histories. Storing them as one
would make memory worse than useless — it would make it confidently wrong, and
a future decision would cite it.

So the record carries all three separately, and ``outcome`` is derived from
what actually happened rather than from what was hoped for.

Nothing here decides anything. It reads a final state and returns a row.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.graph.state import (
    ActionType,
    AeroMindState,
    RecoveryStatus,
    SafetyVerdict,
)

logger = logging.getLogger(__name__)


class Outcome:
    """How a run ended, as one word. Stored, and filtered on later."""

    RECOVERED = "RECOVERED"
    EXECUTED = "EXECUTED"
    RECOVERY_FAILED = "RECOVERY_FAILED"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    REJECTED = "REJECTED"
    DECLINED = "DECLINED"
    ESCALATED = "ESCALATED"
    NO_ACTION = "NO_ACTION"
    PENDING = "PENDING"


# Runs that have not finished. Writing one of these down would record a
# question as though it were an answer.
UNCONCLUDED = {Outcome.PENDING}


class MemoryRecord(BaseModel):
    """What gets written for one concluded incident.

    A Pydantic model rather than a dict, so that the columns and the code
    agree, and so a test can assert on the record without a database.
    """

    incident_id: str
    incident_type: Any
    severity: Any
    mission_id: Optional[str] = None
    drone_id: Optional[str] = None
    incident_summary: str = ""
    proposed_action: str
    executed_action: Optional[str] = None
    decision_reason: str = ""
    decision_confidence: Optional[float] = None
    safety_verdict: Optional[str] = None
    human_approved: Optional[bool] = None
    human_responder: Optional[str] = None
    recovery_status: Optional[str] = None
    replacement_drone: Optional[str] = None
    resume_point: Optional[str] = None
    outcome: str
    outcome_summary: str = ""
    visual_summary: Optional[str] = None
    completed_at: Optional[Any] = None

    @property
    def is_conclusive(self) -> bool:
        return self.outcome not in UNCONCLUDED

    def as_kwargs(self) -> dict:
        return self.model_dump()


# ---------------------------------------------------------------------------
# Building the record
# ---------------------------------------------------------------------------


def summarise_outcome(state: AeroMindState, *, now=None) -> Optional[MemoryRecord]:
    """Turn a finished run into one memory record.

    Returns ``None`` when there is nothing worth remembering — no incident, or
    no decision was ever reached. An incident the system could not form a view
    on is not a precedent for anything.
    """
    incident = state.get("incident")
    decision = state.get("decision")
    if incident is None or decision is None:
        return None

    safety = state.get("safety_result")
    tool = state.get("tool_result")
    human = state.get("human_response")
    recovery = state.get("recovery_result")

    executed_action = _executed_action(decision, tool)
    outcome = _classify(decision, safety, tool, human, recovery)

    return MemoryRecord(
        incident_id=incident.id,
        incident_type=incident.type,
        severity=incident.severity,
        mission_id=incident.mission_id,
        drone_id=incident.drone_id,
        incident_summary=_incident_summary(state),
        proposed_action=decision.action.value,
        executed_action=executed_action,
        decision_reason=decision.reasoning,
        decision_confidence=decision.confidence,
        safety_verdict=safety.verdict.value if safety is not None else None,
        # None means no human was asked. False means one was asked and said no,
        # which is a different history entirely.
        human_approved=human.approved if human is not None else None,
        human_responder=human.responder if human is not None else None,
        recovery_status=recovery.status.value if recovery is not None else None,
        replacement_drone=recovery.replacement_drone if recovery is not None else None,
        resume_point=recovery.resume_point if recovery is not None else None,
        outcome=outcome,
        outcome_summary=_outcome_summary(outcome, safety, tool, human, recovery),
        # Phase 10: a sentence about what was seen, if anything was. Never the
        # frame — an image in a memory row is bulk nobody can query.
        visual_summary=_visual_summary(state),
        completed_at=now,
    )


def _executed_action(decision, tool) -> Optional[str]:
    """What a tool actually ran, or ``None`` if nothing did.

    A ``SKIPPED`` result means the action needed no tool — continuing a
    mission, escalating — which is still a real thing that happened. A
    ``BLOCKED``, ``REJECTED`` or ``FAILED`` result means nothing changed, and
    that must not be recorded as an executed action.
    """
    if tool is None:
        return None
    if tool.status in {"SUCCEEDED", "SKIPPED"}:
        return decision.action.value
    return None


def _classify(decision, safety, tool, human, recovery) -> str:
    """The one word that says how this ended.

    Ordered from the most specific ending to the least, because a run can
    satisfy several conditions at once: a recovery that completed also had an
    approved safety verdict and a successful tool call, and "RECOVERED" is the
    useful thing to remember about it.
    """
    if recovery is not None:
        if recovery.status is RecoveryStatus.COMPLETED:
            return Outcome.RECOVERED
        if recovery.status is RecoveryStatus.FAILED:
            return Outcome.RECOVERY_FAILED

    if human is not None and not human.approved:
        return Outcome.DECLINED

    if safety is not None and safety.verdict is SafetyVerdict.REJECTED:
        return Outcome.REJECTED

    if safety is not None and safety.verdict is SafetyVerdict.HUMAN_REQUIRED and human is None:
        # Asked a person and never heard back. The run is still open; nothing
        # about it is a precedent yet.
        return Outcome.PENDING

    if tool is not None:
        if tool.status == "SUCCEEDED":
            return Outcome.EXECUTED
        if tool.status == "SKIPPED":
            return Outcome.NO_ACTION
        return Outcome.EXECUTION_FAILED

    if decision.action is ActionType.ESCALATE_TO_HUMAN:
        return Outcome.ESCALATED
    if decision.action is ActionType.NO_ACTION:
        return Outcome.NO_ACTION

    # A decision was reached, the safety engine ruled on it, and no tool ran —
    # advisory mode, or a run that stopped before execution.
    return Outcome.PENDING


def _visual_summary(state: AeroMindState) -> Optional[str]:
    """One line about what a camera frame showed, or ``None``.

    Section 15: concise visual findings are worth keeping; raw images are not.
    An observation that came back unavailable is also worth keeping — "we
    could not see" is a fact about that incident, and a future reviewer should
    not have to wonder whether anyone looked.
    """
    observation = state.get("visual_observation")
    if observation is None:
        return None
    return observation.summarise()[:500]


def _incident_summary(state: AeroMindState) -> str:
    """One line about what happened, from perception where it exists.

    Perception's own reasoning, not a transcript and not a prompt. Section 15:
    store what is useful for reasoning later, and nothing else.
    """
    perception = state.get("perception")
    incident = state["incident"]
    if perception is not None and perception.reasoning:
        return perception.reasoning[:500]
    return f"{incident.type.value} on {incident.drone_id or 'unknown drone'}"


def _outcome_summary(outcome, safety, tool, human, recovery) -> str:
    """One line a person can read, assembled from what actually happened."""
    if recovery is not None and recovery.reason:
        return recovery.reason[:500]
    if outcome == Outcome.REJECTED and safety is not None:
        return safety.reason[:500]
    if outcome == Outcome.DECLINED and human is not None:
        note = f": {human.note}" if human.note else ""
        return f"{human.responder} declined the proposed action{note}"[:500]
    if tool is not None:
        if tool.error:
            return f"{tool.tool_name}: {tool.error}"[:500]
        message = tool.result.get("message", "")
        if message:
            return str(message)[:500]
    return ""


# ---------------------------------------------------------------------------
# Writing it
# ---------------------------------------------------------------------------


def remember_outcome(ctx, state: AeroMindState) -> Optional[int]:
    """Store how this run ended, if it ended.

    Best-effort, like every other write from the graph: a database problem
    must not turn a successful recovery into a failed run. Returns the memory
    row's id, or ``None`` when nothing was written.

    Idempotent by construction — the repository upserts on ``incident_id`` —
    so replaying a run, retrying a write, or resuming a suspended
    human-approval thread all leave exactly one memory behind.
    """
    persister = getattr(ctx, "persister", None)
    if persister is None or not getattr(ctx.settings, "memory_enabled", True):
        return None

    record = summarise_outcome(state, now=ctx.sim.now)
    if record is None:
        return None
    if not record.is_conclusive:
        logger.info(
            "memory: %s is still open (%s); nothing stored yet",
            record.incident_id,
            record.outcome,
        )
        return None

    try:
        memory_id = persister.record_memory(created_at=ctx.sim.now, **record.as_kwargs())
    except Exception:  # noqa: BLE001 - persistence must not break a recovery
        logger.exception("could not store the incident memory")
        return None

    logger.info(
        "memory: %s stored as %s (proposed=%s executed=%s)",
        record.incident_id,
        record.outcome,
        record.proposed_action,
        record.executed_action or "nothing",
    )
    return memory_id
