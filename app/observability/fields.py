"""PHASE 13 — what each node contributes to its log event.

Sections 10 through 18 ask for observability of RAG, memory, the VLM, the
decision, safety, tools, recovery and HITL. The obvious implementation is a
log line inside each of those subsystems — and it is the wrong one, because
Phase 13 is forbidden from changing the safety engine, the tool layer, RAG,
memory, the VLM and maintenance, and because eight edits in eight modules is
eight chances to change behaviour by accident.

There is a better seam. Every node in the graph is wrapped by
``app.graph.nodes.traced``, and that wrapper already sees both the state going
in and the update coming out. Those updates are exactly the objects the brief
wants described: ``rag_context``, ``memory_context``, ``visual_observation``,
``decision``, ``safety_result``, ``tool_result``, ``recovery_result``,
``human_response``. So the whole of sections 10-18 is one function, called
from one place, and the subsystems themselves are untouched.

Two rules hold throughout:

**Identifiers and counts, never content.** A document's id and source, not its
text. The number of precedents, not the precedents. An observation's
confidence, not the frame. Sections 10, 12 and 13 each say a version of this,
and it is also what keeps the overhead in section 22 near zero.

**Nothing here can fail a run.** :func:`node_fields` is called while a node is
returning. It catches everything and returns what it has, because a log line
is never worth an incident.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from app.observability.redaction import sanitise_arguments

# How many identifiers to list before summarising. Enough to see the shape of
# a retrieval, short of pasting the corpus into a log line.
MAX_IDS = 8


def _ids(values: list[str]) -> list[str]:
    return values[:MAX_IDS] if len(values) <= MAX_IDS else [*values[:MAX_IDS], "..."]


def node_fields(name: str, state: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Structured fields describing what one node did.

    Dispatched by node name rather than by which keys happen to be in the
    update, and that distinction is load-bearing. The safety node legitimately
    returns ``{"safety_result": ..., "decision": ...}`` — it resolves the
    action's arguments on the way past — so a key-driven extractor would
    describe the decision a second time on the safety node's event. Section 22
    calls that out by name: duplicate logs from every layer.

    A node this map has not heard of falls back to running every extractor,
    which is the right behaviour for a node added in a later phase that nobody
    remembered to come back and register here.
    """
    try:
        extractors = _BY_NODE.get(name, _ALL)
        fields: dict[str, Any] = {}
        for extract in extractors:
            fields.update(extract(name, state, update))
        return fields
    except Exception:  # noqa: BLE001 - observability never fails a run
        return {"fields_error": "could not summarise this node"}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _perception_fields(name, state, update) -> dict[str, Any]:
    perception = update.get("perception")
    if perception is None:
        return {}
    return {
        "perceived_type": perception.incident_type.value,
        "perceived_severity": perception.severity.value,
        "severity_changed": perception.severity_changed,
        "confidence": round(perception.confidence, 3),
        "produced_by": perception.produced_by,
        "evidence_count": len(perception.evidence),
    }


def _vision_fields(name, state, update) -> dict[str, Any]:
    """Section 12. A frame's identity and the call's outcome — never pixels."""
    observation = update.get("visual_observation")
    if observation is None:
        return {}

    frame = observation.frame_path
    fields: dict[str, Any] = {
        "vlm_called": True,
        "frame_id": frame.rsplit("/", 1)[-1] if frame else None,
        "vlm_provider": observation.produced_by,
        "vlm_status": "ok" if observation.available else "failed",
    }
    if observation.available:
        fields["vlm_confidence"] = round(observation.confidence, 3)
        fields["vlm_objects"] = len(observation.observed_objects)
        fields["vlm_uncertain"] = bool(observation.uncertainty)
    else:
        # The reason, so a failed call is diagnosable, and the fallback is
        # visible as what it is rather than as an empty observation.
        fields["vlm_error"] = observation.error or "unknown"
        fields["fallback"] = "telemetry_only"
    return fields


def _mission_fields(name, state, update) -> dict[str, Any]:
    analysis = update.get("mission_analysis")
    if analysis is None:
        return {}
    return {
        "outlook": analysis.outlook.value,
        "progress": round(analysis.progress, 1),
        "remaining_work": round(analysis.remaining_work, 1),
        "checkpoint": analysis.resume_checkpoint,
        "checkpoint_needed": analysis.checkpoint_needed,
        "deadline_at_risk": analysis.deadline_at_risk,
        "confidence": round(analysis.confidence, 3),
    }


def _resource_fields(name, state, update) -> dict[str, Any]:
    """Section 13's "resource candidates", as counts and reasons."""
    analysis = update.get("resource_analysis")
    if analysis is None:
        return {}
    viable = [c.drone_id for c in analysis.candidates if c.is_viable]
    return {
        "candidates_considered": analysis.considered_count,
        "candidates_viable": analysis.viable_count,
        "viable_drones": _ids(viable),
        "recommended_drone": analysis.recommended_drone,
        "disqualified": {
            c.drone_id: c.disqualified_because
            for c in analysis.candidates
            if c.disqualified_because
        },
    }


# ---------------------------------------------------------------------------
# Context sources
# ---------------------------------------------------------------------------


def _knowledge_fields(name, state, update) -> dict[str, Any]:
    """Section 10. Ids, sources and scores — never the passages themselves."""
    if "rag_context" not in update:
        return {}
    documents = update.get("rag_context") or []
    incident = state.get("incident")

    fields: dict[str, Any] = {
        "rag_results": len(documents),
        "rag_query_type": getattr(getattr(incident, "type", None), "value", None),
        "rag_found": bool(documents),
    }
    if documents:
        fields["rag_doc_ids"] = _ids([d.doc_id for d in documents])
        fields["rag_sources"] = _ids(sorted({d.source for d in documents if d.source}))
        scores = [d.score for d in documents if d.score]
        if scores:
            fields["rag_top_score"] = round(max(scores), 4)
            fields["rag_min_score"] = round(min(scores), 4)
    else:
        fields["fallback"] = "no_procedure_retrieved"
    return fields


def _memory_fields(name, state, update) -> dict[str, Any]:
    """Section 11. Match counts and ids, not the historical records."""
    if "memory_context" not in update and "memory_recurrence" not in update:
        return {}

    precedents = update.get("memory_context") or []
    recurrence = update.get("memory_recurrence")
    incident = state.get("incident")

    fields: dict[str, Any] = {
        "memory_matches": len(precedents),
        "memory_found": bool(precedents),
        "memory_query_type": getattr(getattr(incident, "type", None), "value", None),
        "memory_scope_drone": getattr(incident, "drone_id", None),
    }
    if precedents:
        fields["memory_ids"] = _ids([p.incident_id for p in precedents])
    if recurrence is not None:
        fields["recurring"] = recurrence.is_recurring
        fields["recurrence_count"] = getattr(recurrence, "occurrences", None)
    return fields


# ---------------------------------------------------------------------------
# Decision, safety, execution
# ---------------------------------------------------------------------------


def _decision_fields(name, state, update) -> dict[str, Any]:
    """Section 13. The proposal and what informed it, as references."""
    decision = update.get("decision")
    if decision is None:
        return {}

    fields: dict[str, Any] = {
        "action": decision.action.value,
        "target_drone": decision.drone_id,
        "target_mission": decision.mission_id,
        "location": decision.location_id,
        "resume_point": decision.resume_point,
        "confidence": round(decision.confidence, 3),
        "requires_human": decision.requires_human,
        "produced_by": decision.produced_by,
        "alternatives": len(decision.alternatives_considered),
    }
    # What was available to the decision, by reference rather than by value —
    # the passages and precedents are already logged where they were fetched.
    fields["rag_available"] = len(state.get("rag_context") or [])
    fields["memory_available"] = len(state.get("memory_context") or [])
    if state.get("visual_observation") is not None:
        fields["visual_available"] = state["visual_observation"].available

    replacement = decision.extra_arguments.get("proposed_replacement")
    if replacement:
        fields["proposed_replacement"] = replacement
    return fields


def _safety_fields(name, state, update) -> dict[str, Any]:
    """Section 14. Every check that ran, and why a refusal was a refusal."""
    result = update.get("safety_result")
    if result is None:
        return {}

    decision = state.get("decision")
    fields: dict[str, Any] = {
        "verdict": result.verdict.value,
        "checks_run": len(result.checks),
        "checks_failed": len(result.failed_checks),
        "status": result.verdict.value.lower(),
    }
    if decision is not None:
        fields["action"] = decision.action.value
        fields["target_drone"] = decision.drone_id
        fields["target_mission"] = decision.mission_id
    if result.failed_checks:
        fields["failed_checks"] = _ids(list(result.failed_checks))
        fields["reason"] = result.reason or result.failure_details[0]
    if result.warnings:
        fields["warnings"] = len(result.warnings)
    return fields


def _human_fields(name, state, update) -> dict[str, Any]:
    """Section 17. Who answered and what they said — never why they are them."""
    response = update.get("human_response")
    if response is None:
        return {}
    return {
        "human_approved": response.approved,
        "responder": response.responder,
        "status": "approved" if response.approved else "declined",
        "has_note": bool(getattr(response, "note", "")),
    }


def _tool_fields(name, state, update) -> dict[str, Any]:
    """Section 15. Sanitised arguments, and what the call actually did."""
    result = update.get("tool_result")
    if result is None:
        return {}

    fields: dict[str, Any] = {
        "tool": result.tool_name,
        "status": result.status,
        "arguments": sanitise_arguments(result.arguments),
        "tool_ok": result.error is None and result.status not in ("REJECTED", "FAILED"),
    }
    if result.error:
        fields["error"] = result.error
    safety = state.get("safety_result")
    if safety is not None:
        # The authorisation this execution ran under, on the same line as the
        # execution. Section 15's "tracing must not bypass the Safety Engine"
        # is a property of the graph; this is what makes it auditable.
        fields["authorised_by"] = safety.verdict.value
    return fields


def _recovery_fields(name, state, update) -> dict[str, Any]:
    """Section 16. The handover timeline, in the fields a reviewer asks for."""
    fields: dict[str, Any] = {}

    plan = update.get("recovery_plan")
    if plan is not None:
        fields.update(
            {
                "recovery_mission": plan.mission_id,
                "failed_drone": plan.failed_drone,
                "replacement_drone": plan.replacement_drone,
                "checkpoint": plan.checkpoint_label,
                "recovery_steps": len(plan.steps),
                "recovery_attempt": plan.attempt,
            }
        )
        if plan.stranded_reason:
            fields["stranded_reason"] = plan.stranded_reason

    result = update.get("recovery_result")
    if result is not None:
        fields.update(
            {
                "recovery_status": result.status.value,
                "recovery_outcome": result.outcome,
                "failed_drone": result.failed_drone,
                "replacement_drone": result.replacement_drone,
                "checkpoint": result.checkpoint_label,
                "resume_point": result.resume_point,
                "progress_before": round(result.progress_before, 1),
                "progress_after": round(result.progress_after, 1),
                "resumed_from_checkpoint": result.resumed_from_checkpoint,
                "recovery_attempts": result.attempts,
                "status": result.status.value.lower(),
            }
        )
        if result.reason:
            fields["reason"] = result.reason
    return fields


# ---------------------------------------------------------------------------
# Which extractors belong to which node
# ---------------------------------------------------------------------------

_ALL = (
    _perception_fields,
    _vision_fields,
    _mission_fields,
    _resource_fields,
    _knowledge_fields,
    _memory_fields,
    _decision_fields,
    _safety_fields,
    _human_fields,
    _tool_fields,
    _recovery_fields,
)

# Node name -> the extractors that describe it. The names are the ones the
# graph and ``NodeTrace`` already use, so there is one vocabulary rather than
# an observability-only set of aliases.
_BY_NODE = {
    "perception_agent": (_perception_fields, _vision_fields),
    "mission_agent": (_mission_fields,),
    "resource_agent": (_resource_fields,),
    "knowledge_base": (_knowledge_fields,),
    "memory_recall": (_memory_fields,),
    "decision_agent": (_decision_fields,),
    "safety_engine": (_safety_fields,),
    "human_approval": (_human_fields,),
    "tool_executor": (_tool_fields,),
    "recovery_planner": (_recovery_fields,),
    "recovery": (_recovery_fields,),
}


# ---------------------------------------------------------------------------
# Level
# ---------------------------------------------------------------------------


def level_for(name: str, update: Mapping[str, Any], *, ok: bool) -> int:
    """What level this node's completion should be logged at.

    Section 3: not everything is an ERROR, and not everything is INFO. A node
    that failed is an ERROR; a refusal, an escalation or a degraded capability
    is a WARNING, because those are the lines somebody scanning a busy log is
    looking for; everything else is the INFO lifecycle event.
    """
    import logging

    if not ok:
        return logging.ERROR

    safety = update.get("safety_result")
    if safety is not None and safety.verdict.value in ("REJECTED", "HUMAN_REQUIRED"):
        return logging.WARNING

    tool = update.get("tool_result")
    if tool is not None and (tool.error or tool.status in ("REJECTED", "FAILED")):
        return logging.WARNING

    observation = update.get("visual_observation")
    if observation is not None and not observation.available:
        return logging.WARNING

    recovery = update.get("recovery_result")
    if recovery is not None and recovery.status.value == "FAILED":
        return logging.WARNING

    return logging.INFO
