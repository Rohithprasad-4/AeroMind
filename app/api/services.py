"""PHASE 14 — the thin layer between a route and the system.

Section 27 asks for routes that read ``return service.do(...)``, and this is
the ``service``. What it does is narrow on purpose:

    resolve an id -> call something that already exists -> project the result

There is no policy here. No battery arithmetic, no candidate ranking, no
verdict, no decision about what to execute. Every one of those already has an
owner, and the value of an interface layer comes from *not* being a second
place where they might be decided differently.

**The safety boundary is structural, not enforced.** ``submit_incident`` and
``recover_mission`` both do the same thing: inject an incident and call
``run_incident``. That function runs the graph, and the graph has no edge from
the decision node to a tool — everything passes through the safety engine
first. So an API client cannot reach a tool without a verdict, not because
this module checks, but because there is no route through the code that
would let it. ``tests/test_api.py`` proves it against a genuinely refused
action rather than a mocked one.

**Recovery is an incident, not a command.** ``POST /missions/{id}/recover``
takes no replacement drone, and that absence carries the argument: naming one
would move resource selection into the client and around the Phase 7 planner.
The request states what has gone wrong with the assigned drone; the existing
workflow decides what follows. It is the same call ``POST /incidents`` makes,
with the drone resolved from the mission.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from app.api.errors import ApiError
from app.api.runtime import AeroMindRuntime
from app.api.schemas import (
    EvaluationRequest,
    EvaluationResponse,
    IncidentRecordResponse,
    IncidentRequest,
    IncidentRunResponse,
    MissionTimelineResponse,
    RecoveryRequest,
    ScenarioResultResponse,
    TimelineEvent,
    summarise_run,
)
from app.graph import awaiting_human, run_incident
from app.observability import correlate, event
from app.simulator.events import inject_incident
from app.simulator.models import IncidentSeverity, IncidentType
from app.simulator.simulator import SimulationError, UnknownEntityError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def get_drone(runtime: AeroMindRuntime, drone_id: str):
    try:
        return runtime.sim.get_drone(drone_id)
    except UnknownEntityError as exc:
        raise ApiError(404, "drone_not_found", str(exc)) from exc


def get_mission(runtime: AeroMindRuntime, mission_id: str):
    try:
        return runtime.sim.get_mission(mission_id)
    except UnknownEntityError as exc:
        raise ApiError(404, "mission_not_found", str(exc)) from exc


def get_incident(runtime: AeroMindRuntime, incident_id: str):
    try:
        return runtime.sim.get_incident(incident_id)
    except UnknownEntityError as exc:
        raise ApiError(404, "incident_not_found", str(exc)) from exc


def maintenance_reason(runtime: AeroMindRuntime, drone_id: str) -> Optional[str]:
    """Why an open recommendation holds this drone back, if one does.

    Read through the Phase 11 constraint rather than by querying the table, so
    the API's answer and the resource layer's answer are the same answer.
    """
    constraint = getattr(runtime.ctx, "maintenance", None)
    if constraint is None:
        return None
    try:
        return constraint.grounded_reason(drone_id)
    except Exception:  # noqa: BLE001 - a view must not fail over a lookup
        logger.debug("could not read the maintenance constraint", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Running an incident
# ---------------------------------------------------------------------------


def _parse_enum(value: str, enum, code: str, label: str):
    try:
        return enum(value.strip().upper())
    except (ValueError, AttributeError) as exc:
        allowed = ", ".join(member.value for member in enum)
        raise ApiError(
            400, code, f"{value!r} is not a valid {label}. Expected one of: {allowed}."
        ) from exc


# The simulator's own constructor for each kind of incident, and which of its
# keyword arguments a client may set through ``details``.
#
# Dispatching to these rather than calling the generic ``inject_incident``
# matters more than it looks. Each one sets the *supporting telemetry* as well
# as the severity: ``gps_degraded`` writes the fix quality onto the drone's
# health, ``communication_lost`` records how long the link has been silent.
# The generic injector sets neither, so an incident raised through it describes
# a problem the world does not actually have — and the perception agent, doing
# its job, looks at the telemetry, sees nothing wrong, and downgrades it. A
# caller posting COMMUNICATION_LOST at CRITICAL would get CONTINUE_MISSION
# back, which is correct behaviour on an incorrect premise.
#
# Translation, not policy: the severity rules stay where they were written.
_INJECTORS: dict[IncidentType, tuple[str, tuple[str, ...]]] = {
    IncidentType.GPS_DEGRADED: ("gps_degraded", ("fix_quality",)),
    IncidentType.COMMUNICATION_LOST: ("communication_lost", ("silent_seconds",)),
    IncidentType.OBSTACLE_DETECTED: ("obstacle_detected", ("distance_m",)),
    IncidentType.DRONE_FAILURE: ("drone_failure", ("subsystem",)),
    IncidentType.EQUIPMENT_DAMAGE: ("equipment_damage", ("component",)),
    IncidentType.UNUSUAL_ACTIVITY: ("unusual_activity", ("image_path", "note")),
}


def _raise_incident(
    runtime: AeroMindRuntime,
    *,
    incident_type: IncidentType,
    drone_id: str,
    severity: Optional[IncidentSeverity],
    details: dict[str, Any],
):
    """Create the incident, preferring the simulator's typed constructor.

    An explicit ``severity`` from the caller overrides the constructor's own
    thresholds, and takes the generic path — saying "this is CRITICAL" is a
    statement about the incident, and honouring it is the point of the field.
    """
    from app.simulator import events

    entry = _INJECTORS.get(incident_type)
    if entry is not None and severity is None:
        name, allowed = entry
        kwargs = {k: v for k, v in details.items() if k in allowed}
        extra = {k: v for k, v in details.items() if k not in allowed}
        try:
            incident = getattr(events, name)(runtime.sim, drone_id, **kwargs)
        except TypeError as exc:
            # A required argument the caller did not supply — UNUSUAL_ACTIVITY
            # needs a frame, because a visual cue without a picture is not that
            # incident. Say which, rather than failing opaquely.
            raise ApiError(
                400,
                "incomplete_incident",
                f"{incident_type.value} needs more detail: {exc}",
            ) from exc
        if extra:
            incident.evidence.update(extra)
        return incident

    return inject_incident(
        runtime.sim,
        incident_type=incident_type,
        drone_id=drone_id,
        severity=severity if severity is not None else IncidentSeverity.WARNING,
        evidence=dict(details),
    )


def submit_incident(
    runtime: AeroMindRuntime,
    request: IncidentRequest,
    *,
    request_id: Optional[str] = None,
) -> IncidentRunResponse:
    """Inject an incident and run it through the existing workflow.

    The entire body is: validate the two enums, create the incident with the
    simulator's own constructor, and call ``run_incident``. Everything that
    happens after that belongs to Phases 3-11 and is not repeated here.
    """
    incident_type = _parse_enum(
        request.incident_type, IncidentType, "invalid_incident_type", "incident type"
    )
    severity = (
        _parse_enum(request.severity, IncidentSeverity, "invalid_severity", "severity")
        if request.severity
        else None
    )
    drone = get_drone(runtime, request.drone_id)

    # One world, one workflow at a time. FastAPI runs sync endpoints in a
    # thread pool, so two concurrent incidents would otherwise interleave
    # writes to the same simulator.
    with runtime.lock:
        try:
            incident = _raise_incident(
                runtime,
                incident_type=incident_type,
                drone_id=drone.id,
                severity=severity,
                details=dict(request.details),
            )
        except SimulationError as exc:
            raise ApiError(409, "incident_rejected", str(exc)) from exc

        return _run(runtime, incident, request_id=request_id, execute=request.execute_actions)


def recover_mission(
    runtime: AeroMindRuntime,
    mission_id: str,
    request: RecoveryRequest,
    *,
    request_id: Optional[str] = None,
) -> IncidentRunResponse:
    """Hand a mission's trouble to the workflow that knows how to handle it.

    Resolves the mission to its assigned drone and submits an incident. That
    is the whole endpoint: the resource suitability, the safety validation,
    the tool execution and the state update are Phase 3-7's, reached the only
    way anything reaches them.

    A mission with nobody flying it is a 409 rather than a 404 — the mission
    exists, the request just cannot be carried out in its current state.
    """
    mission = get_mission(runtime, mission_id)
    if not mission.assigned_drone:
        raise ApiError(
            409,
            "mission_not_assigned",
            f"{mission_id} has no assigned drone, so there is nothing to recover from.",
        )

    return submit_incident(
        runtime,
        IncidentRequest(
            incident_type=request.incident_type,
            drone_id=mission.assigned_drone,
            severity=request.severity,
            details=dict(request.details),
            execute_actions=request.execute_actions,
        ),
        request_id=request_id,
    )


def _run(
    runtime: AeroMindRuntime,
    incident,
    *,
    request_id: Optional[str],
    execute: bool,
) -> IncidentRunResponse:
    """Call the workflow under the request's correlation context.

    ``correlate(run_id=request_id)`` is what joins an HTTP request to
    everything underneath it (section 17). ``run_incident`` opens its own
    nested context with the incident's identifiers and *inherits* this
    run_id rather than minting a second one, so the chain the brief draws —
    HTTP request -> run_id -> graph -> agents -> safety -> tools -> recovery —
    is one identifier end to end.

    Advisory mode swaps the context for one that cannot execute. It is built
    from the same graph rather than by skipping a step, so the analysis, the
    decision and the safety ruling are identical; only the tool is withheld.
    """
    ctx = runtime.ctx
    graph = runtime.graph
    if not execute:
        from app.graph import build_workflow

        ctx, graph = build_workflow(
            runtime.sim,
            persister=ctx.persister,
            knowledge=ctx.knowledge,
            memory=ctx.memory,
            vision=ctx.vision,
            maintenance=ctx.maintenance,
            execute_actions=False,
        )

    with correlate(run_id=request_id) as context:
        event(
            logger,
            "api.incident.submitted",
            incident_id=incident.id,
            incident_type=incident.type.value,
            severity=incident.severity.value,
            drone_id=incident.drone_id,
            execute_actions=execute,
        )
        try:
            final = run_incident(ctx, incident, graph=graph)
        except SimulationError as exc:
            raise ApiError(409, "workflow_conflict", str(exc)) from exc

        suspended = awaiting_human(graph, incident.id)
        return summarise_run(
            final, incident=incident, run_id=context.run_id, awaiting_human=suspended
        )


# ---------------------------------------------------------------------------
# Incident lookup
# ---------------------------------------------------------------------------


def incident_record(runtime: AeroMindRuntime, incident_id: str) -> IncidentRecordResponse:
    """The incident as it currently stands, plus its outcome if one is stored.

    Live simulator state is always available. The remembered outcome needs
    PostgreSQL and needs the run to have concluded, so those fields stay
    absent rather than being filled with plausible values (section 8).
    """
    incident = get_incident(runtime, incident_id)

    response = IncidentRecordResponse(
        incident_id=incident.id,
        incident_type=incident.type.value,
        severity=incident.severity.value,
        status=incident.status.value,
        drone_id=incident.drone_id,
        mission_id=incident.mission_id,
        detected_at=incident.detected_at,
        resolved_at=incident.resolved_at,
        evidence=dict(incident.evidence),
        has_image=incident.image_path is not None,
    )

    if runtime.factory is None:
        return response

    try:
        from app.memory.session import UnitOfWork

        with UnitOfWork(runtime.factory) as uow:
            remembered = uow.memory.get(incident_id)
    except Exception:  # noqa: BLE001 - the live record still stands
        logger.debug("could not read incident memory for %s", incident_id, exc_info=True)
        return response

    if remembered is None:
        return response

    response.remembered = True
    response.proposed_action = remembered.proposed_action
    response.executed_action = remembered.executed_action
    response.outcome = remembered.outcome
    response.outcome_summary = remembered.outcome_summary or None
    response.safety_verdict = remembered.safety_verdict
    response.human_approved = remembered.human_approved
    return response


# ---------------------------------------------------------------------------
# Mission timeline
# ---------------------------------------------------------------------------


def _at(value: Any) -> Optional[datetime]:
    """A comparable timestamp, or None. Naive datetimes are read as UTC."""
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def mission_timeline(runtime: AeroMindRuntime, mission_id: str) -> MissionTimelineResponse:
    """What actually happened to this mission, in order.

    Assembled only from records that exist: the simulator's mission fields and
    checkpoints, the incidents it raised, and — when PostgreSQL is reachable —
    the recovery history and remembered outcomes. Nothing is interpolated.
    Section 10's "do not create fake timeline events" is why every event names
    its ``source``, and why the response says which sources contributed.
    """
    mission = get_mission(runtime, mission_id)
    events: list[TimelineEvent] = []
    sources = {"simulator"}

    if mission.created_at:
        events.append(
            TimelineEvent(
                at=_at(mission.created_at),
                kind="mission_created",
                summary=f"{mission.id} created at {mission.priority.value} priority",
                source="simulator",
                detail={"priority": mission.priority.value, "name": mission.name},
            )
        )

    # The simulator records which drones a mission has been handed away from,
    # but not when. The event is real; the timestamp is genuinely unknown, so
    # it is None rather than guessed.
    for previous in mission.previous_drones:
        events.append(
            TimelineEvent(
                at=None,
                kind="handover",
                summary=f"{mission.id} was handed away from {previous}",
                source="simulator",
                detail={"from_drone": previous},
            )
        )

    if mission.assigned_drone:
        events.append(
            TimelineEvent(
                at=None,
                kind="drone_assigned",
                summary=f"{mission.assigned_drone} is assigned to {mission.id}",
                source="simulator",
                detail={"drone_id": mission.assigned_drone, "status": mission.status.value},
            )
        )

    for checkpoint in mission.checkpoints:
        events.append(
            TimelineEvent(
                at=_at(checkpoint.created_at),
                kind="checkpoint",
                summary=f"checkpoint {checkpoint.label} saved at {checkpoint.progress:.0f}%",
                source="simulator",
                detail={
                    "label": checkpoint.label,
                    "progress": round(checkpoint.progress, 2),
                    "note": checkpoint.note or "",
                },
            )
        )

    for incident in runtime.sim.incidents.values():
        if incident.mission_id != mission.id:
            continue
        events.append(
            TimelineEvent(
                at=_at(incident.detected_at),
                kind="incident",
                summary=f"{incident.type.value} on {incident.drone_id} ({incident.severity.value})",
                source="simulator",
                detail={
                    "incident_id": incident.id,
                    "drone_id": incident.drone_id,
                    "status": incident.status.value,
                },
            )
        )

    if mission.completed_at:
        events.append(
            TimelineEvent(
                at=_at(mission.completed_at),
                kind="mission_completed",
                summary=f"{mission.id} completed",
                source="simulator",
                detail={},
            )
        )

    if runtime.factory is not None:
        events.extend(_persisted_timeline(runtime, mission.id, sources))

    # Events with no timestamp are real but unplaceable; they sort last rather
    # than being dropped or given a made-up time.
    events.sort(key=lambda e: (e.at is None, e.at or datetime.max.replace(tzinfo=timezone.utc)))

    return MissionTimelineResponse(
        mission_id=mission.id,
        count=len(events),
        events=events,
        sources=sorted(sources),
    )


def _persisted_timeline(
    runtime: AeroMindRuntime, mission_id: str, sources: set[str]
) -> list[TimelineEvent]:
    """Recovery history and remembered outcomes, when the database is there."""
    events: list[TimelineEvent] = []
    try:
        from app.memory.session import UnitOfWork

        with UnitOfWork(runtime.factory) as uow:
            for row in uow.recovery.for_mission(mission_id):
                sources.add("recovery_history")
                replacement = f" to {row.replacement_drone}" if row.replacement_drone else ""
                events.append(
                    TimelineEvent(
                        at=_at(row.created_at),
                        kind="recovery",
                        summary=f"recovery {row.outcome}{replacement}",
                        source="recovery_history",
                        detail={
                            "outcome": row.outcome,
                            "failed_drone": row.failed_drone,
                            "replacement_drone": row.replacement_drone,
                            "resume_point": row.resume_point,
                        },
                    )
                )

            for row in uow.memory.recent(mission_id=mission_id, limit=50):
                sources.add("incident_memory")
                events.append(
                    TimelineEvent(
                        at=_at(row.completed_at or row.created_at),
                        kind="incident_outcome",
                        summary=(
                            f"{row.incident_type} on {row.drone_id} ended {row.outcome}"
                        ),
                        source="incident_memory",
                        detail={
                            "incident_id": row.incident_id,
                            "proposed_action": row.proposed_action,
                            "executed_action": row.executed_action,
                            "safety_verdict": row.safety_verdict,
                        },
                    )
                )
    except Exception:  # noqa: BLE001 - the simulator half of the timeline stands
        logger.debug("could not read the persisted timeline for %s", mission_id, exc_info=True)
    return events


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def run_evaluation(
    runtime: AeroMindRuntime, request: EvaluationRequest
) -> EvaluationResponse:
    """Run the Phase 12 suite and keep the result for ``GET /evaluation/results``.

    Deterministic and offline: no LangSmith, no model, no credentials. The
    suite builds its own worlds, so it does not touch the API's simulator.

    It does, however, touch a *database*. Scenarios marked ``needs_database``
    call ``clear_all`` and then write their own world through a persister —
    correct for the harness run against a throwaway database, and destructive
    against the one holding the live fleet. Run from here on the operational
    database it truncates the fleet's persisted state, which the API does not
    notice (its simulator is in memory) until the next restart loads the
    scenario's world as though it were operational.

    So the harness is handed its own database. See ``_evaluation_capabilities``.
    """
    from app.evaluation import build_catalogue, run_evaluation_suite

    catalogue = build_catalogue()
    known = {s.scenario_id for s in catalogue}

    if request.scenario_ids:
        unknown = [s for s in request.scenario_ids if s not in known]
        if unknown:
            raise ApiError(
                400,
                "unknown_scenario",
                f"No such scenario: {', '.join(sorted(unknown))}. "
                f"GET /evaluation/scenarios lists the {len(known)} that exist.",
            )
        wanted = set(request.scenario_ids)
        catalogue = [s for s in catalogue if s.scenario_id in wanted]

    if request.categories:
        from app.evaluation.scenarios import CATEGORIES

        unknown = [c for c in request.categories if c not in CATEGORIES]
        if unknown:
            raise ApiError(
                400,
                "unknown_category",
                f"No such category: {', '.join(sorted(unknown))}. "
                f"Valid categories: {', '.join(CATEGORIES)}.",
            )
        wanted = set(request.categories)
        catalogue = [s for s in catalogue if s.category in wanted]

    if not catalogue:
        raise ApiError(
            400, "no_scenarios_selected", "That filter matches no scenarios."
        )

    summary, results = run_evaluation_suite(
        catalogue, capabilities=_evaluation_capabilities(runtime)
    )
    runtime.last_evaluation = (summary, results)
    return _evaluation_response(summary, results)


def _evaluation_capabilities(runtime: AeroMindRuntime):
    """Capabilities for an API-triggered run, pointed away from the live fleet.

    ``build_capabilities`` would reach for ``get_session_factory``, which
    caches one factory per process — so it would hand the harness the very
    session the operational fleet is persisted through, and the harness
    truncates what it is given. Settings alone cannot redirect it past that
    cache, so the engine is built here and attached directly.

    The target is ``AEROMIND_TEST_DATABASE_URL``, which is already documented
    as a throwaway that integration tests truncate between cases — the exact
    contract the harness needs. If it is absent, unmigrated, or the same URL as
    the operational database, no factory is attached: the scenarios that need
    one are then skipped *with a reason* in the report, which is the harness's
    own honest-degradation path. A visible skip is the right outcome; a silent
    truncation of the fleet is not.

    Nothing about what the evaluation measures changes. It already assumed an
    empty database — it calls ``clear_all`` before every such scenario.
    """
    from app.evaluation.runner import build_capabilities

    settings = runtime.settings
    capabilities = build_capabilities(settings=settings, with_database=False)

    url = (settings.test_database_url or "").strip()
    if not url or url == settings.database_url:
        logger.warning(
            "api: no separate evaluation database configured; scenarios that "
            "need one will be skipped rather than run against the live fleet"
        )
        return capabilities

    try:
        from sqlalchemy import create_engine, text
        from sqlalchemy.orm import sessionmaker

        engine = create_engine(url)
        factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        with factory() as session:
            session.execute(text("SELECT 1 FROM incident_memory LIMIT 1"))
            session.execute(text("SELECT 1 FROM maintenance_events LIMIT 1"))
        capabilities.factory = factory
    except Exception as exc:  # noqa: BLE001 - optional, and reported
        logger.warning(
            "api: the evaluation database is unusable (%s); scenarios that "
            "need one will be skipped", type(exc).__name__
        )

    return capabilities


def latest_evaluation(runtime: AeroMindRuntime) -> EvaluationResponse:
    if runtime.last_evaluation is None:
        raise ApiError(
            404,
            "no_evaluation_run",
            "No evaluation has been run in this process. POST /evaluation/run first.",
        )
    summary, results = runtime.last_evaluation
    return _evaluation_response(summary, results)


def _evaluation_response(summary: Any, results: list[Any]) -> EvaluationResponse:
    return EvaluationResponse(
        evaluation_run_id=summary.evaluation_run_id,
        mode=summary.mode,
        total_scenarios=summary.total_scenarios,
        evaluated=summary.evaluated,
        passed=summary.passed,
        failed=summary.failed,
        skipped=summary.skipped,
        safety_violations=summary.safety_violations,
        safety_violation_rate=summary.safety_violation_rate,
        accuracy=dict(summary.accuracy),
        counts={k: list(v) for k, v in summary.counts.items()},
        average_latency_ms=summary.average_latency_ms,
        average_recovery_time_ms=summary.average_recovery_time_ms,
        failed_scenarios=list(summary.failed_scenarios),
        skipped_scenarios=list(summary.skipped_scenarios),
        started_at=summary.started_at,
        finished_at=summary.finished_at,
        results=[
            ScenarioResultResponse(
                scenario_id=r.scenario_id,
                name=r.name,
                category=r.category,
                passed=r.passed,
                skipped=r.skipped,
                skip_reason=r.skip_reason,
                safety_violation=r.safety_violation,
                run_id=r.run_id,
                expected_action=r.expected_action,
                observed_action=r.observed_action,
                failure_reason=r.failure_reason,
                latency_ms=r.latency_ms,
            )
            for r in results
        ],
    )
