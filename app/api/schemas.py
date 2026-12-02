"""PHASE 14 — the API's public contracts.

Separate from the domain models on purpose, and the reason is not ceremony.
``app.simulator.models.Drone`` carries ``health``, ``last_seen`` and a
coordinate object that the agents reason over; ``app.graph.state`` carries a
``RecoveryPlan`` with a full ``DecisionOutput`` per step. Publishing those as
the API contract would mean every internal refactor is a breaking change for
whatever consumes it, and would push a great deal of shape at a dashboard that
wants six fields.

So these are **projections**: each one is built from the domain object by a
``from_domain`` classmethod, in one place, and the routes stay free of
field-by-field copying. Nothing here re-derives anything — if a value is not
already computed by the simulator, the graph or a repository, it is not here.

Three rules the whole module follows:

* **No ORM objects, ever.** Section 13. A repository row becomes a projection
  before it leaves a route.
* **No invented fields.** Section 4 and section 10 both say it. Where the
  domain has no answer — a mission with no deadline, a run that never reached
  a tool — the field is ``None`` rather than a plausible default.
* **Nothing sensitive.** Section 29. No paths, no connection strings, no keys;
  tool arguments go through the Phase 13 redactor on the way out.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.observability import sanitise_arguments
from app.simulator.models import Drone, Mission

# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Liveness. Deliberately answerable without touching anything."""

    status: str = Field(default="ok", examples=["ok"])
    service: str = "aeromind"


class CapabilityStatus(BaseModel):
    name: str
    available: bool
    detail: str = ""


class ReadinessResponse(BaseModel):
    """Readiness: the local dependencies, and whether each is actually there.

    ``ready`` is about the things the API cannot serve without — the simulator
    and the compiled graph. The optional subsystems are listed with their
    state so an operator can see that, say, memory is off because PostgreSQL
    is unreachable, without that making the process unready. LangSmith is not
    consulted at all (section 30).
    """

    ready: bool
    drones: int
    missions: int
    capabilities: list[CapabilityStatus]


# ---------------------------------------------------------------------------
# Drones
# ---------------------------------------------------------------------------


class Coordinates(BaseModel):
    latitude: float
    longitude: float
    altitude_m: float = 0.0


class DroneResponse(BaseModel):
    """One drone, as the fleet view needs it."""

    drone_id: str
    name: str
    status: str
    battery: float = Field(description="Percent remaining, 0-100.")
    location: Coordinates
    capabilities: list[str]
    is_assignable: bool = Field(
        description="Whether this drone may be given new work right now."
    )
    current_mission: Optional[str] = None
    home_site_id: Optional[str] = None
    last_seen: Optional[datetime] = None
    maintenance_required: bool = Field(
        description="True when the simulator has this drone grounded for maintenance."
    )
    maintenance_reason: Optional[str] = Field(
        default=None,
        description=(
            "Why an open maintenance recommendation holds this drone back, when "
            "one is on file. Null when maintenance is unavailable or nothing is open."
        ),
    )

    @classmethod
    def from_domain(
        cls, drone: Drone, *, maintenance_reason: Optional[str] = None
    ) -> "DroneResponse":
        return cls(
            drone_id=drone.id,
            name=drone.name,
            status=drone.status.value,
            battery=round(drone.battery, 2),
            location=Coordinates(
                latitude=drone.coordinates.latitude,
                longitude=drone.coordinates.longitude,
                altitude_m=getattr(drone.coordinates, "altitude_m", 0.0),
            ),
            capabilities=[c.value for c in drone.capabilities],
            is_assignable=drone.is_assignable,
            current_mission=drone.current_mission,
            home_site_id=drone.home_site_id,
            last_seen=drone.last_seen,
            maintenance_required=drone.status.value == "MAINTENANCE_REQUIRED",
            maintenance_reason=maintenance_reason,
        )


class DroneListResponse(BaseModel):
    count: int
    drones: list[DroneResponse]


# ---------------------------------------------------------------------------
# Missions
# ---------------------------------------------------------------------------


class CheckpointResponse(BaseModel):
    label: str
    progress: float
    saved_at: Optional[datetime] = None
    note: str = ""


class MissionResponse(BaseModel):
    """One mission, including where it would resume from."""

    mission_id: str
    name: str
    status: str
    priority: str
    assigned_drone: Optional[str] = None
    progress: float = Field(description="Percent complete, 0-100.")
    remaining_work: float
    remaining_minutes: float
    required_capabilities: list[str]
    deadline: Optional[datetime] = None
    is_overdue: bool
    resume_point: Optional[str] = None
    latest_checkpoint: Optional[CheckpointResponse] = None
    checkpoint_count: int
    previous_drones: list[str] = Field(
        description="Drones this mission has already been handed away from."
    )
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @classmethod
    def from_domain(cls, mission: Mission) -> "MissionResponse":
        latest = mission.latest_checkpoint
        return cls(
            mission_id=mission.id,
            name=mission.name,
            status=mission.status.value,
            priority=mission.priority.value,
            assigned_drone=mission.assigned_drone,
            progress=round(mission.progress, 2),
            remaining_work=round(mission.remaining_work, 2),
            remaining_minutes=round(mission.remaining_minutes, 2),
            required_capabilities=[c.value for c in mission.required_capabilities],
            deadline=mission.deadline,
            is_overdue=mission.is_overdue,
            resume_point=mission.resume_point,
            latest_checkpoint=(
                CheckpointResponse(
                    label=latest.label,
                    progress=round(latest.progress, 2),
                    saved_at=getattr(latest, "saved_at", None),
                    note=getattr(latest, "note", "") or "",
                )
                if latest is not None
                else None
            ),
            checkpoint_count=len(mission.checkpoints),
            previous_drones=list(mission.previous_drones),
            created_at=mission.created_at,
            completed_at=mission.completed_at,
        )


class MissionListResponse(BaseModel):
    count: int
    missions: list[MissionResponse]


class TimelineEvent(BaseModel):
    """One thing that actually happened, with when and where it came from.

    ``source`` names the system of record — ``simulator``, ``incident_memory``,
    ``recovery_history`` — so a reader can tell a live-state fact from a
    persisted one, and so section 10's "do not create fake timeline events" is
    checkable rather than promised.
    """

    at: Optional[datetime]
    kind: str
    summary: str
    source: str
    detail: dict[str, Any] = Field(default_factory=dict)


class MissionTimelineResponse(BaseModel):
    mission_id: str
    count: int
    events: list[TimelineEvent]
    sources: list[str] = Field(
        description="Which systems of record contributed. Short when PostgreSQL is absent."
    )


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------


class IncidentRequest(BaseModel):
    """Submit an incident to the workflow.

    Only what the existing ``Incident`` model actually needs. ``mission_id`` is
    absent on purpose: the simulator derives it from the drone's current
    mission, and letting a client assert a different one would let the API
    describe a world the simulator does not have.
    """

    incident_type: str = Field(
        description=(
            "One of LOW_BATTERY, GPS_DEGRADED, COMMUNICATION_LOST, "
            "OBSTACLE_DETECTED, DRONE_FAILURE, EQUIPMENT_DAMAGE, UNUSUAL_ACTIVITY."
        ),
        examples=["COMMUNICATION_LOST"],
    )
    drone_id: str = Field(description="The drone the incident is about.", examples=["D1"])
    severity: Optional[str] = Field(
        default=None,
        description=(
            "INFO, WARNING or CRITICAL. Left out, the simulator's own event "
            "thresholds decide, which is usually what you want."
        ),
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Evidence for the incident record. Kept as given; never executed.",
    )
    execute_actions: bool = Field(
        default=True,
        description=(
            "False runs the full analysis, decision and safety ruling without "
            "reaching a tool — advisory mode. It cannot make an unsafe action "
            "safe; it only stops a safe one from being carried out."
        ),
    )


class PerceptionSummary(BaseModel):
    incident_type: str
    severity: str
    severity_changed: bool
    confidence: float
    requires_immediate_action: bool
    evidence: list[str]
    visual_summary: Optional[str] = None
    produced_by: str


class MissionAnalysisSummary(BaseModel):
    mission_id: Optional[str] = None
    outlook: str
    progress: float
    remaining_work: float
    resume_checkpoint: Optional[str] = None
    checkpoint_needed: bool
    deadline_at_risk: bool
    confidence: float


class CandidateSummary(BaseModel):
    drone_id: str
    battery: float
    distance_km: float
    suitability: float
    is_viable: bool
    disqualified_because: Optional[str] = None


class ResourceAnalysisSummary(BaseModel):
    considered: int
    viable: int
    recommended_drone: Optional[str] = None
    candidates: list[CandidateSummary]


class DecisionSummary(BaseModel):
    action: str
    drone_id: Optional[str] = None
    mission_id: Optional[str] = None
    location_id: Optional[str] = None
    resume_point: Optional[str] = None
    confidence: float
    requires_human: bool
    reasoning: str
    produced_by: str
    alternatives_considered: list[str]


class SafetyCheckSummary(BaseModel):
    name: str
    passed: bool
    detail: str


class SafetyResultSummary(BaseModel):
    verdict: str
    reason: str = ""
    checks: list[SafetyCheckSummary]
    failed_checks: list[str]
    warnings: list[str]


class ToolResultSummary(BaseModel):
    tool_name: str
    status: str
    arguments: dict[str, Any] = Field(
        description="Sanitised through the Phase 13 redactor before it leaves the process."
    )
    error: Optional[str] = None


class RecoveryResultSummary(BaseModel):
    mission_id: Optional[str] = None
    status: str
    outcome: str = ""
    failed_drone: Optional[str] = None
    replacement_drone: Optional[str] = None
    checkpoint_label: Optional[str] = None
    resume_point: Optional[str] = None
    progress_before: float
    progress_after: float
    resumed_from_checkpoint: bool
    attempts: int
    reason: str = ""


class KnowledgeReference(BaseModel):
    """A retrieved procedure, by reference. Never its text (section 10)."""

    doc_id: str
    title: str
    source: str
    section: str = ""
    score: float


class PrecedentReference(BaseModel):
    incident_id: str
    incident_type: str
    outcome: str


class NodeTiming(BaseModel):
    node: str
    duration_ms: float
    ok: bool


class IncidentRunResponse(BaseModel):
    """What one run through AeroMind produced.

    Section 7's list, and no more: a concise projection rather than the
    LangGraph state. The analyses, the proposal, the ruling, the execution and
    the recovery — each one summarised from the object the workflow already
    built.
    """

    incident_id: str
    run_id: Optional[str] = None
    incident_type: str
    severity: str
    drone_id: Optional[str] = None
    mission_id: Optional[str] = None
    status: str = Field(
        description="completed, awaiting_human, or errors — how the run ended."
    )
    awaiting_human: bool = Field(
        description="True when the run is suspended at the human-approval interrupt."
    )

    perception: Optional[PerceptionSummary] = None
    mission_analysis: Optional[MissionAnalysisSummary] = None
    resource_analysis: Optional[ResourceAnalysisSummary] = None
    decision: Optional[DecisionSummary] = None
    safety: Optional[SafetyResultSummary] = None
    tool: Optional[ToolResultSummary] = None
    recovery: Optional[RecoveryResultSummary] = None

    knowledge: list[KnowledgeReference] = Field(default_factory=list)
    precedents: list[PrecedentReference] = Field(default_factory=list)

    errors: list[str] = Field(default_factory=list)
    nodes: list[NodeTiming] = Field(default_factory=list)
    total_node_ms: float = 0.0


class IncidentRecordResponse(BaseModel):
    """An incident as the system currently holds it.

    Live simulator state always; the persisted outcome as well when PostgreSQL
    is reachable and the run concluded. Section 8 is explicit that only what
    exists should be exposed, so the memory fields are absent rather than
    guessed when there is no memory of it.
    """

    incident_id: str
    incident_type: str
    severity: str
    status: str
    drone_id: Optional[str] = None
    mission_id: Optional[str] = None
    detected_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    has_image: bool = False

    remembered: bool = Field(
        default=False, description="Whether incident memory holds a concluded outcome."
    )
    proposed_action: Optional[str] = None
    executed_action: Optional[str] = None
    outcome: Optional[str] = None
    outcome_summary: Optional[str] = None
    safety_verdict: Optional[str] = None
    human_approved: Optional[bool] = None


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


class RecoveryRequest(BaseModel):
    """Ask the workflow to handle a mission whose drone is in trouble.

    There is no ``replacement_drone`` field, and that absence is the point:
    naming the replacement here would put resource selection in the client's
    hands and route around the Phase 7 planner and the safety engine. The
    request says what happened; the system decides what to do about it.
    """

    incident_type: str = Field(
        default="DRONE_FAILURE",
        description=(
            "What has gone wrong with the assigned drone. The workflow decides "
            "what follows — this is an observation, not an instruction."
        ),
        examples=["DRONE_FAILURE"],
    )
    severity: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)
    execute_actions: bool = True


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class EvaluationRequest(BaseModel):
    """Which scenarios to run. Everything, if neither filter is given."""

    scenario_ids: Optional[list[str]] = Field(
        default=None, description="Run only these scenarios, by id."
    )
    categories: Optional[list[str]] = Field(
        default=None,
        description=(
            "Run only these categories: normal, battery, communication, gps, "
            "failure, recovery, vlm, safety, hitl, multi, rag, memory, maintenance."
        ),
    )


class ScenarioResultResponse(BaseModel):
    scenario_id: str
    name: str
    category: str
    passed: bool
    skipped: bool
    skip_reason: str = ""
    safety_violation: bool
    run_id: str = ""
    expected_action: Optional[str] = None
    observed_action: Optional[str] = None
    failure_reason: str = ""
    latency_ms: Optional[float] = None


class EvaluationResponse(BaseModel):
    """The measured result of a suite run. Nothing here is a target.

    ``accuracy`` holds only the metrics some scenario actually asserted — a
    metric nothing exercised is absent rather than reported as perfect, which
    is the Phase 12 contract carried through unchanged.
    """

    evaluation_run_id: str
    mode: str
    total_scenarios: int
    evaluated: int
    passed: int
    failed: int
    skipped: int
    safety_violations: int
    safety_violation_rate: Optional[float] = None
    accuracy: dict[str, float]
    counts: dict[str, list[int]]
    average_latency_ms: Optional[float] = None
    average_recovery_time_ms: Optional[float] = None
    failed_scenarios: list[str]
    skipped_scenarios: list[str]
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    results: list[ScenarioResultResponse]


class ScenarioCatalogueEntry(BaseModel):
    scenario_id: str
    name: str
    category: str
    description: str
    needs_database: bool


class ScenarioCatalogueResponse(BaseModel):
    count: int
    categories: list[str]
    scenarios: list[ScenarioCatalogueEntry]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    """The one error shape every failure uses.

    ``detail`` is a sentence for a person; ``error`` is a stable code for a
    client to branch on. There is no traceback and no internal path here —
    section 29 — and the structured log carries the diagnosis instead, joined
    to this response by ``request_id``.
    """

    error: str = Field(description="A stable machine-readable code.")
    detail: str = Field(description="One sentence a human can act on.")
    request_id: Optional[str] = Field(
        default=None, description="Correlates this response with the server logs."
    )


# ---------------------------------------------------------------------------
# Projections from the workflow's own objects
# ---------------------------------------------------------------------------


def summarise_run(
    final: Any,
    *,
    incident: Any,
    run_id: Optional[str],
    awaiting_human: bool,
) -> IncidentRunResponse:
    """Project a finished ``AeroMindState`` into the API response.

    The only place the state is unpacked, so a route never touches it and a
    change to the state's shape lands here rather than in five handlers.
    """
    perception = final.get("perception")
    mission_analysis = final.get("mission_analysis")
    resource = final.get("resource_analysis")
    decision = final.get("decision")
    safety = final.get("safety_result")
    tool = final.get("tool_result")
    recovery = final.get("recovery_result")
    trace = final.get("trace") or []
    errors = list(final.get("errors") or [])

    return IncidentRunResponse(
        incident_id=incident.id,
        run_id=run_id,
        incident_type=incident.type.value,
        severity=incident.severity.value,
        drone_id=incident.drone_id,
        mission_id=incident.mission_id,
        status="awaiting_human" if awaiting_human else ("errors" if errors else "completed"),
        awaiting_human=awaiting_human,
        perception=(
            PerceptionSummary(
                incident_type=perception.incident_type.value,
                severity=perception.severity.value,
                severity_changed=perception.severity_changed,
                confidence=round(perception.confidence, 3),
                requires_immediate_action=perception.requires_immediate_action,
                evidence=list(perception.evidence),
                visual_summary=perception.visual_analysis,
                produced_by=perception.produced_by,
            )
            if perception
            else None
        ),
        mission_analysis=(
            MissionAnalysisSummary(
                mission_id=mission_analysis.mission_id,
                outlook=mission_analysis.outlook.value,
                progress=round(mission_analysis.progress, 2),
                remaining_work=round(mission_analysis.remaining_work, 2),
                resume_checkpoint=mission_analysis.resume_checkpoint,
                checkpoint_needed=mission_analysis.checkpoint_needed,
                deadline_at_risk=mission_analysis.deadline_at_risk,
                confidence=round(mission_analysis.confidence, 3),
            )
            if mission_analysis
            else None
        ),
        resource_analysis=(
            ResourceAnalysisSummary(
                considered=resource.considered_count,
                viable=resource.viable_count,
                recommended_drone=resource.recommended_drone,
                candidates=[
                    CandidateSummary(
                        drone_id=c.drone_id,
                        battery=round(c.battery, 2),
                        distance_km=round(c.distance_km, 3),
                        suitability=round(c.suitability, 3),
                        is_viable=c.is_viable,
                        disqualified_because=c.disqualified_because,
                    )
                    for c in resource.candidates
                ],
            )
            if resource
            else None
        ),
        decision=(
            DecisionSummary(
                action=decision.action.value,
                drone_id=decision.drone_id,
                mission_id=decision.mission_id,
                location_id=decision.location_id,
                resume_point=decision.resume_point,
                confidence=round(decision.confidence, 3),
                requires_human=decision.requires_human,
                reasoning=decision.reasoning,
                produced_by=decision.produced_by,
                alternatives_considered=list(decision.alternatives_considered),
            )
            if decision
            else None
        ),
        safety=(
            SafetyResultSummary(
                verdict=safety.verdict.value,
                reason=safety.reason,
                checks=[
                    SafetyCheckSummary(name=c.name, passed=c.passed, detail=c.detail)
                    for c in safety.checks
                ],
                failed_checks=list(safety.failed_checks),
                warnings=list(safety.warnings),
            )
            if safety
            else None
        ),
        tool=(
            ToolResultSummary(
                tool_name=tool.tool_name,
                status=tool.status,
                arguments=sanitise_arguments(tool.arguments),
                error=tool.error,
            )
            if tool
            else None
        ),
        recovery=(
            RecoveryResultSummary(
                mission_id=recovery.mission_id,
                status=recovery.status.value,
                outcome=recovery.outcome,
                failed_drone=recovery.failed_drone,
                replacement_drone=recovery.replacement_drone,
                checkpoint_label=recovery.checkpoint_label,
                resume_point=recovery.resume_point,
                progress_before=round(recovery.progress_before, 2),
                progress_after=round(recovery.progress_after, 2),
                resumed_from_checkpoint=recovery.resumed_from_checkpoint,
                attempts=recovery.attempts,
                reason=recovery.reason,
            )
            if recovery
            else None
        ),
        knowledge=[
            KnowledgeReference(
                doc_id=d.doc_id,
                title=d.title,
                source=d.source,
                section=d.section,
                score=round(d.score, 4),
            )
            for d in (final.get("rag_context") or [])
        ],
        precedents=[
            PrecedentReference(
                incident_id=p.incident_id,
                incident_type=p.incident_type.value,
                outcome=p.outcome,
            )
            for p in (final.get("memory_context") or [])
        ],
        errors=errors,
        nodes=[NodeTiming(node=t.node, duration_ms=round(t.duration_ms, 2), ok=t.ok) for t in trace],
        total_node_ms=round(sum(t.duration_ms for t in trace), 2),
    )
