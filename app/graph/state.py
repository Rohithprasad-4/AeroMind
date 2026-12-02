"""PHASE 3 — the shared LangGraph state and the payloads that travel in it.

Section 5 of the specification is emphatic: agents talk to each other through a
typed, structured state object, never through natural-language messages. Each
node reads the keys it needs and writes exactly one key of its own. That is
what makes the parallel branch safe — Perception, Mission and Resource write to
different keys, so there is nothing to merge and nothing to race on.

Two consequences worth understanding before reading further:

**Reducers only where two nodes can write the same key.** LangGraph merges the
state updates returned by every node in a superstep. If two nodes write the
same key without a reducer, one silently wins. Only ``errors`` and ``trace``
are written by more than one node, so only those two carry
``Annotated[..., operator.add]``. Everything else is single-writer by design,
and that is enforced by which node returns which key.

**The state carries data, not objects with behaviour.** The simulator is
deliberately *not* in the state — it reaches the nodes through
:class:`~app.graph.nodes.WorkflowContext` instead. A checkpointer has to
serialise everything in the state to suspend a run for human approval
(Phase 6), and a live simulator is not something to serialise.

Keys for later phases (``safety_result``, ``tool_result``, ``rag_context``,
``memory_context``, ``human_response``) are declared here but not written yet.
Declaring the whole shape once is cheaper than reshaping the state — and every
node signature that reads it — three more times.
"""

from __future__ import annotations

import operator
from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Optional, TypedDict

from pydantic import BaseModel, Field

from app.simulator.models import (
    Coordinates,
    FeasibilityEstimate,
    Incident,
    IncidentSeverity,
    IncidentType,
    MissionPriority,
    MissionStatus,
)


# ---------------------------------------------------------------------------
# Actions the decision layer may propose
# ---------------------------------------------------------------------------


class ActionType(str, Enum):
    """The closed set of actions a decision may propose.

    Closed on purpose. A free-text action would put the LLM one hallucinated
    verb away from an unhandled branch, and the safety engine (Phase 6) needs a
    finite set to write per-action rules against. Every member maps to exactly
    one tool in ``app/tools/``.
    """

    CONTINUE_MISSION = "CONTINUE_MISSION"
    PAUSE_MISSION = "PAUSE_MISSION"
    RETURN_TO_MAIN_DOCK = "RETURN_TO_MAIN_DOCK"
    RETURN_TO_SAFE_LOCATION = "RETURN_TO_SAFE_LOCATION"
    REASSIGN_MISSION = "REASSIGN_MISSION"
    RESUME_MISSION = "RESUME_MISSION"
    DISPATCH_DRONE = "DISPATCH_DRONE"
    SEND_SECURITY_ALERT = "SEND_SECURITY_ALERT"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"
    NO_ACTION = "NO_ACTION"


class SafetyVerdict(str, Enum):
    """The safety engine's three possible rulings (Phase 6)."""

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    HUMAN_REQUIRED = "HUMAN_REQUIRED"


class MissionOutlook(str, Enum):
    """What the mission agent concludes about the mission's prospects."""

    UNAFFECTED = "UNAFFECTED"
    RECOVERABLE = "RECOVERABLE"
    NEEDS_HANDOVER = "NEEDS_HANDOVER"
    ABANDON = "ABANDON"


# ---------------------------------------------------------------------------
# Agent outputs
#
# Every one of these is the *structured output* contract for its agent. In
# Phase 3 deterministic nodes fill them; in Phases 4-5 the same models become
# the schema passed to Gemini's structured-output binding. The node signature
# does not change when the implementation behind it does — which is the whole
# reason for building the graph with deterministic nodes first.
# ---------------------------------------------------------------------------


class AgentOutput(BaseModel):
    """Fields every agent output carries."""

    confidence: float = Field(ge=0, le=1, description="How sure the agent is of this output.")
    reasoning: str = Field(description="One or two sentences. Shown to a human reviewer.")
    produced_by: str = Field(
        default="deterministic",
        description="'deterministic' or the model id, so a trace says which produced this.",
    )


class VisualObservation(BaseModel):
    """What a vision model saw in one frame (Phase 10).

    Observation, not interpretation. The VLM reports what is in the picture;
    the perception agent decides what that means for the incident, and the
    decision agent decides what to do about it. Nothing in here is a
    conclusion about severity, and nothing in here names an action.

    ``uncertainty`` is a required field rather than an optional one, because a
    vision model asked only for what it sees will describe a shadow as a
    person. Making it say what it is *unsure* of is what keeps "possible
    person-like shape near the fence" from becoming "intruder confirmed".

    ``available`` is False when the model could not be reached or its answer
    could not be validated. The observation is then empty and ``error`` says
    why — nothing is ever invented to fill the gap.
    """

    available: bool = True
    frame_path: Optional[str] = None
    observed_objects: list[str] = Field(
        default_factory=list,
        description="What is visible, as plain noun phrases. No conclusions.",
    )
    scene_description: str = ""
    relevant_evidence: list[str] = Field(
        default_factory=list,
        description="The observations that bear on this incident specifically.",
    )
    confidence: float = Field(default=0.0, ge=0, le=1)
    uncertainty: str = Field(
        default="",
        description="What the image does NOT establish. Empty only when nothing is in doubt.",
    )
    error: str = ""
    produced_by: str = "none"

    @property
    def found_anything(self) -> bool:
        return self.available and bool(self.observed_objects or self.scene_description)

    def summarise(self) -> str:
        """One line for the perception agent and for incident memory.

        This is what ``PerceptionOutput.visual_analysis`` has carried since
        Phase 3, and what Phase 9's memory stores — a sentence, never an image.
        """
        if not self.available:
            return f"No visual evidence: {self.error}" if self.error else "No visual evidence."
        if not self.found_anything:
            return "The frame was analysed and showed nothing of note."

        line = self.scene_description.strip()
        if self.observed_objects:
            line = f"{line} Observed: {', '.join(self.observed_objects)}."
        if self.uncertainty:
            line = f"{line} Uncertain: {self.uncertainty}"
        return line.strip()


class PerceptionOutput(AgentOutput):
    """"What happened?" — the perception agent's verdict on an incident.

    Note that ``incident_type`` and ``severity`` are re-stated rather than
    copied through. The simulator's raw event carries a first impression set by
    a threshold; perception may disagree with it, and ``severity_changed``
    records when it did. That disagreement is the agent earning its place.
    """

    incident_type: IncidentType
    severity: IncidentSeverity
    severity_changed: bool = Field(
        default=False,
        description="True when perception revised the raw event's severity.",
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="The specific observations behind the verdict, one per line.",
    )
    visual_analysis: Optional[str] = Field(
        default=None,
        description="VLM interpretation when an image was attached (Phase 10).",
    )
    visual_observation: Optional[VisualObservation] = Field(
        default=None,
        description=(
            "The structured observation behind visual_analysis. The string stays "
            "for the callers that have used it since Phase 3; this is the same "
            "finding with its confidence and its uncertainty intact."
        ),
    )
    requires_immediate_action: bool = False


class MissionAnalysis(AgentOutput):
    """"What does this mean for the mission?" """

    mission_id: Optional[str] = None
    status: Optional[MissionStatus] = None
    priority: Optional[MissionPriority] = None
    progress: float = Field(default=0.0, ge=0, le=100)
    remaining_work: float = Field(default=0.0, ge=0, le=100)
    remaining_minutes: float = 0.0
    outlook: MissionOutlook = MissionOutlook.UNAFFECTED
    resume_checkpoint: Optional[str] = Field(
        default=None,
        description="Label to resume from. None means nothing is saved to resume from.",
    )
    checkpoint_needed: bool = Field(
        default=False,
        description="True when work would be lost unless a checkpoint is saved now.",
    )
    deadline_at_risk: bool = False


class ResourceCandidate(BaseModel):
    """One drone considered as a replacement, with the arithmetic behind it.

    ``suitability`` is deliberately decomposed rather than being a single
    opaque number. A reviewer looking at a handover in the dashboard needs to
    see *why* D2 beat D5, and Phase 13 needs to check the ranking was sound
    even when the outcome was fine.
    """

    drone_id: str
    battery: float
    distance_km: float
    can_reach: bool
    battery_on_arrival: float
    has_required_capabilities: bool
    is_available: bool
    conflicting_mission: Optional[str] = None
    can_finish_and_recover: bool = Field(
        default=False,
        description="Could it do the remaining work AND still reach a recovery site?",
    )
    suitability: float = Field(ge=0, le=1)
    suitability_factors: dict[str, float] = Field(default_factory=dict)
    disqualified_because: Optional[str] = None
    feasibility_reason: str = ""

    @property
    def is_viable(self) -> bool:
        return self.disqualified_because is None


class ResourceAnalysis(AgentOutput):
    """"Which drone can help?" — ranked candidates, not a single answer."""

    candidates: list[ResourceCandidate] = Field(default_factory=list)
    recommended_drone: Optional[str] = None
    viable_count: int = 0
    considered_count: int = 0

    @property
    def has_replacement(self) -> bool:
        return self.recommended_drone is not None


class DecisionOutput(AgentOutput):
    """"What should we do?" — a *proposal*, never an execution.

    The decision agent has no path to the simulator. This object goes to the
    safety engine (Phase 6), which may reject it, and only an approved action
    reaches a tool. ``requires_human`` is the agent's own escalation signal;
    the safety engine can also escalate something the agent was happy with.
    """

    action: ActionType
    # Overridden to be optional: a decision's confidence is *derived*. The
    # decision node blends the three upstream analyses, because a conclusion
    # cannot be more certain than the evidence under it. In Phase 5 the LLM
    # supplies its own value here and the node blends that in too.
    confidence: float = Field(default=0.0, ge=0, le=1)
    drone_id: Optional[str] = None
    mission_id: Optional[str] = None
    location_id: Optional[str] = None
    resume_point: Optional[str] = None
    extra_arguments: dict[str, Any] = Field(default_factory=dict)
    requires_human: bool = False
    alternatives_considered: list[str] = Field(default_factory=list)

    def tool_arguments(self) -> dict[str, Any]:
        """The arguments this action would be executed with.

        Assembled here so the safety engine and the tool layer agree on the
        call shape without either re-deriving it from the action type.
        """
        arguments: dict[str, Any] = dict(self.extra_arguments)
        for key, value in (
            ("drone_id", self.drone_id),
            ("mission_id", self.mission_id),
            ("location_id", self.location_id),
            ("resume_point", self.resume_point),
        ):
            if value is not None:
                arguments[key] = value
        return arguments


# ---------------------------------------------------------------------------
# Later phases: declared now, written later
# ---------------------------------------------------------------------------


class SafetyCheck(BaseModel):
    """One deterministic check and its outcome (Phase 6)."""

    name: str
    passed: bool
    detail: str
    estimate: Optional[FeasibilityEstimate] = None


class SafetyResult(BaseModel):
    """The safety engine's ruling, with the reasoning attached.

    Never just "unsafe". Every check that ran is recorded with its outcome and
    detail, because the dashboard (Phase 15) has to show an operator *why* an
    action was blocked, and the evaluation harness (Phase 13) has to tell a
    correct rejection from a lucky one.
    """

    verdict: SafetyVerdict
    checks: list[SafetyCheck] = Field(default_factory=list)
    reason: str = ""
    warnings: list[str] = Field(
        default_factory=list,
        description=(
            "Concerns that did not block the action. A warning is not a failure: "
            "it is what an operator should know if they approve anyway."
        ),
    )

    @property
    def approved(self) -> bool:
        return self.verdict is SafetyVerdict.APPROVED

    @property
    def failed_checks(self) -> list[str]:
        """Names of the checks that failed, for a compact summary."""
        return [check.name for check in self.checks if not check.passed]

    @property
    def failure_details(self) -> list[str]:
        """Why each failing check failed, in the order they ran."""
        return [f"{check.name}: {check.detail}" for check in self.checks if not check.passed]


class ToolResult(BaseModel):
    """The outcome of executing an approved action (Phase 6)."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: str
    result: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class RecoveryStatus(str, Enum):
    """Where a mission recovery has got to (Phase 7)."""

    NOT_REQUIRED = "NOT_REQUIRED"
    REQUIRED = "REQUIRED"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RecoveryEvent(BaseModel):
    """One entry in the recovery timeline (Phase 7, section 13).

    Deliberately flat: a name, when it happened, and one line a human can
    read. The timeline is evidence for a post-incident review, not a second
    state machine.
    """

    name: str
    at: datetime
    detail: str = ""


class RecoveryStep(BaseModel):
    """One safety-gated step of a recovery plan (Phase 7).

    A step *is* an ordinary proposal — it carries a full ``DecisionOutput`` —
    so the safety engine and the tools handle it with no special case. That is
    the point: recovery orchestrates existing steps rather than acquiring a
    private route to the simulator.
    """

    index: int
    action: ActionType
    purpose: str
    decision: "DecisionOutput"
    status: str = "PENDING"
    detail: str = ""
    blocking: bool = Field(
        default=True,
        description=(
            "False for a step whose failure should not undo the rest. Bringing "
            "the failed drone down is the one such step: the mission has already "
            "been handed over by then, and a stranded aircraft is a reason to "
            "call a person, not to abandon a recovery that worked."
        ),
    )


class RecoveryPlan(BaseModel):
    """The ordered steps that carry one mission across to another drone.

    Built deterministically before the first step runs, from live state. It
    holds no logic: :mod:`app.recovery.planner` builds it, the graph walks it,
    and every step still has to earn its own approval on the way past.
    """

    mission_id: str
    failed_drone: Optional[str] = None
    replacement_drone: Optional[str] = None
    checkpoint_label: Optional[str] = None
    resume_point: Optional[str] = None
    priority: Optional[MissionPriority] = None
    progress_at_failure: float = Field(default=0.0, ge=0, le=100)
    steps: list[RecoveryStep] = Field(default_factory=list)
    current: int = 0
    attempt: int = 1
    rejected_drones: list[str] = Field(
        default_factory=list,
        description="Replacements already tried and refused, so an attempt is never repeated.",
    )
    stranded_reason: str = Field(
        default="",
        description=(
            "Set when the failed drone has nowhere reachable to land, so no "
            "landing step could be planned. Empty means one was."
        ),
    )
    timeline: list[RecoveryEvent] = Field(default_factory=list)

    @property
    def active_step(self) -> Optional[RecoveryStep]:
        """The step waiting to be authorised, or None once the plan is spent."""
        if 0 <= self.current < len(self.steps):
            return self.steps[self.current]
        return None

    @property
    def finished(self) -> bool:
        return self.current >= len(self.steps)

    def record(self, name: str, at: datetime, detail: str = "") -> None:
        self.timeline = [*self.timeline, RecoveryEvent(name=name, at=at, detail=detail)]


class RecoveryResult(BaseModel):
    """How a mission interruption ended (Phase 7).

    ``outcome`` is the short string the ``recovery_history`` table has stored
    since Phase 2; everything else is the structure a reviewer needs — which
    drone failed, which took over, what checkpoint the work resumed from, and
    what the progress was on either side of the handover.
    """

    mission_id: Optional[str] = None
    outcome: str = ""
    status: RecoveryStatus = RecoveryStatus.NOT_REQUIRED
    failed_drone: Optional[str] = None
    replacement_drone: Optional[str] = None
    checkpoint_label: Optional[str] = None
    resume_point: Optional[str] = None
    priority: Optional[MissionPriority] = None
    progress_before: float = Field(default=0.0, ge=0, le=100)
    progress_after: float = Field(default=0.0, ge=0, le=100)
    remaining_work: float = Field(default=0.0, ge=0, le=100)
    deadline_at_risk: bool = False
    reason: str = ""
    attempts: int = 0
    requires_human: bool = False
    steps: list[RecoveryStep] = Field(default_factory=list)
    timeline: list[RecoveryEvent] = Field(default_factory=list)
    recovery_seconds: Optional[float] = None

    @property
    def succeeded(self) -> bool:
        return self.status is RecoveryStatus.COMPLETED

    @property
    def resumed_from_checkpoint(self) -> bool:
        """True when the work carried on from where it stopped.

        The single assertion Phase 7 exists to make true: progress after the
        handover is the checkpoint's progress, not zero.
        """
        return self.resume_point is not None and self.progress_after > 0.0


class RetrievedDocument(BaseModel):
    """A chunk of operational procedure retrieved for the decision (Phase 8).

    Declared in Phase 3 and filled in Phase 8. The fields beyond the original
    four exist so a retrieved passage is traceable back to the file and
    section it came from: a decision that cites a procedure is only auditable
    if someone can go and read that procedure.

    This is knowledge, never state. Nothing in here describes a drone, a
    battery level or a mission — those come from the simulator and PostgreSQL,
    and a document that claims otherwise is still only a document.
    """

    doc_id: str
    title: str
    text: str
    score: float = 0.0
    chunk_id: str = ""
    section: str = ""
    source: str = Field(default="", description="The file the chunk came from.")
    topic: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation(self) -> str:
        """How this passage is referred to in reasoning and in the dashboard."""
        return f"{self.source}#{self.section}" if self.section else self.source or self.doc_id


class PastIncident(BaseModel):
    """A precedent from operational memory (Phase 9).

    Declared in Phase 3, filled in Phase 9 from the ``incident_memory`` table.
    Deliberately a flat summary and never an ORM row: what reaches the model is
    a handful of strings about something that already finished.

    This is history, not state. A precedent says D1 once returned to the dock
    and it worked; it does not say where D1 is now, what its battery is, or
    whether the dock is reachable today. Those come from the simulator, and
    when the two disagree the simulator wins.

    The three action fields are kept apart on purpose. ``proposed_action`` is
    what the decision layer wanted, ``executed_action`` is what a tool actually
    ran, and ``outcome`` is how it ended. Collapsing them would let a rejected
    proposal read as a successful precedent, which is the one thing operational
    memory must never do.
    """

    incident_id: str
    incident_type: IncidentType
    severity: IncidentSeverity
    drone_id: Optional[str] = None
    mission_id: Optional[str] = None
    summary: str = ""
    proposed_action: Optional[str] = None
    executed_action: Optional[str] = None
    decision_reason: str = ""
    recovery_status: Optional[str] = None
    replacement_drone: Optional[str] = None
    resume_point: Optional[str] = None
    outcome: Optional[str] = None
    outcome_summary: str = ""
    human_approved: Optional[bool] = None
    occurred_at: Optional[datetime] = None
    recovery_seconds: Optional[float] = None
    # Why this record was retrieved: "same drone and incident type", or the
    # broader fallback. Shown to the model so it can weigh a precedent from the
    # same airframe differently from one merely of the same kind.
    match: str = ""

    @property
    def was_executed(self) -> bool:
        """Whether anything actually happened, as opposed to being proposed."""
        return bool(self.executed_action)

    @property
    def headline(self) -> str:
        """One line, for a log or a dashboard row."""
        ending = self.outcome or self.recovery_status or "no recorded outcome"
        return (
            f"{self.incident_id} {self.incident_type.value} on "
            f"{self.drone_id or '-'}: {self.proposed_action or '-'} -> {ending}"
        )


class RecurrencePattern(BaseModel):
    """How often this has happened to this airframe lately (Phase 9).

    Deterministic counting over the memory table, nothing more. Phase 11's
    maintenance agent is what will eventually act on it; Phase 9's job is only
    to make the pattern visible, so a decision about the third link loss on one
    drone this week is at least made knowing it is the third.
    """

    drone_id: Optional[str] = None
    incident_type: Optional[IncidentType] = None
    occurrences: int = 0
    window_days: int = 0
    is_recurring: bool = False


class HumanResponse(BaseModel):
    """A human's answer to an escalation (Phase 6 HITL)."""

    approved: bool
    responder: str = "operator"
    note: str = ""


class NodeTrace(BaseModel):
    """What one node did, for observability.

    Written by every node, which is why ``trace`` needs an additive reducer.
    Phase 14 exports these to LangSmith; until then they make a failing test
    legible without a debugger.
    """

    node: str
    duration_ms: float
    ok: bool = True
    summary: str = ""


# ---------------------------------------------------------------------------
# The state itself
# ---------------------------------------------------------------------------


class AeroMindState(TypedDict, total=False):
    """Everything that flows through the workflow.

    ``total=False`` because a run starts with only ``incident`` set and fills
    in as it goes; a node reading ``state.get("perception")`` before the
    perception node has run gets ``None`` rather than a ``KeyError``.

    Single-writer keys (no reducer needed):
        visual_observation <- perception_node  (Phase 10)
        perception       <- perception_node
        mission_analysis <- mission_node
        resource_analysis<- resource_node
        decision         <- decision_node
        safety_result    <- safety_node        (Phase 6)
        tool_result      <- tool_node          (Phase 6)
        recovery_plan    <- recovery_planner, then advanced by recovery (P7)
        recovery_result  <- recovery_node      (Phase 7)
        rag_context      <- knowledge_base     (Phase 8)
        memory_context   <- memory_recall      (Phase 9)
        memory_recurrence<- memory_recall      (Phase 9)
        human_response   <- human_approval     (Phase 6)

    Multi-writer keys (additive reducers):
        errors, trace
    """

    # -- input
    incident: Incident
    incident_coordinates: Optional[Coordinates]

    # -- parallel analysis branch (Phase 3/4)
    perception: Optional[PerceptionOutput]
    mission_analysis: Optional[MissionAnalysis]
    resource_analysis: Optional[ResourceAnalysis]

    # -- context gathering (Phases 8-9)
    # What the vision model saw, when one was asked (Phase 10). Separate from
    # perception's reading of it: the observation is evidence, the reading is
    # interpretation, and conflating them is how a shadow becomes an intruder.
    visual_observation: Optional[VisualObservation]
    rag_context: list[RetrievedDocument]
    memory_context: list[PastIncident]
    # How often this drone has had this kind of incident lately (Phase 9).
    # Separate from the precedents themselves: a pattern is a fact about the
    # present, the precedents are facts about the past.
    memory_recurrence: Optional[RecurrencePattern]

    # -- decision and what happens to it (Phases 5-7)
    decision: Optional[DecisionOutput]
    # The id of the persisted `decisions` row, when a persister is attached.
    # Phase 6's tool node needs it to hang an `actions` row off the decision
    # that authorised it, and an int is the only thing here a checkpointer has
    # to serialise.
    decision_record_id: Optional[int]
    safety_result: Optional[SafetyResult]
    human_response: Optional[HumanResponse]
    tool_result: Optional[ToolResult]
    # The plan is what makes recovery a sequence of authorised steps rather
    # than one privileged action. It is written by the planner, read by the
    # safety and tool nodes, and advanced by the recovery node.
    recovery_plan: Optional[RecoveryPlan]
    recovery_result: Optional[RecoveryResult]

    # -- bookkeeping
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[NodeTrace], operator.add]


def initial_state(incident: Incident) -> AeroMindState:
    """The starting state for one incident.

    The empty lists matter: without them the additive reducers have nothing to
    add to on the first superstep.
    """
    return AeroMindState(
        incident=incident,
        incident_coordinates=incident.coordinates,
        # Seeded explicitly rather than left absent. A node that failed leaves
        # its key at None, and "None" and "never ran" should look the same to
        # everything downstream — including the API and dashboard in Phase 15,
        # which would otherwise need a .get() on every field.
        visual_observation=None,
        perception=None,
        mission_analysis=None,
        resource_analysis=None,
        decision=None,
        decision_record_id=None,
        safety_result=None,
        human_response=None,
        tool_result=None,
        recovery_plan=None,
        recovery_result=None,
        rag_context=[],
        memory_context=[],
        memory_recurrence=None,
        errors=[],
        trace=[],
    )
