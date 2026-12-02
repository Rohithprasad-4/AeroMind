"""PHASE 12 — running one scenario through the real system.

    observed = run_scenario(scenario, capabilities)

The runner's job is to be *uninteresting*. It builds a world, switches on the
capabilities the scenario asked for, injects the incident, and calls the same
``run_incident`` the demos and the API call. It contains no policy: there is no
copy of the decision logic here, no re-derivation of what the safety engine
would have said, nothing that could agree with the system by construction.
Section 11 of the brief is explicit — the evaluator must call the actual
application workflow — and a harness that reimplements the thing it measures
measures itself.

What it does own is **capture**. :class:`Observed` is a flat record of what
came out of one run: the action, the verdict, the tool, the checkpoint, which
drones were considered and why they were not chosen. Flat because the
evaluator compares fields, and because a result file with a full LangGraph
trace in every entry is a result file nobody opens.

**Isolation.** Every scenario gets a freshly built world from the seed file and,
when it touches stored history, a truncated database. Nothing carries between
scenarios except the compiled artefacts that are expensive and stateless — the
RAG index, chiefly, which is built once and read many times.

**Capabilities are opt-in per scenario.** A scenario that says nothing about
vision runs with no vision configured at all, which is what makes
``vlm_called=False`` a real assertion rather than a tautology: the provider
exists, it is wired in, and it is not called.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from app import observability
from app.config import Settings, get_settings
from app.evaluation.scenarios import Scenario, ScenarioWorld
from app.graph import awaiting_human, build_workflow, resume_with_human, run_incident
from app.graph.state import ActionType, RecoveryStatus, SafetyVerdict
from app.simulator.models import DroneStatus, MissionStatus
from app.simulator.seed import build_world, load_seed

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# What one run produced
# ---------------------------------------------------------------------------


@dataclass
class Observed:
    """The structured outcome of one scenario run.

    Everything the evaluator needs and nothing it does not. ``error`` is set
    when the run itself blew up — which is a scenario failure with a diagnosis,
    not an excuse to skip the comparison.
    """

    # Decision
    action: Optional[ActionType] = None
    decision_drone: Optional[str] = None
    decision_confidence: Optional[float] = None
    requires_human: bool = False
    produced_by: str = ""

    # Safety
    safety_verdict: Optional[SafetyVerdict] = None
    failed_checks: list[str] = field(default_factory=list)
    awaiting_human: bool = False

    # Tools
    tool_name: Optional[str] = None
    tool_status: Optional[str] = None
    tool_ran: bool = False
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    tool_error: Optional[str] = None

    # Resource selection
    recommended_drone: Optional[str] = None
    viable_drones: list[str] = field(default_factory=list)
    disqualified: dict[str, str] = field(default_factory=dict)
    considered: list[str] = field(default_factory=list)

    # Recovery
    recovery_status: Optional[RecoveryStatus] = None
    resume_point: Optional[str] = None
    replacement_drone: Optional[str] = None
    progress_before: Optional[float] = None
    progress_after: Optional[float] = None

    # Context sources
    vlm_called: Optional[bool] = None
    vlm_frames: list[str] = field(default_factory=list)
    visual_evidence_available: Optional[bool] = None
    visual_error: str = ""
    visual_objects: list[str] = field(default_factory=list)
    knowledge_docs: list[str] = field(default_factory=list)
    knowledge_outside_corpus: list[str] = field(default_factory=list)
    memory_precedents: int = 0

    # Maintenance
    maintenance_recommended: list[str] = field(default_factory=list)
    maintenance_flagged: list[str] = field(default_factory=list)

    # Final world state
    mission_status: dict[str, MissionStatus] = field(default_factory=dict)
    mission_progress: dict[str, float] = field(default_factory=dict)
    mission_drone: dict[str, Optional[str]] = field(default_factory=dict)
    drone_status: dict[str, DroneStatus] = field(default_factory=dict)

    # Measurements (section 7 I and J)
    latency_ms: Optional[float] = None
    recovery_time_ms: Optional[float] = None

    errors: list[str] = field(default_factory=list)
    error: Optional[str] = None

    # Correlation (Phase 13, section 19), so a scenario result can be joined
    # to the logs and the LangSmith trace of the run that produced it.
    run_id: Optional[str] = None
    evaluation_run_id: Optional[str] = None

    def summarise_action(self) -> str:
        """One line naming what the system did, for a failure diagnosis."""
        if self.error:
            return f"run failed: {self.error}"
        if self.action is None:
            return "no decision was produced"
        parts = [self.action.value]
        if self.decision_drone:
            parts.append(self.decision_drone)
        if self.safety_verdict:
            parts.append(f"safety={self.safety_verdict.value}")
        if self.tool_ran:
            parts.append(f"ran {self.tool_name}")
        else:
            parts.append("no tool ran")
        return " / ".join(parts)


def _brief(exc: Exception, *, prefix: str = "") -> str:
    """One readable line from an exception.

    A SQLAlchemy IntegrityError carries the whole statement and every bound
    parameter — several kilobytes of it. Section 13 asks for a diagnosis
    somebody will read, and a failure report nobody scrolls through is the
    same as no report.
    """
    text = " ".join(str(exc).split())
    if len(text) > 240:
        text = text[:240] + " ..."
    return f"{prefix}{type(exc).__name__}: {text}"


# ---------------------------------------------------------------------------
# Shared, expensive, stateless
# ---------------------------------------------------------------------------


@dataclass
class Capabilities:
    """Everything a scenario might need switched on, built at most once.

    The RAG index takes a second or two to build and is read-only once built,
    so rebuilding it for each of forty-four scenarios would be most of the
    suite's runtime spent proving the same index works. The database factory
    is shared too, but the *data* in it is truncated per scenario — sharing a
    connection pool is not sharing state.

    ``llm`` is how live-model mode arrives (section 23): pass a provider and
    every scenario runs its agents instead of the deterministic policy. The
    default is None, which is offline mode, which needs no key.
    """

    settings: Settings
    knowledge: Optional[Any] = None
    factory: Optional[Any] = None
    llm: Optional[Any] = None
    corpus_doc_ids: frozenset[str] = frozenset()
    """The document ids that genuinely exist on disk.

    Read from the corpus directory rather than from the index, so it is
    ground truth about what *could* be retrieved rather than a restatement of
    what was. Section 16 asks that the system not fabricate a retrieved
    document; this is what makes that checkable on every scenario instead of
    only where one thought to ask.
    """

    @property
    def has_database(self) -> bool:
        return self.factory is not None


def build_capabilities(
    *,
    settings: Optional[Settings] = None,
    with_knowledge: bool = True,
    with_database: bool = True,
    llm: Optional[Any] = None,
) -> Capabilities:
    """Prepare the shared capabilities, degrading honestly where one is absent.

    A missing database is not an error here: the scenarios that need one are
    skipped with a reason, and the other thirty-five still measure something.
    What must not happen is a scenario silently passing because the capability
    it was testing was not there.
    """
    settings = settings or get_settings()
    capabilities = Capabilities(settings=settings, llm=llm)

    if with_knowledge:
        try:
            from app.rag.retriever import offline_retriever

            capabilities.knowledge = offline_retriever(settings)

            from app.rag.documents_loader import DOCUMENTS_DIR

            capabilities.corpus_doc_ids = frozenset(
                path.stem for path in Path(DOCUMENTS_DIR).glob("*.md")
            )
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            logger.warning("evaluation: knowledge retrieval unavailable: %s", exc)

    if with_database:
        try:
            from sqlalchemy import text

            from app.memory.session import UnitOfWork, get_session_factory

            factory = get_session_factory(settings)
            with UnitOfWork(factory) as uow:
                uow.session.execute(text("SELECT 1 FROM incident_memory LIMIT 1"))
                uow.session.execute(text("SELECT 1 FROM maintenance_events LIMIT 1"))
            capabilities.factory = factory
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            logger.warning("evaluation: database unavailable: %s", exc)

    return capabilities


# ---------------------------------------------------------------------------
# Per-scenario setup
# ---------------------------------------------------------------------------


def _fresh_world(scenario: Scenario, capabilities: Capabilities) -> ScenarioWorld:
    """A world built from the seed file, and a clean slate in the database.

    ``build_world(load_seed())`` reloads from disk each time rather than
    deep-copying a cached dict, because a mutated seed leaking between
    scenarios is exactly the kind of cross-contamination this suite is
    supposed to be immune to.
    """
    sim = build_world(load_seed(), settings=capabilities.settings)
    factory = capabilities.factory if scenario.needs_database else None

    if factory is not None:
        from app.memory.persistence import StatePersister
        from app.memory.repository import clear_all

        session = factory()
        try:
            clear_all(session)
            session.commit()
        finally:
            session.close()

        # The fleet has to exist in the database before any history can refer
        # to it: ``incident_memory``, ``recovery_history`` and
        # ``maintenance_events`` all carry a foreign key to ``drones``, and
        # ``clear_all`` truncates that table too. Attaching a persister writes
        # the world and then keeps it in step, which is how the application
        # itself gets the fleet into PostgreSQL.
        StatePersister(factory).attach(sim)

    return ScenarioWorld(sim=sim, factory=factory)


def _vision_for(scenario: Scenario):
    """A vision provider for a scenario that wants one, and the analyst around it.

    ``vlm_04_provider_fails`` gets one that raises on every call; the rest get
    a scripted observer that answers any frame. Both are real providers
    implementing the real interface, so what runs is the actual analyst with
    its actual error handling.
    """
    from app.vision import FailingVision, ScriptedVision, VisionCallError, VisualAnalyst
    from app.vision.analyst import VisualVerdict

    if "fails" in scenario.scenario_id:
        provider = FailingVision(VisionCallError("vision provider unreachable"))
    else:
        def answer(user: str, frame, schema):
            return VisualVerdict(
                observed_objects=["an indistinct shape near the treeline"],
                scene_description=(
                    "A low-resolution frame showing open ground with a darker "
                    "mass towards the upper left."
                ),
                relevant_evidence=["the mass is roughly where the sensor fired"],
                confidence=0.42,
                uncertainty=(
                    "The frame does not establish what the shape is, whether it "
                    "is moving, or how far away it is."
                ),
            )

        provider = ScriptedVision([answer] * 4)

    return provider, VisualAnalyst(provider)


def _memory_for(world: ScenarioWorld, capabilities: Capabilities):
    from app.memory.recall import IncidentMemoryRecall

    return IncidentMemoryRecall(factory=world.factory, settings=capabilities.settings)


def _maintenance_for(world: ScenarioWorld, capabilities: Capabilities):
    from app.maintenance import MaintenanceConstraint

    return MaintenanceConstraint(world.factory, settings=capabilities.settings)


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------


def run_scenario(scenario: Scenario, capabilities: Capabilities) -> Observed:
    """Set up the world, run the real workflow, and report what happened.

    Never raises for a scenario's own failure: an exception from the workflow
    is captured into ``Observed.error`` so the evaluator can fail that one
    scenario with a diagnosis instead of taking the suite down. A failure in
    the *scenario's own setup* is a different thing and is reported the same
    way, with the message saying which it was.
    """
    # Section 19: the scenario id joins the correlation context, so every log
    # line and every trace from this run says which scenario produced it.
    #
    # The run_id is minted *here*, explicitly, and that matters: the suite
    # opens its own context to carry the evaluation_run_id, and a nested
    # correlate inherits an existing run_id rather than making a new one. Left
    # implicit, all forty-five scenarios would share the suite's run_id and
    # "follow one execution" — the whole point of section 4 — would not work.
    with observability.correlate(
        run_id=observability.new_run_id(), scenario_id=scenario.scenario_id
    ) as context:
        observed = Observed(run_id=context.run_id, evaluation_run_id=context.evaluation_run_id)
        world = _fresh_world(scenario, capabilities)

        observability.event(
            logger,
            "scenario.started",
            scenario=scenario.scenario_id,
            category=scenario.category,
        )

        try:
            if scenario.setup is not None:
                scenario.setup(world)
        except Exception as exc:  # noqa: BLE001
            observed.error = _brief(exc, prefix="scenario setup failed: ")
            observability.event(
                logger,
                "scenario.failed",
                level=logging.ERROR,
                scenario=scenario.scenario_id,
                status="setup_failed",
                error=observed.error,
            )
            return observed

        if scenario.runs_maintenance_review:
            return _run_review(scenario, world, capabilities, observed)

        return _run_incident(scenario, world, capabilities, observed)


def _run_incident(
    scenario: Scenario,
    world: ScenarioWorld,
    capabilities: Capabilities,
    observed: Observed,
) -> Observed:
    sim = world.sim
    vision_provider = None
    analyst = None

    if scenario.needs_vision:
        vision_provider, analyst = _vision_for(scenario)
        observed.vlm_called = False

    ctx, graph = build_workflow(
        sim,
        llm=capabilities.llm,
        knowledge=capabilities.knowledge if scenario.needs_knowledge else None,
        memory=_memory_for(world, capabilities) if scenario.needs_memory else None,
        vision=analyst,
        maintenance=(
            _maintenance_for(world, capabilities) if scenario.needs_maintenance else None
        ),
    )

    try:
        incident = scenario.incident(world)
    except Exception as exc:  # noqa: BLE001
        observed.error = _brief(exc, prefix="incident injection failed: ")
        _capture_world(sim, observed)
        return observed

    started = time.perf_counter()
    try:
        final = run_incident(ctx, incident, graph=graph)

        if scenario.human_approves is not None and awaiting_human(graph, incident.id):
            if scenario.before_approval is not None:
                scenario.before_approval(world)
            final = resume_with_human(
                graph,
                incident.id,
                approved=scenario.human_approves,
                responder="evaluation",
                note="scenario-driven approval",
                ctx=ctx,
            )
    except Exception as exc:  # noqa: BLE001 - a crash is a result, not an abort
        observed.error = _brief(exc)
        observed.latency_ms = (time.perf_counter() - started) * 1000.0
        _capture_world(sim, observed)
        return observed

    observed.latency_ms = (time.perf_counter() - started) * 1000.0
    _capture_state(final, observed, suspended=awaiting_human(graph, incident.id))

    if capabilities.corpus_doc_ids:
        observed.knowledge_outside_corpus = sorted(
            {doc for doc in observed.knowledge_docs if doc not in capabilities.corpus_doc_ids}
        )

    if vision_provider is not None:
        observed.vlm_called = vision_provider.called
        observed.vlm_frames = list(getattr(vision_provider, "frames_seen", []))

    _capture_world(sim, observed)
    return observed


def _run_review(
    scenario: Scenario,
    world: ScenarioWorld,
    capabilities: Capabilities,
    observed: Observed,
) -> Observed:
    """The maintenance scenarios: a periodic review, not an incident.

    Maintenance is deliberately outside the incident graph, so evaluating it
    by injecting an incident would be evaluating the wrong thing.
    """
    from app.maintenance import run_maintenance_review

    started = time.perf_counter()
    try:
        review = run_maintenance_review(
            world.sim, factory=world.factory, settings=capabilities.settings
        )
    except Exception as exc:  # noqa: BLE001
        observed.error = _brief(exc)
        _capture_world(world.sim, observed)
        return observed

    observed.latency_ms = (time.perf_counter() - started) * 1000.0
    observed.maintenance_recommended = sorted(
        recommendation.drone_id for recommendation in review.recommendations
    )
    observed.maintenance_flagged = sorted(review.flagged)
    _capture_world(world.sim, observed)
    return observed


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def _capture_state(final, observed: Observed, *, suspended: bool = False) -> None:
    """Read the finished workflow state into the flat record."""
    observed.errors = list(final.get("errors") or [])
    observed.awaiting_human = suspended

    decision = final.get("decision")
    if decision is not None:
        observed.action = decision.action
        observed.decision_drone = decision.drone_id
        observed.decision_confidence = decision.confidence
        observed.requires_human = decision.requires_human
        observed.produced_by = decision.produced_by

    safety = final.get("safety_result")
    if safety is not None:
        observed.safety_verdict = safety.verdict
        observed.failed_checks = list(safety.failed_checks)

    tool = final.get("tool_result")
    if tool is not None:
        observed.tool_name = tool.tool_name
        observed.tool_status = tool.status
        observed.tool_arguments = dict(tool.arguments)
        observed.tool_error = tool.error
        # "Ran" means it reached the simulator and did something, not merely
        # that a ToolResult object exists — a refused call leaves one too.
        observed.tool_ran = tool.status not in ("REJECTED", "FAILED", "SKIPPED")

    resource = final.get("resource_analysis")
    if resource is not None:
        observed.recommended_drone = resource.recommended_drone
        observed.considered = [c.drone_id for c in resource.candidates]
        observed.viable_drones = [c.drone_id for c in resource.candidates if c.is_viable]
        observed.disqualified = {
            c.drone_id: c.disqualified_because
            for c in resource.candidates
            if c.disqualified_because
        }

    recovery = final.get("recovery_result")
    if recovery is not None:
        observed.recovery_status = recovery.status
        observed.resume_point = recovery.resume_point
        observed.replacement_drone = recovery.replacement_drone
        observed.progress_before = recovery.progress_before
        observed.progress_after = recovery.progress_after
        if recovery.recovery_seconds is not None:
            observed.recovery_time_ms = recovery.recovery_seconds * 1000.0

    observed.knowledge_docs = [doc.doc_id for doc in (final.get("rag_context") or [])]
    observed.memory_precedents = len(final.get("memory_context") or [])

    visual = final.get("visual_observation")
    if visual is not None:
        observed.visual_evidence_available = visual.available
        observed.visual_error = visual.error
        observed.visual_objects = list(visual.observed_objects)
        if observed.vlm_called is None:
            observed.vlm_called = True


def _capture_world(sim, observed: Observed) -> None:
    observed.mission_status = {m.id: m.status for m in sim.missions.values()}
    observed.mission_progress = {m.id: m.progress for m in sim.missions.values()}
    observed.mission_drone = {m.id: m.assigned_drone for m in sim.missions.values()}
    observed.drone_status = {d.id: d.status for d in sim.drones.values()}
