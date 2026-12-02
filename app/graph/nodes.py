"""PHASES 3-5 — LangGraph nodes.

A node is a thin adapter: read the keys you need, call something, return one
key. All four nodes now have two implementations behind that adapter, and pick
between them on one condition:

    ctx.llm is None   ->  deterministic_perception/mission/resource/decision
    ctx.llm is set    ->  PerceptionAgent/MissionAgent/ResourceAgent (Phase 4)
                          DecisionAgent                              (Phase 5)

Both produce the same contract; ``produced_by`` records which ran. Deterministic
mode is a supported mode, not a degraded one — it is how the test suite and the
offline demos work, and how the system behaves with no API key configured.

**A configured LLM that fails is a different matter.** It does not silently
become the deterministic path: the error goes into ``state["errors"]``, the
branch's key stays ``None``, and the decision node escalates to a human. An
analysis that quietly substitutes itself for a failed agent is exactly the kind
of output that makes an autonomous system untrustworthy. The opt-in
``settings.llm_fallback_to_deterministic`` relaxes this, and stamps the result
``produced_by="deterministic-fallback"`` so it still cannot be mistaken for
agent reasoning.

**The decision node still only proposes.** Phase 5 changed who writes the
proposal, not what happens to it: nothing in this module executes an action.
The safety engine and the tool layer arrive in Phase 6, and until then a
``DecisionOutput`` is a recommendation and nothing more.

What did NOT change in Phases 4-5: **the arithmetic**. :func:`score_candidate`,
the feasibility checks and the site selection are deterministic Python and stay
that way. Section 26 of the specification is explicit — LLMs interpret and
decide, deterministic code computes and constrains. The resource agent reasons
*about* these numbers; it never produces one.

The simulator reaches nodes through :class:`WorkflowContext` rather than
through the state, because a checkpointer has to serialise the state and a
live simulator is not serialisable.

**Parallel-branch discipline.** ``perception_node``, ``mission_node`` and
``resource_node`` run in the same superstep, so none of them may read another's
output. Each reads only ``state["incident"]`` and the simulator. If you ever
find yourself wanting ``state["perception"]`` inside ``mission_node``, the
branch has to be serialised instead — do that deliberately, not by accident.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Callable, Optional

from app import observability
from app.config import Settings
from app.graph import facts
from app.graph.state import (
    ActionType,
    AeroMindState,
    DecisionOutput,
    HumanResponse,
    MissionAnalysis,
    MissionOutlook,
    NodeTrace,
    PerceptionOutput,
    PastIncident,
    RecoveryResult,
    RecoveryStatus,
    RecoveryStep,
    ResourceAnalysis,
    ResourceCandidate,
    RetrievedDocument,
    VisualObservation,
    SafetyResult,
    SafetyVerdict,
    ToolResult,
)
from app.llm.provider import LLMError, LLMProvider

# The agent classes are imported inside the node factories rather than here.
# app.agents depends on app.graph.state for its output contracts, so a
# module-level import in this direction would close the loop
# app.graph -> app.agents -> app.graph. Deferring it keeps the dependency
# one-way: agents know about the state contract, the graph knows about agents
# only at the moment it needs one.
from app.simulator.models import (
    Drone,
    IncidentSeverity,
    IncidentType,
    LandingSite,
    Mission,
    MissionPriority,
    MissionStatus,
)
from app.simulator.simulator import WORKING_MISSION_STATES, DroneSimulator

logger = logging.getLogger(__name__)

# Recovery statuses that end a run. Named once, because the router and the
# recovery node both have to agree on when the cycle stops.
TERMINAL_RECOVERY = (RecoveryStatus.COMPLETED, RecoveryStatus.FAILED)


@dataclass
class WorkflowContext:
    """Everything the nodes need that is not state.

    ``persister`` is optional: the graph runs perfectly well without a
    database, which keeps the Phase 3 tests free of PostgreSQL. When one is
    supplied, the decision node records its proposal so that a run always
    leaves a trace someone can audit afterwards.

    ``llm`` is optional in the same way, and is the single switch between the
    deterministic analysis of Phase 3 and the agents of Phase 4. Leaving it
    ``None`` is why the whole test suite runs offline with no API key.


    ``execute_actions`` is advisory mode (Phase 6). With it off the workflow
    still analyses, decides and rules on safety, but routes every verdict to
    END instead of a tool — so a run produces a full recommendation and
    changes nothing. That is how the Phase 3-5 tests assert their own layer
    changes nothing now that an execution tail exists, and it is what the
    Phase 13 evaluation harness will want when scoring decisions in bulk
    against a world it does not wish to disturb.
    """

    sim: DroneSimulator
    persister: Optional[object] = None
    llm: Optional[LLMProvider] = None
    execute_actions: bool = True
    # Phase 8. Optional in the same way as ``llm`` and ``persister``: with no
    # retriever the graph has no knowledge node at all and behaves exactly as
    # it did in Phase 7, which is how the whole Phase 1-7 suite still runs
    # untouched.
    knowledge: Optional[object] = None
    # Phase 9. Optional in the same way: with no recall component the graph
    # has no memory node and behaves exactly as it did in Phase 8.
    memory: Optional[object] = None
    # Phase 10. Optional in the same way: with no analyst nothing is ever
    # looked at, and the workflow behaves exactly as it did in Phase 9.
    vision: Optional[object] = None
    # Phase 11. The fleet constraint: which drones have an open maintenance
    # recommendation and may not be given new work. Duck-typed like the rest,
    # and with none supplied the resource scoring behaves exactly as it did.
    maintenance: Optional[object] = None

    @property
    def settings(self) -> Settings:
        return self.sim.settings


NodeFn = Callable[[AeroMindState], dict]


def traced(name: str) -> Callable[[NodeFn], NodeFn]:
    """Time a node, record a trace entry, and contain its failures.

    A node that raises would abort the whole run. Instead the failure is
    recorded in ``errors`` and the branch returns nothing, which leaves its
    state key ``None``. The decision node then sees an incomplete picture and
    escalates to a human — which is the correct response to "one of the three
    analyses did not come back", and a far better outcome than a stack trace
    and a drone still in the air.
    """

    def decorator(function: NodeFn) -> NodeFn:
        @wraps(function)
        def wrapper(state: AeroMindState) -> dict:
            started = time.perf_counter()
            try:
                update = function(state)
            except Exception as exc:  # noqa: BLE001 - deliberate containment
                elapsed = (time.perf_counter() - started) * 1000
                logger.exception("node %s failed", name)
                # Section 18: enough context to diagnose, and the exception is
                # still contained exactly as before — observability does not
                # get to change what a failed node returns.
                observability.event(
                    logger,
                    "node.failed",
                    level=logging.ERROR,
                    node=name,
                    status="failed",
                    duration_ms=round(elapsed, 2),
                    error=f"{type(exc).__name__}: {exc}",
                    error_type=type(exc).__name__,
                )
                return {
                    "errors": [f"{name}: {type(exc).__name__}: {exc}"],
                    "trace": [
                        NodeTrace(node=name, duration_ms=elapsed, ok=False, summary=str(exc))
                    ],
                }

            elapsed = (time.perf_counter() - started) * 1000
            _observe(name, state, update, elapsed)
            update.setdefault("trace", [])
            update["trace"] = [
                *update["trace"],
                NodeTrace(
                    node=name,
                    duration_ms=elapsed,
                    ok=True,
                    summary=_summarise(name, update),
                ),
            ]
            return update

        return wrapper

    return decorator


def _observe(name: str, state: AeroMindState, update: dict, elapsed_ms: float) -> None:
    """Emit the structured event for a completed node.

    The whole of sections 10-18 lands here. Every node already passes through
    ``traced``, and the wrapper holds both the state going in and the update
    coming out — which is exactly what RAG, memory, VLM, decision, safety,
    tool, recovery and HITL observability need described. Instrumenting here
    rather than inside each of those subsystems means Phase 13 does not edit
    the safety engine, the tool layer or any of the rest of them.

    Passive and total: it computes fields from objects that already exist,
    returns nothing, and swallows its own failures. If observability breaks,
    the incident still gets handled.
    """
    try:
        fields = observability.node_fields(name, state, update)
        observability.event(
            logger,
            "node.completed",
            level=observability.level_for(name, update, ok=True),
            node=name,
            duration_ms=round(elapsed_ms, 2),
            **fields,
        )
    except Exception:  # noqa: BLE001 - a log line is never worth a run
        logger.debug("could not emit the observability event for %s", name, exc_info=True)


def _summarise(name: str, update: dict) -> str:
    """A one-line description of what a node produced, for the trace."""
    if name == "perception_agent" and update.get("visual_observation") is not None:
        observation = update["visual_observation"]
        perception = update.get("perception")
        seen = (
            f"saw {len(observation.observed_objects)} objects @ {observation.confidence:.2f}"
            if observation.available
            else "no visual evidence"
        )
        if perception is not None:
            return f"{perception.incident_type.value} / {perception.severity.value} ({seen})"
        return seen
    if name == "memory_recall":
        found = update.get("memory_context") or []
        recurrence = update.get("memory_recurrence")
        flag = " (recurring)" if recurrence is not None and recurrence.is_recurring else ""
        return f"{len(found)} precedents{flag}" if found else f"no precedent{flag}"
    if name == "knowledge_base":
        found = update.get("rag_context") or []
        sources = sorted({d.source for d in found})
        return f"{len(found)} passages from {', '.join(sources)}" if found else "no procedure found"
    if "perception" in update and update["perception"]:
        p = update["perception"]
        return f"{p.incident_type.value} / {p.severity.value} @ {p.confidence:.2f}"
    if "mission_analysis" in update and update["mission_analysis"]:
        m = update["mission_analysis"]
        return f"{m.outlook.value}, {m.remaining_work:.0f}% remaining"
    if "resource_analysis" in update and update["resource_analysis"]:
        r = update["resource_analysis"]
        return f"{r.viable_count}/{r.considered_count} viable, pick={r.recommended_drone}"
    if "decision" in update and update["decision"]:
        d = update["decision"]
        return f"{d.action.value} @ {d.confidence:.2f}"
    if "safety_result" in update and update["safety_result"]:
        sr = update["safety_result"]
        failed = f" failed={sr.failed_checks}" if sr.failed_checks else ""
        return f"{sr.verdict.value} ({len(sr.checks)} checks){failed}"
    if "tool_result" in update and update["tool_result"]:
        tr = update["tool_result"]
        return f"{tr.tool_name} -> {tr.status}"
    if "human_response" in update and update["human_response"]:
        hr = update["human_response"]
        return f"{hr.responder} {'approved' if hr.approved else 'rejected'}"
    return name


# ---------------------------------------------------------------------------
# Shared deterministic helpers
#
# These stay as they are when the agents become LLM-backed. They are the
# "deterministic code" half of section 26.
# ---------------------------------------------------------------------------


def mission_for(ctx: WorkflowContext, mission_id: Optional[str]) -> Optional[Mission]:
    return ctx.sim.get_mission(mission_id) if mission_id else None


def reachable_sites(ctx: WorkflowContext, drone: Drone) -> list[tuple[LandingSite, float]]:
    """Every usable site this drone can reach with reserve intact.

    Ordered by the battery_sop: the main dock first when it is reachable, then
    sites with charging (the drone can recover itself), then the rest, nearest
    first within each group.

    The implementation moved to :mod:`app.graph.facts` in Phase 4 so the agents
    can build the same list for a prompt without importing this module. The
    signature is kept for the callers that already use it.
    """
    return facts.reachable_sites_for(ctx.sim, ctx.settings, drone)


def can_reach_main_dock(ctx: WorkflowContext, drone: Drone) -> bool:
    return facts.dock_reachable(ctx.sim, ctx.settings, drone)


def score_candidate(
    ctx: WorkflowContext,
    candidate: Drone,
    mission: Optional[Mission],
    *,
    destination_override: Optional[object] = None,
) -> ResourceCandidate:
    """Assess one drone as a replacement, showing the arithmetic.

    Section 15 forbids "highest battery wins", so battery is one weighted
    factor out of four rather than the whole answer. Capability, availability
    and reachability are **hard gates** — a drone that fails any of them is
    disqualified outright, whatever its battery, because those are not
    trade-offs.

    Weights (they sum to 1, and they are arguable — which is the point of
    having them in one place):

    ===============  ======  ==================================================
    endurance         0.35   margin left after doing the work and recovering
    proximity         0.25   how quickly it can be on station
    conflict          0.25   is it already committed, and to what priority
    battery_headroom  0.15   raw charge, as a tiebreak only
    ===============  ======  ==================================================
    """
    settings = ctx.settings
    destination = destination_override
    if destination is None:
        checkpoint = mission.latest_checkpoint if mission else None
        destination = checkpoint.coordinates if checkpoint else (mission.target if mission else None)
    if destination is None:
        destination = ctx.sim.main_dock.coordinates

    estimate = candidate.estimate_trip(
        destination,
        percent_per_km=settings.battery_percent_per_km,
        reserve=settings.battery_safety_reserve,
    )

    required = mission.required_capabilities if mission else []
    has_capabilities = candidate.has_capabilities(required)
    available = candidate.is_assignable
    conflicting = candidate.current_mission

    # Can it do the remaining work AND still get home afterwards? This is the
    # question a naive "has enough battery to get there" check misses, and the
    # one that decides whether a handover actually helps.
    work_cost = 0.0
    if mission is not None:
        work_cost = mission.remaining_minutes * settings.battery_percent_per_minute_hover
    return_leg = destination.distance_km(ctx.sim.main_dock.coordinates)
    return_cost = return_leg * settings.battery_percent_per_km + ctx.sim.main_dock.approach_battery_cost
    after_everything = estimate.battery_on_arrival - work_cost - return_cost
    can_finish = after_everything >= settings.battery_safety_reserve

    # Phase 11, and first among the hard gates on purpose. An open
    # maintenance recommendation disqualifies a drone however healthy it looks
    # right now — that is the whole point of a reliability finding, and it is
    # a database row rather than a judgement. No model is consulted.
    grounded = (
        ctx.maintenance.grounded_reason(candidate.id) if ctx.maintenance is not None else None
    )

    disqualified: Optional[str] = None
    if grounded:
        disqualified = grounded
    elif not available:
        disqualified = f"not assignable (status={candidate.status.value})"
    elif not has_capabilities:
        missing = sorted(set(required) - set(candidate.capabilities))
        disqualified = f"missing capabilities: {[c.value for c in missing]}"
    elif not estimate.feasible:
        disqualified = f"cannot reach the work: {estimate.reason}"
    elif not can_finish:
        disqualified = (
            f"could reach it but not finish and recover "
            f"({after_everything:.1f}% would remain against a "
            f"{settings.battery_safety_reserve:.0f}% reserve)"
        )

    # --- factors -----------------------------------------------------------
    # Endurance: how much margin is left once the whole job is done, expressed
    # as a fraction of a full pack. Capped at 1 so an enormous reserve does not
    # dominate proximity.
    endurance = _clamp(after_everything / 100.0)

    # Proximity: 10 km is treated as "far" for this operating area.
    proximity = _clamp(1.0 - min(estimate.distance_km / 10.0, 1.0))

    battery_headroom = _clamp(candidate.battery / 100.0)

    # Conflict: free is best; committed to lower-priority work is a partial
    # penalty because it can be preempted; equal or higher priority is a heavy
    # penalty because taking it would just move the problem.
    conflict = 1.0
    if conflicting:
        other = ctx.sim.get_mission(conflicting)
        this_priority = mission.priority if mission else MissionPriority.NORMAL
        conflict = 0.4 if _priority_rank(other.priority) < _priority_rank(this_priority) else 0.0

    factors = {
        "endurance": endurance,
        "proximity": proximity,
        "conflict": conflict,
        "battery_headroom": battery_headroom,
    }
    suitability = (
        0.35 * endurance + 0.25 * proximity + 0.25 * conflict + 0.15 * battery_headroom
    )
    if disqualified:
        suitability = 0.0

    return ResourceCandidate(
        drone_id=candidate.id,
        battery=candidate.battery,
        distance_km=estimate.distance_km,
        can_reach=estimate.feasible,
        battery_on_arrival=estimate.battery_on_arrival,
        has_required_capabilities=has_capabilities,
        is_available=available,
        conflicting_mission=conflicting,
        can_finish_and_recover=can_finish,
        suitability=_clamp(suitability),
        suitability_factors=factors,
        disqualified_because=disqualified,
        feasibility_reason=estimate.reason,
    )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _priority_rank(priority: MissionPriority) -> int:
    return [
        MissionPriority.LOW,
        MissionPriority.NORMAL,
        MissionPriority.HIGH,
        MissionPriority.CRITICAL,
    ].index(priority)


def scored_candidates(ctx: WorkflowContext, incident) -> list[ResourceCandidate]:
    """Every other drone in the fleet, scored against this incident's mission.

    Deterministic, and the single source of candidate figures. Both the
    deterministic resource analysis and the Phase 4 agent use it, so the
    numbers a model is shown are exactly the numbers that get recorded.
    """
    mission = mission_for(ctx, incident.mission_id)
    others = [d for d in ctx.sim.drones.values() if d.id != incident.drone_id]
    candidates = [score_candidate(ctx, drone, mission) for drone in others]
    candidates.sort(key=lambda c: (c.is_viable, c.suitability), reverse=True)
    return candidates


def _run_agent(
    ctx: WorkflowContext,
    *,
    key: str,
    run: Callable[[], object],
    deterministic: Callable[[], dict],
) -> dict:
    """Run an LLM-backed agent, applying the failure policy.

    Default policy: let the error propagate. ``@traced`` records it into
    ``state["errors"]``, the branch's key stays ``None``, and the decision node
    escalates to a human. A failed agent must not produce something that reads
    like a real analysis — section 12 of the Phase 4 brief, and the reason
    there is no silent fallback here.

    ``settings.llm_fallback_to_deterministic`` opts out of that. The
    deterministic analysis then stands in, but is stamped
    ``produced_by="deterministic-fallback"`` and the error is still recorded,
    so the substitution is visible in the state, the trace and the logs.
    """
    try:
        return {key: run()}
    except LLMError as exc:
        if not ctx.settings.llm_fallback_to_deterministic:
            logger.error("agent for %s failed and no fallback is enabled: %s", key, exc)
            raise

        logger.warning("agent for %s failed, falling back to deterministic: %s", key, exc)
        update = deterministic()
        output = update.get(key)
        if output is not None:
            output.produced_by = "deterministic-fallback"
        update["errors"] = [f"{key}: {type(exc).__name__}: {exc} (deterministic fallback used)"]
        return update


# ---------------------------------------------------------------------------
# The parallel branch
# ---------------------------------------------------------------------------


def deterministic_perception(
    ctx: WorkflowContext,
    incident,
    observation: Optional[VisualObservation] = None,
) -> dict:
    """The Phase 3 logic, as a reusable state update.

    Used when no LLM is configured, and — only when
    ``settings.llm_fallback_to_deterministic`` is on — when a configured LLM
    fails. In that second case the output is stamped
    ``produced_by="deterministic-fallback"`` so it can never be mistaken for
    agent reasoning.

    Phase 10 adds ``observation``: when a frame was analysed, its findings are
    cited as evidence and a confident observation lifts the confidence of an
    incident that was only a visual cue to begin with. The arithmetic stays
    deterministic — the vision model contributes a *number it reported about
    its own certainty*, never a severity.
    """
    drone = ctx.sim.get_drone(incident.drone_id)
    severity = incident.severity
    confidence = incident.confidence
    evidence: list[str] = [
        f"Drone {drone.id} at {drone.battery:.1f}% battery, status {drone.status.value}.",
    ]

    # Phase 10. Cited as an observation, attributed to the frame, and never
    # allowed to set the severity on its own.
    if observation is not None and observation.found_anything:
        evidence.append(f"Visual ({Path(observation.frame_path or '?').name}): "
                        f"{observation.summarise()}")

    dock_reachable = can_reach_main_dock(ctx, drone)
    distance_to_dock = drone.coordinates.distance_km(ctx.sim.main_dock.coordinates)
    evidence.append(
        f"Main dock is {distance_to_dock:.2f} km away and "
        f"{'reachable' if dock_reachable else 'NOT reachable'} with reserve intact."
    )

    if incident.type is IncidentType.LOW_BATTERY:
        # The revision that matters: reachability, not the percentage.
        if not dock_reachable:
            severity = IncidentSeverity.CRITICAL
            evidence.append(
                "Escalated to CRITICAL: the drone cannot reach the dock, "
                "regardless of what the battery percentage suggests."
            )
        elif drone.battery <= ctx.settings.battery_critical_threshold:
            severity = IncidentSeverity.CRITICAL
        confidence = 0.95

    elif incident.type in {IncidentType.DRONE_FAILURE, IncidentType.EQUIPMENT_DAMAGE}:
        subsystem = incident.evidence.get("subsystem") or incident.evidence.get("component")
        if subsystem:
            evidence.append(f"Reported subsystem: {subsystem}.")
        if incident.type is IncidentType.DRONE_FAILURE:
            severity = IncidentSeverity.CRITICAL
        confidence = 0.9

    elif incident.type is IncidentType.GPS_DEGRADED:
        fix = float(incident.evidence.get("fix_quality", drone.health.gps_fix_quality))
        evidence.append(f"GNSS fix quality {fix:.2f}.")
        severity = IncidentSeverity.CRITICAL if fix < 0.2 else IncidentSeverity.WARNING
        confidence = 0.88

    elif incident.type is IncidentType.COMMUNICATION_LOST:
        silent = float(incident.evidence.get("silent_seconds", 0))
        evidence.append(f"Link silent for {silent:.0f}s.")
        severity = (
            IncidentSeverity.CRITICAL if silent >= 30 else IncidentSeverity.WARNING
        )
        confidence = 0.9

    elif incident.type is IncidentType.OBSTACLE_DETECTED:
        distance_m = float(incident.evidence.get("distance_m", 99))
        evidence.append(f"Obstacle at {distance_m:.1f} m.")
        severity = IncidentSeverity.CRITICAL if distance_m < 8 else IncidentSeverity.WARNING
        confidence = 0.75

    elif incident.type is IncidentType.UNUSUAL_ACTIVITY:
        # The premise of the scenario: a raw motion cue is not trustworthy
        # enough to dispatch drones on. Without a look at the frame it stays
        # low-confidence; with one it rises only as far as the observation
        # itself was confident, and never past the point where a human is
        # still the right answer.
        if observation is None or not observation.available:
            evidence.append(
                "Visual cue only; no image interpretation available."
                + (f" ({observation.error})" if observation is not None else "")
            )
            confidence = min(confidence, 0.45)
        elif not observation.found_anything:
            evidence.append("The frame was analysed and showed nothing of note.")
            severity = IncidentSeverity.INFO
            confidence = 0.6
        else:
            confidence = min(0.8, max(confidence, observation.confidence))

    return {
        "perception": PerceptionOutput(
            incident_type=incident.type,
            severity=severity,
            severity_changed=severity is not incident.severity,
            confidence=confidence,
            evidence=evidence,
            requires_immediate_action=severity is IncidentSeverity.CRITICAL,
            reasoning=(
                f"{incident.type.value} on {drone.id}; assessed {severity.value} "
                f"({'revised from ' + incident.severity.value if severity is not incident.severity else 'unchanged'})."
            ),
        )
    }


def make_perception_node(ctx: WorkflowContext) -> NodeFn:
    """"What happened?"

    LLM-backed when a provider is configured, deterministic otherwise. Both
    paths return the same ``PerceptionOutput``; ``produced_by`` says which
    produced it.

    Phase 10 adds one step in front: when the incident is one a picture can
    speak to, the visual analyst looks at a frame first and the observation is
    handed to the agent as further evidence. Most incidents are not, and for
    those nothing at all happens — the gate is a set membership, so deciding
    not to look costs nothing.

    The observation is evidence, never a verdict. The agent weighs it against
    the telemetry and produces the severity; the vision model has no field in
    which to express one.
    """

    @traced("perception_agent")
    def perception_node(state: AeroMindState) -> dict:
        incident = state["incident"]
        observation = _look(ctx, incident)

        update: dict = {}
        if observation is not None:
            update["visual_observation"] = observation
            if not observation.available:
                # Working blind is worth recording. It does not stop the run:
                # the incident still has its telemetry.
                update["errors"] = [f"perception_agent: {observation.error}"]

        if ctx.llm is None:
            update.update(deterministic_perception(ctx, incident, observation))
            return update

        from app.agents.perception import PerceptionAgent  # deferred: see the note on imports

        update.update(
            _run_agent(
                ctx,
                key="perception",
                run=lambda: PerceptionAgent(ctx.llm).analyse(
                    facts.perception_facts(
                        ctx.sim, ctx.settings, incident, observation=observation
                    ),
                    raw_severity=incident.severity,
                    observation=observation,
                ),
                deterministic=lambda: deterministic_perception(ctx, incident, observation),
            )
        )
        return update

    return perception_node


def _look(ctx: WorkflowContext, incident) -> Optional[VisualObservation]:
    """Analyse this incident's frame, if one is worth analysing.

    Returns ``None`` for the majority of incidents — no analyst configured, or
    nothing a picture would add. A failure inside the analyst comes back as an
    unavailable observation rather than an exception, so this never becomes a
    reason the perception branch fails.
    """
    if ctx.vision is None:
        return None
    try:
        return ctx.vision.for_incident(incident)
    except Exception as exc:  # noqa: BLE001 - vision must never fail the branch
        logger.exception("visual analysis raised for %s", incident.id)
        return VisualObservation(available=False, error=f"{type(exc).__name__}: {exc}")


def deterministic_mission(ctx: WorkflowContext, incident) -> dict:
    """The Phase 3 logic, unchanged, as a reusable state update.

    Used when no LLM is configured, and — only when
    ``settings.llm_fallback_to_deterministic`` is on — when a configured LLM
    fails. In that second case the output is stamped
    ``produced_by="deterministic-fallback"`` so it can never be mistaken for
    agent reasoning.
    """
    mission = mission_for(ctx, incident.mission_id)

    if mission is None:
        return {
            "mission_analysis": MissionAnalysis(
                outlook=MissionOutlook.UNAFFECTED,
                confidence=1.0,
                reasoning="The drone is not carrying a mission; nothing to recover.",
            )
        }

    checkpoint = mission.latest_checkpoint
    working = mission.status in WORKING_MISSION_STATES
    progress_since_checkpoint = mission.progress - (checkpoint.progress if checkpoint else 0.0)

    if mission.status is MissionStatus.COMPLETED or mission.remaining_work <= 0:
        outlook = MissionOutlook.UNAFFECTED
    elif incident.severity is IncidentSeverity.CRITICAL:
        outlook = (
            MissionOutlook.ABANDON
            if mission.priority is MissionPriority.LOW
            else MissionOutlook.NEEDS_HANDOVER
        )
    elif incident.severity is IncidentSeverity.WARNING:
        outlook = MissionOutlook.RECOVERABLE
    else:
        outlook = MissionOutlook.UNAFFECTED

    return {
        "mission_analysis": MissionAnalysis(
            mission_id=mission.id,
            status=mission.status,
            priority=mission.priority,
            progress=mission.progress,
            remaining_work=mission.remaining_work,
            remaining_minutes=mission.remaining_minutes,
            outlook=outlook,
            resume_checkpoint=mission.resume_point,
            # Work done since the last checkpoint is work that would be
            # lost. That, not "is there any checkpoint", is the question.
            checkpoint_needed=working and progress_since_checkpoint > 0,
            deadline_at_risk=mission.is_overdue,
            confidence=1.0,
            reasoning=(
                f"{mission.id} is {mission.status.value} at {mission.progress:.0f}% "
                f"({mission.priority.value} priority); outlook {outlook.value}."
            ),
        )
    }


def make_mission_node(ctx: WorkflowContext) -> NodeFn:
    """"What does this mean for the mission?"

    Reads the incident and the mission record — never the perception output,
    because the two run in the same superstep.
    """

    @traced("mission_agent")
    def mission_node(state: AeroMindState) -> dict:
        incident = state["incident"]
        if ctx.llm is None:
            return deterministic_mission(ctx, incident)

        from app.agents.mission import MissionAgent  # deferred: see the note on imports

        return _run_agent(
            ctx,
            key="mission_analysis",
            run=lambda: MissionAgent(ctx.llm).analyse(
                facts.mission_facts(ctx.sim, ctx.settings, incident)
            ),
            deterministic=lambda: deterministic_mission(ctx, incident),
        )

    return mission_node


def deterministic_resource(ctx: WorkflowContext, incident) -> dict:
    """The Phase 3 logic, unchanged, as a reusable state update.

    Used when no LLM is configured, and — only when
    ``settings.llm_fallback_to_deterministic`` is on — when a configured LLM
    fails. In that second case the output is stamped
    ``produced_by="deterministic-fallback"`` so it can never be mistaken for
    agent reasoning.
    """
    candidates = scored_candidates(ctx, incident)

    viable = [c for c in candidates if c.is_viable]
    recommended = viable[0].drone_id if viable else None

    if recommended:
        best = viable[0]
        reasoning = (
            f"{recommended} scores {best.suitability:.2f} "
            f"({best.distance_km:.2f} km away, {best.battery:.0f}% battery, "
            f"{best.battery_on_arrival:.0f}% on arrival). "
            f"{len(viable)} of {len(candidates)} drones are viable."
        )
    else:
        reasons = {c.drone_id: c.disqualified_because for c in candidates}
        reasoning = f"No viable replacement. Disqualifications: {reasons}"

    return {
        "resource_analysis": ResourceAnalysis(
            candidates=candidates,
            recommended_drone=recommended,
            viable_count=len(viable),
            considered_count=len(candidates),
            confidence=0.9 if recommended else 1.0,
            reasoning=reasoning,
        )
    }


def make_resource_node(ctx: WorkflowContext) -> NodeFn:
    """"Which drone can help?"

    The candidate figures are computed deterministically either way; when a
    provider is configured the agent chooses between them and explains why.
    """

    @traced("resource_agent")
    def resource_node(state: AeroMindState) -> dict:
        incident = state["incident"]
        if ctx.llm is None:
            return deterministic_resource(ctx, incident)

        from app.agents.resource import ResourceAgent  # deferred: see the note on imports

        def call_agent() -> ResourceAnalysis:
            # Scored once, then handed to both the prompt and the result: the
            # agent must judge exactly the candidates that get recorded.
            candidates = scored_candidates(ctx, incident)
            return ResourceAgent(ctx.llm).analyse(
                facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
                candidates=candidates,
            )

        return _run_agent(
            ctx,
            key="resource_analysis",
            run=call_agent,
            deterministic=lambda: deterministic_resource(ctx, incident),
        )

    return resource_node


# ---------------------------------------------------------------------------
# The join
# ---------------------------------------------------------------------------


def deterministic_decision(
    ctx: WorkflowContext,
    incident,
    perception: PerceptionOutput,
    mission_analysis: MissionAnalysis,
    resource_analysis: ResourceAnalysis,
) -> DecisionOutput:
    """The Phase 3 policy, unchanged.

    Still the default when no LLM is configured, still the opt-in fallback when
    a configured one fails, and — from Phase 13 — the baseline the evaluation
    harness scores the agent against. A rule-based policy you can read is worth
    keeping around even once a model is doing the job.
    """
    drone = ctx.sim.get_drone(incident.drone_id)
    return _propose(ctx, incident, drone, perception, mission_analysis, resource_analysis)


def _finalise(
    ctx: WorkflowContext,
    decision: DecisionOutput,
    perception: PerceptionOutput,
    mission_analysis: MissionAnalysis,
    resource_analysis: ResourceAnalysis,
    *,
    agent_confidence: Optional[float] = None,
) -> DecisionOutput:
    """Settle the decision's confidence and its escalation flag.

    Applied to both paths, so a deterministic proposal and an agent proposal
    are held to the same standard.

    The evidence blend weights perception highest because severity drives most
    of the action space. When an agent produced the decision, its own
    confidence is folded in with ``min``: a decision is no more certain than
    either the evidence under it or the reasoner's conviction about it, and
    erring towards a human is the safe direction to err in.
    """
    evidence = _clamp(
        0.4 * perception.confidence
        + 0.3 * mission_analysis.confidence
        + 0.3 * resource_analysis.confidence
    )
    blended = evidence if agent_confidence is None else min(evidence, agent_confidence)
    decision.confidence = round(blended, 3)

    if decision.confidence < ctx.settings.hitl_confidence_threshold:
        decision.requires_human = True
        decision.reasoning += (
            f" Confidence {decision.confidence:.2f} is below the "
            f"{ctx.settings.hitl_confidence_threshold:.2f} threshold, so a human is required."
        )
    return decision


def _escalation(incident, mission_analysis: Optional[MissionAnalysis], reason: str) -> DecisionOutput:
    """A decision that defers to an operator, marked as the system's own.

    ``produced_by="system-escalation"`` matters: it is neither an agent's
    reasoning nor the deterministic policy's, and a trace should not imply
    either. Section 13 of the Phase 5 brief asks that a failed agent not
    silently fabricate a decision — this is the alternative, and "ask a human"
    is the one proposal that is always honest when nothing could be decided.
    """
    return DecisionOutput(
        action=ActionType.ESCALATE_TO_HUMAN,
        drone_id=incident.drone_id,
        mission_id=mission_analysis.mission_id if mission_analysis else None,
        requires_human=True,
        confidence=0.0,
        reasoning=reason,
        produced_by="system-escalation",
    )


def make_decision_node(ctx: WorkflowContext) -> NodeFn:
    """"What should we do?" — the join point.

    LLM-backed when a provider is configured (Phase 5), deterministic
    otherwise. Both paths produce the same ``DecisionOutput``, go through the
    same confidence blend, and are recorded the same way; ``produced_by`` says
    which ran.

    Two rules shape both:

    **Precedence.** ``emergency_procedures.md`` puts the mission last: people,
    property, aircraft, then mission. So when a drone is in trouble *and* its
    mission needs a replacement, the proposal is the aircraft's recovery, with
    the chosen replacement carried in ``extra_arguments["proposed_replacement"]``
    for the recovery node (Phase 7) to act on next. One action per decision
    keeps the safety engine's job tractable.

    **Escalation is a legitimate output.** Missing analysis, low confidence,
    nowhere safe to go, or a decision agent that failed outright all produce
    ``ESCALATE_TO_HUMAN`` rather than a guess.

    Nothing here executes anything. The proposal goes to the Phase 6 safety
    engine, and only an approved proposal ever reaches a tool.
    """

    @traced("decision_agent")
    def decision_node(state: AeroMindState) -> dict:
        perception = state.get("perception")
        mission_analysis = state.get("mission_analysis")
        resource_analysis = state.get("resource_analysis")

        # A branch that failed leaves its key None. Deciding on two thirds of
        # the picture is exactly the situation HITL exists for.
        missing = [
            name
            for name, value in (
                ("perception", perception),
                ("mission_analysis", mission_analysis),
                ("resource_analysis", resource_analysis),
            )
            if value is None
        ]
        incident = state["incident"]
        if missing:
            return {
                "decision": _escalation(
                    incident,
                    mission_analysis,
                    f"Incomplete analysis; missing {', '.join(missing)}.",
                )
            }

        if ctx.llm is None:
            decision = deterministic_decision(
                ctx, incident, perception, mission_analysis, resource_analysis
            )
            agent_confidence = None
        else:
            from app.agents.decision import DecisionAgent  # deferred: see the note on imports

            try:
                decision = DecisionAgent(ctx.llm).propose(
                    facts.decision_facts(
                        ctx.sim,
                        ctx.settings,
                        incident,
                        perception,
                        mission_analysis,
                        resource_analysis,
                        knowledge=_knowledge_context(state),
                        memory=_memory_context(state),
                        observation=state.get("visual_observation"),
                    ),
                    sim=ctx.sim,
                    incident=incident,
                    mission_analysis=mission_analysis,
                    resource_analysis=resource_analysis,
                )
            except LLMError as exc:
                return _decision_failed(
                    ctx, incident, exc, perception, mission_analysis, resource_analysis
                )
            agent_confidence = decision.confidence

        _finalise(
            ctx,
            decision,
            perception,
            mission_analysis,
            resource_analysis,
            agent_confidence=agent_confidence,
        )
        record_id = _record(ctx, incident, decision)
        return {"decision": decision, "decision_record_id": record_id}

    return decision_node


def _knowledge_context(state: AeroMindState):
    """The retrieved passages, as the context object the facts builder wants.

    The state carries a plain list because a checkpointer has to serialise it;
    this rebuilds the thin wrapper around it. Returns ``None`` when nothing was
    retrieved, so the facts payload simply has no knowledge block.
    """
    results: list[RetrievedDocument] = list(state.get("rag_context") or [])
    if not results:
        return None

    from app.rag.retriever import KnowledgeContext

    return KnowledgeContext(results=results, query="", considered=len(results))


def _memory_context(state: AeroMindState):
    """The retrieved precedents, as the context object the facts builder wants.

    The state carries plain models because a checkpointer has to serialise
    them; this rebuilds the thin wrapper. Returns ``None`` when there is
    neither a precedent nor a recurrence worth mentioning, so the facts
    payload simply has no history block.
    """
    results: list[PastIncident] = list(state.get("memory_context") or [])
    recurrence = state.get("memory_recurrence")
    if not results and (recurrence is None or not recurrence.occurrences):
        return None

    from app.memory.recall import MemoryContext

    return MemoryContext(
        results=results, recurrence=recurrence, considered=len(results)
    )


def _decision_failed(
    ctx: WorkflowContext,
    incident,
    exc: Exception,
    perception: PerceptionOutput,
    mission_analysis: MissionAnalysis,
    resource_analysis: ResourceAnalysis,
) -> dict:
    """What to do when the decision agent itself fails.

    Default: escalate. The error is recorded, the proposal is an explicit
    hand-off to an operator, and nothing is invented.

    With ``settings.llm_fallback_to_deterministic`` on, the Phase 3 policy
    stands in instead and is stamped ``produced_by="deterministic-fallback"``.
    Either way the failure is visible in ``state["errors"]`` and in the trace —
    there is no path here that hides it.
    """
    error = f"decision_agent: {type(exc).__name__}: {exc}"

    if ctx.settings.llm_fallback_to_deterministic:
        logger.warning("decision agent failed, falling back to deterministic: %s", exc)
        decision = deterministic_decision(
            ctx, incident, perception, mission_analysis, resource_analysis
        )
        decision.produced_by = "deterministic-fallback"
        _finalise(ctx, decision, perception, mission_analysis, resource_analysis)
        record_id = _record(ctx, incident, decision)
        return {
            "decision": decision,
            "decision_record_id": record_id,
            "errors": [f"{error} (deterministic fallback used)"],
        }

    logger.error("decision agent failed and no fallback is enabled: %s", exc)
    decision = _escalation(
        incident,
        mission_analysis,
        f"The decision agent failed ({type(exc).__name__}), so no action could be "
        "proposed. Referred to an operator.",
    )
    record_id = _record(ctx, incident, decision)
    return {"decision": decision, "decision_record_id": record_id, "errors": [error]}


def _propose(
    ctx: WorkflowContext,
    incident,
    drone: Drone,
    perception: PerceptionOutput,
    mission_analysis: MissionAnalysis,
    resource_analysis: ResourceAnalysis,
) -> DecisionOutput:
    """The deterministic policy. Phase 5 replaces this with a Gemini agent."""
    incident_type = perception.incident_type
    severity = perception.severity
    alternatives: list[str] = []

    # --- unusual activity: alert, do not act on a raw cue ------------------
    if incident_type is IncidentType.UNUSUAL_ACTIVITY:
        if perception.confidence >= ctx.settings.hitl_confidence_threshold:
            return DecisionOutput(
                action=ActionType.SEND_SECURITY_ALERT,
                drone_id=drone.id,
                mission_id=mission_analysis.mission_id,
                reasoning="Unusual activity assessed as credible; alerting the security workflow.",
                alternatives_considered=["ESCALATE_TO_HUMAN"],
            )
        return DecisionOutput(
            action=ActionType.ESCALATE_TO_HUMAN,
            drone_id=drone.id,
            requires_human=True,
            reasoning=(
                "Unusual activity reported from a visual cue with low confidence. "
                "Dispatching drones on this alone is not justified."
            ),
            alternatives_considered=["SEND_SECURITY_ALERT", "DISPATCH_DRONE"],
        )

    # --- comms loss: the SOP says clear airspace and get a human -----------
    if incident_type is IncidentType.COMMUNICATION_LOST:
        if severity is IncidentSeverity.CRITICAL:
            return DecisionOutput(
                action=ActionType.ESCALATE_TO_HUMAN,
                drone_id=drone.id,
                mission_id=mission_analysis.mission_id,
                requires_human=True,
                reasoning=(
                    "Link lost: the aircraft is uncommandable and assumed to be running its "
                    "lost-link return. No automated action can reach it, and sending a second "
                    "drone along the same route would make the airspace worse."
                ),
                alternatives_considered=["DISPATCH_DRONE", "REASSIGN_MISSION"],
            )
        return DecisionOutput(
            action=ActionType.CONTINUE_MISSION,
            drone_id=drone.id,
            mission_id=mission_analysis.mission_id,
            reasoning="Brief telemetry dropout; logged, no action required.",
        )

    # --- obstacle ----------------------------------------------------------
    if incident_type is IncidentType.OBSTACLE_DETECTED:
        if severity is IncidentSeverity.CRITICAL:
            return DecisionOutput(
                action=ActionType.PAUSE_MISSION,
                drone_id=drone.id,
                mission_id=mission_analysis.mission_id,
                reasoning="Obstacle inside the safety margin; hold position before replanning.",
                alternatives_considered=["RETURN_TO_MAIN_DOCK"],
            )
        return DecisionOutput(
            action=ActionType.CONTINUE_MISSION,
            drone_id=drone.id,
            mission_id=mission_analysis.mission_id,
            reasoning="Obstacle detected outside the safety margin; continue with avoidance.",
        )

    # --- GPS degradation ---------------------------------------------------
    if incident_type is IncidentType.GPS_DEGRADED and severity is not IncidentSeverity.CRITICAL:
        return DecisionOutput(
            action=ActionType.PAUSE_MISSION,
            drone_id=drone.id,
            mission_id=mission_analysis.mission_id,
            reasoning=(
                "Degraded fix: survey imagery captured now could not be georeferenced "
                "reliably and would have to be reflown. Hold and reacquire."
            ),
            alternatives_considered=["RETURN_TO_MAIN_DOCK", "CONTINUE_MISSION"],
        )

    # --- everything else that is serious: get the aircraft down safely -----
    if severity is IncidentSeverity.CRITICAL or incident_type is IncidentType.LOW_BATTERY:
        sites = reachable_sites(ctx, drone)
        replacement = resource_analysis.recommended_drone
        extra = {}

        # The mission agent ran in parallel with perception, so it reasoned
        # from the *raw* severity and may have called this merely RECOVERABLE.
        # The decision node is the join point and holds perception's revision,
        # so it reconciles the two here. This is the cross-cutting conclusion
        # the parallel branch structurally cannot reach on its own.
        needs_handover = mission_analysis.outlook is MissionOutlook.NEEDS_HANDOVER or (
            severity is IncidentSeverity.CRITICAL and mission_analysis.remaining_work > 0
        )
        if needs_handover and replacement:
            # Carried, not acted on. Phase 7's recovery node performs the
            # handover once the aircraft is safe.
            extra["proposed_replacement"] = replacement
            extra["resume_point"] = mission_analysis.resume_checkpoint
        if mission_analysis.checkpoint_needed:
            extra["save_checkpoint_first"] = True

        if not sites:
            return DecisionOutput(
                action=ActionType.ESCALATE_TO_HUMAN,
                drone_id=drone.id,
                mission_id=mission_analysis.mission_id,
                requires_human=True,
                extra_arguments=extra,
                reasoning=(
                    f"No usable site is reachable from {drone.battery:.1f}% battery. "
                    "There is no safe automatic action."
                ),
                alternatives_considered=["RETURN_TO_MAIN_DOCK", "RETURN_TO_SAFE_LOCATION"],
            )

        site, on_arrival = sites[0]
        alternatives = [f"{s.id} ({m:.0f}% on arrival)" for s, m in sites[1:]]
        is_dock = site.id == ctx.sim.main_dock.id
        return DecisionOutput(
            action=ActionType.RETURN_TO_MAIN_DOCK if is_dock else ActionType.RETURN_TO_SAFE_LOCATION,
            drone_id=drone.id,
            mission_id=mission_analysis.mission_id,
            location_id=site.id,
            resume_point=mission_analysis.resume_checkpoint,
            extra_arguments=extra,
            reasoning=(
                f"{site.id} is the preferred reachable site "
                f"({on_arrival:.1f}% on arrival"
                f"{', has charging' if site.has_charging else ', no charging on site'})."
                + (f" Replacement {extra['proposed_replacement']} proposed for the mission."
                   if "proposed_replacement" in extra else "")
            ),
            alternatives_considered=alternatives,
        )

    # --- nothing that warrants intervention --------------------------------
    return DecisionOutput(
        action=ActionType.CONTINUE_MISSION,
        drone_id=drone.id,
        mission_id=mission_analysis.mission_id,
        reasoning=f"{incident_type.value} at {severity.value}; no intervention warranted.",
    )


def _record(ctx: WorkflowContext, incident, decision: DecisionOutput) -> Optional[int]:
    """Persist the proposal, when a persister is attached.

    Best-effort by design: a database problem must not stop the workflow from
    getting an aircraft down. The failure is logged and recorded in the trace
    rather than raised.
    """
    if ctx.persister is None:
        return None
    try:
        return ctx.persister.record_decision(
            incident_id=incident.id,
            action=decision.action.value,
            arguments=decision.tool_arguments(),
            reason=decision.reasoning,
            confidence=decision.confidence,
            selected_drone=decision.drone_id,
            created_at=ctx.sim.now,
        )
    except Exception:  # noqa: BLE001 - persistence must not break recovery
        logger.exception("could not persist decision for %s", incident.id)
        return None


# ---------------------------------------------------------------------------
# PHASE 6 — safety, human approval, execution
#
# The decision node proposes. Everything below decides whether the proposal is
# allowed and, if so, carries it out. Nothing above this line can reach a tool.
# ---------------------------------------------------------------------------


def make_safety_node(ctx: WorkflowContext) -> NodeFn:
    """Deterministic authorisation. No model is called here, ever.

    Reads the proposal, checks it against live simulator state, and writes a
    ``SafetyResult`` carrying every check that ran. The verdict routes the
    graph: APPROVED to the tool, HUMAN_REQUIRED to an operator, REJECTED to a
    safe stop.

    It does **not** mint the approval token. That happens in the tool node, an
    instant before execution, so that state which changed in between — a drone
    that drained, a pad that went offline, an operator who took ten minutes to
    answer — still blocks the action.
    """

    @traced("safety_engine")
    def safety_node(state: AeroMindState) -> dict:
        from app.safety import SafetyEngine

        decision = state.get("decision")
        if decision is None:
            # Nothing to authorise. Not reachable through the normal graph,
            # but a node that assumes its input exists is a node that crashes
            # the first time something upstream changes.
            return {
                "safety_result": SafetyResult(
                    verdict=SafetyVerdict.REJECTED,
                    reason="No decision was produced, so there is nothing to authorise.",
                )
            }

        incident = state["incident"]

        # Phase 7: when a recovery plan is in flight, the thing being
        # authorised is the plan's current step, not the agent's original
        # proposal. The step is an ordinary DecisionOutput, so nothing below
        # this line knows the difference — and the agent's proposal is left
        # untouched in the state, because a trace should still show what was
        # actually proposed.
        step = active_recovery_step(state)
        if step is not None:
            result = SafetyEngine(ctx.sim, ctx.settings).evaluate(
                step.decision, incident=incident, perception=state.get("perception")
            )
            _record_safety(ctx, state.get("decision_record_id"), result)
            return {"safety_result": result}

        decision = _resolve_action_arguments(ctx, decision, incident)

        result = SafetyEngine(ctx.sim, ctx.settings).evaluate(
            decision, incident=incident, perception=state.get("perception")
        )
        _record_safety(ctx, state.get("decision_record_id"), result)
        return {"safety_result": result, "decision": decision}

    return safety_node


def make_human_approval_node(ctx: WorkflowContext) -> NodeFn:
    """The HITL pause.

    The graph is compiled with ``interrupt_before`` on this node, so a run that
    routes here stops and returns before the node body executes. An operator
    then writes a ``HumanResponse`` into the state and resumes, at which point
    this node runs and records what they said.

    A resume with no response at all is treated as a refusal. Silence is not
    consent when the question is whether to move an aircraft.
    """

    @traced("human_approval")
    def human_approval_node(state: AeroMindState) -> dict:
        response = state.get("human_response")
        if response is None:
            logger.warning("human approval resumed with no response; treating as declined")
            return {
                "human_response": HumanResponse(
                    approved=False,
                    responder="system",
                    note="Resumed without an operator response; treated as declined.",
                )
            }

        logger.info(
            "human approval: %s %s",
            response.responder,
            "approved" if response.approved else "declined",
        )
        return {"human_response": response}

    return human_approval_node


def make_tool_node(ctx: WorkflowContext) -> NodeFn:
    """The only place an action is carried out.

    Re-authorises immediately before executing, which is what makes the
    re-check meaningful: the safety node may have run a moment ago or ten
    minutes ago on the other side of a human approval, and the world does not
    hold still for either.

    A human's approval is passed into that re-authorisation rather than
    replacing it — section 17 of the Phase 6 brief. If the checks no longer
    pass, the action does not run however recently a person said yes.
    """

    @traced("tool_executor")
    def tool_node(state: AeroMindState) -> dict:
        from app.safety import SafetyEngine
        from app.tools import ToolContext, execute_action

        step = active_recovery_step(state)
        decision = step.decision if step is not None else state["decision"]
        incident = state["incident"]
        human = state.get("human_response")

        engine = SafetyEngine(ctx.sim, ctx.settings)
        authorisation = engine.authorise(
            decision,
            incident=incident,
            perception=state.get("perception"),
            human=human,
        )

        if not authorisation.result.approved:
            # The world moved between proposal and execution.
            logger.warning(
                "tool: execution blocked at the final check (%s)",
                authorisation.result.failed_checks or authorisation.result.verdict.value,
            )
            _record_safety(ctx, state.get("decision_record_id"), authorisation.result)
            return {
                "safety_result": authorisation.result,
                "tool_result": ToolResult(
                    tool_name="none",
                    arguments=decision.tool_arguments(),
                    status="BLOCKED",
                    error=authorisation.result.reason,
                ),
                "errors": [f"tool_executor: blocked at the final safety check"],
            }

        tool_result = execute_action(
            ToolContext(sim=ctx.sim, persister=ctx.persister),
            decision,
            approval=authorisation.approval,
        )
        _record_action(ctx, state.get("decision_record_id"), tool_result)

        update: dict = {"tool_result": tool_result, "safety_result": authorisation.result}
        if tool_result.error:
            update["errors"] = [f"tool_executor: {tool_result.error}"]
        return update

    return tool_node


# ---------------------------------------------------------------------------
# Phase 9 — incident memory
# ---------------------------------------------------------------------------


def make_memory_node(ctx: WorkflowContext) -> NodeFn:
    """Retrieve precedents: has something like this happened before?

    Runs in the analysis branch beside the three agents and the knowledge
    node. It reads only ``state["incident"]`` and the memory table, like its
    siblings, and writes two keys of its own.

    A data retrieval, not an agent. No model is called here, the lookup is an
    indexed query on incident type and drone id, and the most it can do is
    return rows — there is no write path from this node to the simulator, to a
    tool, or to anything else.

    A database that is unreachable leaves ``memory_context`` empty and records
    a note. The decision agent then reasons from current state and procedure,
    which it is perfectly able to do.
    """

    @traced("memory_recall")
    def memory_node(state: AeroMindState) -> dict:
        if ctx.memory is None:  # pragma: no cover - the node is not added then
            return {}

        context = ctx.memory.for_incident(state["incident"])

        update: dict = {
            "memory_context": context.results,
            "memory_recurrence": context.recurrence,
        }
        if not context.available:
            update["errors"] = [f"memory_recall: {context.note}"]
        return update

    return memory_node


# ---------------------------------------------------------------------------
# Phase 8 — operational knowledge
# ---------------------------------------------------------------------------


def make_knowledge_node(ctx: WorkflowContext) -> NodeFn:
    """Retrieve the procedures that bear on this incident.

    Runs in the analysis branch, in the same superstep as the three agents. It
    reads only ``state["incident"]`` and the simulator, like its siblings, and
    writes one key — which is what keeps the branch parallel-safe.

    In the branch rather than after it for two reasons. The query is built
    from the incident and live mission state, which are available at the
    start; and retrieval then overlaps with the three analyses instead of
    adding its latency to the chain ahead of the decision.

    Retrieval failing is not the run failing. An unreachable index leaves
    ``rag_context`` empty and records a note: the decision agent then reasons
    from structured state alone, which it is perfectly able to do.
    """

    @traced("knowledge_base")
    def knowledge_node(state: AeroMindState) -> dict:
        if ctx.knowledge is None:  # pragma: no cover - the node is not added then
            return {}

        context = ctx.knowledge.for_incident(ctx.sim, state["incident"])

        update: dict = {"rag_context": context.results}
        if not context.available:
            update["errors"] = [f"knowledge_base: {context.note}"]
        return update

    return knowledge_node


# ---------------------------------------------------------------------------
# Phase 7 — recovery
# ---------------------------------------------------------------------------


def active_recovery_step(state: AeroMindState) -> Optional[RecoveryStep]:
    """The recovery step currently being authorised, if a plan is in flight.

    The one piece of Phase 7 that Phase 6's nodes had to learn about. It is a
    lookup rather than a branch: when it returns None — which is every run that
    is not a recovery — the safety and tool nodes behave exactly as they did.
    """
    plan = state.get("recovery_plan")
    return plan.active_step if plan is not None else None


def make_recovery_planner_node(ctx: WorkflowContext) -> NodeFn:
    """Turn a handover proposal into a sequence, before anything moves.

    Sits between the decision and the safety engine, and does nothing at all
    unless the decision is a reassignment that cannot be carried out as one
    action. When it does fire it writes a plan; it does not write a decision,
    so the agent's proposal stays in the state exactly as proposed.

    Planning is a pure read. If no viable replacement exists the plan is not
    built at all and the run ends with a structured failure — section 10's
    "do not force reassignment", enforced by there being nothing to force.
    """

    @traced("recovery_planner")
    def recovery_planner_node(state: AeroMindState) -> dict:
        from app.recovery import build_plan, recovery_required
        from app.recovery.orchestrator import snapshot

        decision = state.get("decision")
        if decision is None or not recovery_required(ctx.sim, decision):
            return {}

        planning = build_plan(
            ctx.sim,
            ctx.settings,
            decision=decision,
            analysis=state.get("resource_analysis"),
        )

        if not planning.ok:
            failure = planning.failure
            assert failure is not None  # build_plan returns one or the other.
            _record_recovery(ctx, state, failure)
            return {
                "recovery_result": failure,
                "errors": [f"recovery_planner: {failure.reason}"],
            }

        plan = planning.plan
        assert plan is not None
        return {
            "recovery_plan": plan,
            "recovery_result": snapshot(ctx.sim, plan, RecoveryStatus.REQUIRED),
        }

    return recovery_planner_node


def make_recovery_node(ctx: WorkflowContext) -> NodeFn:
    """Advance the plan past the step that just ran.

    Runs after the tool node on every execution, and is a no-op when there is
    no plan — which is what keeps a single-action run exactly as Phase 6 left
    it. When there is a plan it either hands the next step back to the safety
    engine or closes the recovery with a structured result.

    It executes nothing itself. The loop it creates is bounded twice over: a
    plan is three steps, and a replacement may be swapped only
    ``recovery_max_attempts`` times.
    """

    @traced("recovery")
    def recovery_node(state: AeroMindState) -> dict:
        from app.recovery import after_tool
        from app.recovery.orchestrator import snapshot

        plan = state.get("recovery_plan")
        if plan is None:
            return {}

        executed = sum(1 for step in plan.steps if step.status != "PENDING")
        advance = after_tool(
            ctx.sim,
            ctx.settings,
            plan=plan,
            tool_result=state.get("tool_result"),
            safety_result=state.get("safety_result"),
            analysis=state.get("resource_analysis"),
            steps_executed=executed,
        )

        update: dict = {"recovery_plan": advance.plan}
        if not advance.finished:
            update["recovery_result"] = snapshot(
                ctx.sim, advance.plan, RecoveryStatus.IN_PROGRESS
            )
            return update

        result = advance.result
        assert result is not None  # finished implies a result.
        update["recovery_result"] = result
        _record_recovery(ctx, state, result)
        if result.status is RecoveryStatus.FAILED:
            update["errors"] = [f"recovery: {result.reason}"]
        return update

    return recovery_node


# -- routing ----------------------------------------------------------------


def make_route_after_decision(ctx: WorkflowContext) -> Callable[[AeroMindState], str]:
    """Plan a recovery first, or go straight to safety.

    A pure read of the simulator, like every router here. The condition is
    :func:`app.recovery.planner.recovery_required`, so a proposal that is not a
    handover — or is a handover the tool layer can already carry out — never
    touches a Phase 7 node, and a run that is not a recovery has the same
    nodes, the same edges and the same trace it had in Phase 6.
    """

    def route_after_decision(state: AeroMindState) -> str:
        from app.recovery import recovery_required

        decision = state.get("decision")
        if decision is None:
            return "safety"
        return "plan" if recovery_required(ctx.sim, decision) else "safety"

    return route_after_decision


def make_route_after_tool(ctx: WorkflowContext) -> Callable[[AeroMindState], str]:
    """Into recovery handling only when there is a plan to advance."""

    def route_after_tool(state: AeroMindState) -> str:
        return "recover" if state.get("recovery_plan") is not None else "end"

    return route_after_tool


def make_route_after_recovery(ctx: WorkflowContext) -> Callable[[AeroMindState], str]:
    """Back to the safety engine for the next step, or stop.

    The only cycle in the graph, and the only edge that can create one. It is
    taken exactly when a plan has a step left that has not been ruled on — so
    the number of times round is the number of steps in the plan, which was
    fixed before the first one ran.
    """

    def route_after_recovery(state: AeroMindState) -> str:
        if not ctx.execute_actions:
            return "end"
        plan = state.get("recovery_plan")
        if plan is None or plan.active_step is None:
            return "end"
        result = state.get("recovery_result")
        if result is not None and result.status in TERMINAL_RECOVERY:
            return "end"
        return "continue"

    return route_after_recovery


def make_route_after_safety(ctx: WorkflowContext) -> Callable[[AeroMindState], str]:
    """APPROVED executes, HUMAN_REQUIRED asks, REJECTED stops.

    In advisory mode (``ctx.execute_actions`` off) every verdict routes to END.
    The safety ruling is still produced and recorded — the run just stops
    before anything acts on it.
    """

    def route_after_safety(state: AeroMindState) -> str:
        result = state.get("safety_result")
        if result is None or not ctx.execute_actions:
            return "end"
        if result.verdict is SafetyVerdict.APPROVED:
            return "execute"
        if result.verdict is SafetyVerdict.HUMAN_REQUIRED:
            return "human"
        return "end"

    return route_after_safety


def make_route_after_human(ctx: WorkflowContext) -> Callable[[AeroMindState], str]:
    """A yes executes; a no, or no answer, ends the run without acting."""

    def route_after_human(state: AeroMindState) -> str:
        if not ctx.execute_actions:
            return "end"
        response = state.get("human_response")
        return "execute" if response is not None and response.approved else "end"

    return route_after_human


# -- persistence helpers ----------------------------------------------------


def _record_safety(
    ctx: WorkflowContext,
    decision_record_id: Optional[int],
    result: SafetyResult,
) -> None:
    """Write the verdict onto the decision row it ruled on.

    Best-effort, like every other write from the graph: a database problem
    must not stop an aircraft being recovered.
    """
    if ctx.persister is None or decision_record_id is None:
        return
    try:
        ctx.persister.record_safety(
            decision_record_id,
            verdict=result.verdict.value,
            checks={
                "checks": [c.model_dump(mode="json") for c in result.checks],
                "warnings": result.warnings,
                "reason": result.reason,
            },
        )
    except Exception:  # noqa: BLE001 - persistence must not break execution
        logger.exception("could not persist the safety verdict")


def _record_action(
    ctx: WorkflowContext,
    decision_record_id: Optional[int],
    tool_result: ToolResult,
) -> None:
    """Record the execution against the decision that authorised it."""
    if ctx.persister is None or decision_record_id is None:
        return
    try:
        ctx.persister.record_action(
            decision_id=decision_record_id,
            tool_name=tool_result.tool_name,
            arguments=tool_result.arguments,
            status=tool_result.status,
            result=tool_result.result,
            created_at=ctx.sim.now,
        )
    except Exception:  # noqa: BLE001 - persistence must not break execution
        logger.exception("could not persist the tool result")


def _record_recovery(
    ctx: WorkflowContext,
    state: AeroMindState,
    result: RecoveryResult,
) -> None:
    """Write the recovery to the history table Phase 2 built for it.

    ``recovery_history`` has carried these columns since Phase 2 and has been
    unwritten until now. Best-effort like every other write from the graph: a
    database that is down must not stop a mission being recovered.
    """
    if ctx.persister is None:
        return
    incident = state.get("incident")
    try:
        ctx.persister.record_recovery(
            incident_id=incident.id if incident is not None else None,
            mission_id=result.mission_id,
            failed_drone=result.failed_drone,
            replacement_drone=result.replacement_drone,
            resume_point=result.resume_point,
            outcome=result.outcome,
            recovery_seconds=result.recovery_seconds,
            created_at=ctx.sim.now,
        )
    except Exception:  # noqa: BLE001 - persistence must not break recovery
        logger.exception("could not persist the recovery result")


def _resolve_action_arguments(
    ctx: WorkflowContext,
    decision: DecisionOutput,
    incident,
) -> DecisionOutput:
    """Fill in the arguments an action needs, from state, deterministically.

    Two actions take an argument the decision contract does not carry: a
    dispatch needs coordinates, and a security alert needs an incident id. A
    model must never supply either — a dispatch to invented coordinates or an
    alert about an invented incident are both worse than no action at all.

    This runs **before** the safety engine fingerprints the call, so the
    approval and the tool agree on exactly what is being authorised. Resolving
    it later would mean the engine validated one thing and the tool ran
    another, which is precisely what the fingerprint exists to catch.
    """
    extra = dict(decision.extra_arguments)

    if decision.action is ActionType.DISPATCH_DRONE and not {
        "latitude",
        "longitude",
    } <= extra.keys():
        coordinates = incident.coordinates
        if coordinates is None and incident.drone_id in ctx.sim.drones:
            coordinates = ctx.sim.get_drone(incident.drone_id).coordinates
        if coordinates is not None:
            extra["latitude"] = coordinates.latitude
            extra["longitude"] = coordinates.longitude

    if decision.action is ActionType.SEND_SECURITY_ALERT and "incident_id" not in extra:
        extra["incident_id"] = incident.id

    if extra == decision.extra_arguments:
        return decision

    enriched = decision.model_copy(deep=True)
    enriched.extra_arguments = extra
    return enriched



# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def build_nodes(ctx: WorkflowContext) -> dict[str, NodeFn]:
    """Every node, bound to one context. Used by :mod:`app.graph.workflow`."""
    # Node names deliberately differ from the state keys they write:
    # LangGraph reserves state key names and refuses a node called
    # "perception" when "perception" is also a channel.
    nodes = {
        "perception_agent": make_perception_node(ctx),
        "mission_agent": make_mission_node(ctx),
        "resource_agent": make_resource_node(ctx),
        "decision_agent": make_decision_node(ctx),
        "recovery_planner": make_recovery_planner_node(ctx),
        "safety_engine": make_safety_node(ctx),
        "human_approval": make_human_approval_node(ctx),
        "tool_executor": make_tool_node(ctx),
        "recovery": make_recovery_node(ctx),
    }
    if ctx.knowledge is not None:
        nodes["knowledge_base"] = make_knowledge_node(ctx)
    if ctx.memory is not None:
        nodes["memory_recall"] = make_memory_node(ctx)
    return nodes
