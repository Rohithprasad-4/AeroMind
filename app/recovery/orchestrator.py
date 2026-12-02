"""PHASE 7 — walking a recovery plan, one authorised step at a time.

The graph runs ``safety -> tool`` for a single proposal. This module is what
turns that into a sequence without giving recovery a second way into the
simulator: after each tool result it decides whether the plan continues, needs
a different replacement, or is finished — and returns the next step as an
ordinary proposal for the *same* safety node to rule on.

Three things it will not do:

* **It never executes anything.** It reads a :class:`ToolResult` and returns a
  plan. Every mutation still happens in the tool node, behind an approval the
  safety engine minted moments earlier.
* **It never loops without a bound.** A plan is three steps at most, and a
  replacement that fails may be swapped ``recovery_max_attempts`` times. Both
  limits are checked here rather than trusted to the graph.
* **It never quietly forces progress.** A failed step ends the recovery with a
  reason attached; it does not skip ahead, retry the same drone, or leave the
  mission half-reassigned.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from app.config import Settings
from app.graph.state import (
    ActionType,
    RecoveryPlan,
    RecoveryResult,
    RecoveryStatus,
    ResourceAnalysis,
    SafetyResult,
    SafetyVerdict,
    ToolResult,
)
from app.recovery.planner import build_plan, deadline_at_risk, escalates_on_failure
from app.simulator.simulator import DroneSimulator

logger = logging.getLogger(__name__)

# The timeline name each step writes when it succeeds (section 13).
STEP_EVENTS = {
    ActionType.PAUSE_MISSION: "CHECKPOINT_SAVED",
    ActionType.REASSIGN_MISSION: "MISSION_REASSIGNED",
    ActionType.RESUME_MISSION: "MISSION_RESUMED",
    ActionType.RETURN_TO_MAIN_DOCK: "FAILED_DRONE_RECOVERED",
    ActionType.RETURN_TO_SAFE_LOCATION: "FAILED_DRONE_RECOVERED",
}

# A hard ceiling on steps executed under one recovery, independent of the plan
# and of the attempt limit. Belt and braces: if a future change ever made a
# plan able to grow itself, this is what still stops the graph cycling.
MAX_STEPS_EXECUTED = 12


@dataclass(frozen=True)
class Advance:
    """What happens after one recovery step has run.

    Exactly one of ``plan`` and ``result`` is meaningful at a time: a plan
    means "keep going, here is the next step", a result means "this recovery
    is over, here is how it ended". Both are returned so the node can write
    the plan alongside a terminal result for the trace.
    """

    plan: RecoveryPlan
    result: Optional[RecoveryResult] = None

    @property
    def finished(self) -> bool:
        return self.result is not None


def after_tool(
    sim: DroneSimulator,
    settings: Settings,
    *,
    plan: RecoveryPlan,
    tool_result: Optional[ToolResult],
    safety_result: Optional[SafetyResult],
    analysis: Optional[ResourceAnalysis] = None,
    steps_executed: int = 0,
) -> Advance:
    """Advance the plan past the step that just ran.

    Called by the recovery node with whatever the tool node left in the state.
    Returns a plan positioned on the next step, or a terminal
    :class:`RecoveryResult`.
    """
    step = plan.active_step
    if step is None:
        return Advance(plan=plan, result=_completed(sim, plan))

    plan = plan.model_copy(deep=True)
    step = plan.steps[plan.current]

    if safety_result is not None and safety_result.verdict is SafetyVerdict.APPROVED:
        plan.record("SAFETY_APPROVED", sim.now, f"{step.action.value}: {safety_result.reason}")

    succeeded = tool_result is not None and tool_result.status == "SUCCEEDED"

    if not succeeded:
        return _step_failed(
            sim,
            settings,
            plan=plan,
            step_index=plan.current,
            tool_result=tool_result,
            safety_result=safety_result,
            analysis=analysis,
        )

    step.status = "SUCCEEDED"
    step.detail = tool_result.result.get("message", "") if tool_result else ""
    plan.record(
        STEP_EVENTS.get(step.action, step.action.value),
        sim.now,
        step.detail or step.purpose,
    )
    plan.current += 1

    if plan.finished:
        return Advance(plan=plan, result=_completed(sim, plan))

    if steps_executed + 1 >= MAX_STEPS_EXECUTED:
        # Not reachable through any plan this module builds; here so that a
        # future change cannot turn the graph cycle into an open loop.
        return Advance(
            plan=plan,
            result=_failed(
                sim,
                plan,
                reason=(
                    f"Recovery stopped after {steps_executed + 1} steps, the ceiling "
                    "on one recovery. The mission is left where the last completed "
                    "step put it."
                ),
            ),
        )

    logger.info(
        "recovery: %s step %d/%d next (%s)",
        plan.mission_id,
        plan.current + 1,
        len(plan.steps),
        plan.steps[plan.current].action.value,
    )
    return Advance(plan=plan)


# ---------------------------------------------------------------------------
# Failure, and the one case worth retrying
# ---------------------------------------------------------------------------


def _step_failed(
    sim: DroneSimulator,
    settings: Settings,
    *,
    plan: RecoveryPlan,
    step_index: int,
    tool_result: Optional[ToolResult],
    safety_result: Optional[SafetyResult],
    analysis: Optional[ResourceAnalysis],
) -> Advance:
    """A step did not happen. Decide between another replacement and stopping."""
    step = plan.steps[step_index]
    detail = _why(tool_result, safety_result)
    step.status = tool_result.status if tool_result is not None else "NOT_RUN"
    step.detail = detail
    plan.record(f"{step.action.value}_FAILED", sim.now, detail)

    if not step.blocking:
        # The mission is already recovered; this step was the aircraft's own
        # return. Record it, flag it for a person, and let the plan finish
        # rather than reporting a failed recovery that in fact succeeded.
        plan.current += 1
        logger.warning("recovery: %s could not be brought down — %s", step.decision.drone_id, detail)
        if plan.finished:
            result = _completed(sim, plan)
            result.requires_human = True
            result.reason = (
                f"{result.reason} {step.decision.drone_id} could not be brought "
                f"down and needs an operator: {detail}"
            )
            return Advance(plan=plan, result=result)
        return Advance(plan=plan)

    retryable = (
        step.action is ActionType.REASSIGN_MISSION
        and plan.replacement_drone is not None
        and plan.attempt < max(1, settings.recovery_max_attempts)
    )
    if not retryable:
        return Advance(plan=plan, result=_failed(sim, plan, reason=detail))

    # The chosen replacement did not work out. Try the next viable candidate
    # rather than the same one again, and only up to the configured limit.
    exclude = [*plan.rejected_drones, plan.replacement_drone]
    planning = build_plan(
        sim,
        settings,
        decision=step.decision,
        analysis=analysis,
        checkpoint_label=plan.checkpoint_label,
        exclude=exclude,
        attempt=plan.attempt + 1,
    )
    if not planning.ok:
        failure = planning.failure
        assert failure is not None  # Planning guarantees one or the other.
        failure.failed_drone = plan.failed_drone
        failure.attempts = plan.attempt + 1
        failure.steps = plan.steps
        failure.timeline = plan.timeline
        failure.reason = f"{detail} {failure.reason}"
        return Advance(plan=plan, result=failure)

    next_plan = planning.plan
    assert next_plan is not None
    next_plan.timeline = [*plan.timeline, *next_plan.timeline]
    next_plan.steps = [*_spent(plan), *next_plan.steps]
    next_plan.current = len(_spent(plan))
    logger.warning(
        "recovery: %s refused as a replacement (%s); attempt %d with %s",
        plan.replacement_drone,
        detail,
        next_plan.attempt,
        next_plan.replacement_drone,
    )
    return Advance(plan=next_plan)


def _spent(plan: RecoveryPlan) -> list:
    """The steps already carried out, kept so the record stays complete."""
    return [step for step in plan.steps if step.status == "SUCCEEDED"]


def _why(tool_result: Optional[ToolResult], safety_result: Optional[SafetyResult]) -> str:
    """One line explaining why a step did not happen, from the real ruling."""
    if tool_result is not None and tool_result.error:
        return tool_result.error
    if safety_result is not None and not safety_result.approved:
        return safety_result.reason
    if tool_result is None:
        return "The step never reached a tool."
    return f"{tool_result.tool_name} returned {tool_result.status}."


# ---------------------------------------------------------------------------
# Terminal results
# ---------------------------------------------------------------------------


def _completed(sim: DroneSimulator, plan: RecoveryPlan) -> RecoveryResult:
    """Every step ran. Report against live state, not against the plan.

    The progress figures are read back out of the simulator rather than copied
    from the plan, because the assertion this result is making — that the work
    carried on from the checkpoint instead of restarting — is only worth
    anything if it is measured on the mission itself.
    """
    mission = sim.get_mission(plan.mission_id)
    result = RecoveryResult(
        mission_id=plan.mission_id,
        outcome="HANDOVER",
        status=RecoveryStatus.COMPLETED,
        failed_drone=plan.failed_drone,
        replacement_drone=mission.assigned_drone or plan.replacement_drone,
        checkpoint_label=plan.checkpoint_label,
        resume_point=mission.resume_point,
        priority=mission.priority,
        progress_before=plan.progress_at_failure,
        progress_after=mission.progress,
        remaining_work=mission.remaining_work,
        deadline_at_risk=deadline_at_risk(sim, mission),
        reason=(
            f"{plan.mission_id} moved from {plan.failed_drone} to "
            f"{mission.assigned_drone} and resumed from {mission.resume_point} "
            f"at {mission.progress:.0f}%."
        ),
        attempts=plan.attempt,
        steps=plan.steps,
        recovery_seconds=_elapsed(plan),
    )
    if plan.stranded_reason:
        # No landing step could be planned at all. The mission is recovered;
        # the aircraft is not, and saying so is the whole point.
        result.requires_human = True
        result.reason = f"{result.reason} {plan.stranded_reason} An operator is needed."
    plan.record("RECOVERY_COMPLETED", sim.now, result.reason)
    result.timeline = plan.timeline
    logger.info("recovery: %s", result.reason)
    return result


def _failed(sim: DroneSimulator, plan: RecoveryPlan, *, reason: str) -> RecoveryResult:
    """A recovery that stopped part-way, described honestly.

    Whatever steps did complete stay completed — a checkpoint that was saved
    is still saved — and the result says which step stopped and why, so the
    mission is never silently left looking recovered.
    """
    mission = sim.get_mission(plan.mission_id) if plan.mission_id in sim.missions else None
    priority = mission.priority if mission is not None else plan.priority
    result = RecoveryResult(
        mission_id=plan.mission_id,
        outcome="RECOVERY_FAILED",
        status=RecoveryStatus.FAILED,
        failed_drone=plan.failed_drone,
        replacement_drone=mission.assigned_drone if mission is not None else None,
        checkpoint_label=plan.checkpoint_label,
        resume_point=mission.resume_point if mission is not None else plan.resume_point,
        priority=priority,
        progress_before=plan.progress_at_failure,
        progress_after=mission.progress if mission is not None else plan.progress_at_failure,
        remaining_work=mission.remaining_work if mission is not None else 0.0,
        deadline_at_risk=deadline_at_risk(sim, mission) if mission is not None else False,
        reason=reason,
        attempts=plan.attempt,
        requires_human=escalates_on_failure(priority),
        steps=plan.steps,
        recovery_seconds=_elapsed(plan),
    )
    plan.record("RECOVERY_FAILED", sim.now, reason)
    result.timeline = plan.timeline
    logger.warning("recovery: %s failed — %s", plan.mission_id, reason)
    return result


def snapshot(sim: DroneSimulator, plan: RecoveryPlan, status: RecoveryStatus) -> RecoveryResult:
    """A non-terminal result, so a run in flight can still be inspected.

    Written by the planner (``REQUIRED``) and after each step that is not the
    last (``IN_PROGRESS``). It matters most in advisory mode, where the plan is
    built and nothing is executed: the result is then the full statement of
    what a recovery *would* have done.
    """
    mission = sim.get_mission(plan.mission_id) if plan.mission_id in sim.missions else None
    return RecoveryResult(
        mission_id=plan.mission_id,
        outcome=status.value,
        status=status,
        failed_drone=plan.failed_drone,
        replacement_drone=plan.replacement_drone,
        checkpoint_label=plan.checkpoint_label,
        resume_point=mission.resume_point if mission is not None else plan.resume_point,
        priority=plan.priority,
        progress_before=plan.progress_at_failure,
        progress_after=mission.progress if mission is not None else plan.progress_at_failure,
        remaining_work=mission.remaining_work if mission is not None else 0.0,
        deadline_at_risk=deadline_at_risk(sim, mission) if mission is not None else False,
        reason=_plan_summary(plan),
        attempts=plan.attempt,
        steps=plan.steps,
        timeline=plan.timeline,
    )


def _plan_summary(plan: RecoveryPlan) -> str:
    done = sum(1 for step in plan.steps if step.status == "SUCCEEDED")
    return (
        f"{plan.mission_id}: {plan.failed_drone} -> {plan.replacement_drone} "
        f"from {plan.checkpoint_label} at {plan.progress_at_failure:.0f}%; "
        f"step {min(done + 1, len(plan.steps))} of {len(plan.steps)}."
    )


def _elapsed(plan: RecoveryPlan) -> Optional[float]:
    """Seconds between the first and last recorded event, on the world clock."""
    if len(plan.timeline) < 2:
        return None
    return (plan.timeline[-1].at - plan.timeline[0].at).total_seconds()
