"""PHASE 7 — turning "hand this mission over" into a sequence of safe steps.

A reassignment is one word and three operations. The mission has to stop with
its place saved, the work has to move to another drone, and that drone has to
pick up from the saved place rather than from the beginning. Phase 6's tool
layer deliberately refused to do that on its own::

    "What this tool deliberately does not do is create the conditions for its
     own success. [...] that three-step sequence is recovery orchestration and
     belongs to Phase 7."

This module is the other half of that sentence. It builds a :class:`RecoveryPlan`
— an ordered list of ordinary proposals — from live state, before anything has
moved. The graph then walks the plan one step at a time, and **every step goes
through the safety engine and the tool layer exactly like any other action**.
Recovery gets no private route to the simulator; what it gets is a sequence.

Three properties worth keeping in mind while reading:

* **Nothing here mutates.** Planning is a pure read of the simulator. A plan
  that cannot be built is a structured failure, not a half-moved mission.
* **No model is called.** Which drone replaces which, where the checkpoint
  goes, whether the deadline is at risk — all of it is arithmetic over state
  the Resource Agent already produced.
* **Selection is the Resource Agent's, not a second opinion.** This module
  reads ``ResourceAnalysis.candidates``, which arrive already scored and
  ranked by :func:`app.graph.nodes.score_candidate`. It never re-ranks on
  battery, and a drone the analysis disqualified is never chosen.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from app.config import Settings
from app.graph import facts
from app.graph.state import (
    ActionType,
    DecisionOutput,
    RecoveryEvent,
    RecoveryPlan,
    RecoveryResult,
    RecoveryStatus,
    RecoveryStep,
    ResourceAnalysis,
    ResourceCandidate,
)
from app.safety.engine import REASSIGNABLE_STATES
from app.simulator.models import Mission, MissionPriority
from app.simulator.simulator import DroneSimulator

logger = logging.getLogger(__name__)

# Priorities important enough that a failed recovery should reach a person
# rather than leaving the mission quietly interrupted. Deterministic business
# logic, per section 6 of the brief — priority influences recovery, and it
# does so in plain Python rather than through a new agent.
ESCALATING_PRIORITIES = (MissionPriority.HIGH, MissionPriority.CRITICAL)

PRODUCED_BY = "recovery-orchestrator"


@dataclass(frozen=True)
class Planning:
    """Either a plan, or the reason there is not one.

    Returning both in one object keeps the caller from having to distinguish
    "no plan because recovery was not needed" from "no plan because recovery
    is impossible" — the two have very different consequences.
    """

    plan: Optional[RecoveryPlan] = None
    failure: Optional[RecoveryResult] = None

    @property
    def ok(self) -> bool:
        return self.plan is not None


# ---------------------------------------------------------------------------
# Is orchestration needed at all?
# ---------------------------------------------------------------------------


def recovery_required(sim: DroneSimulator, decision: DecisionOutput) -> bool:
    """True when a reassignment cannot be carried out as a single action.

    The condition is deliberately the safety engine's own
    ``REASSIGNABLE_STATES``, imported rather than restated. A mission that is
    already PENDING, INTERRUPTED or RECOVERING can be handed over directly and
    Phase 6 does exactly that; a mission still being worked has to be stopped
    and checkpointed first, and *that* is what needs orchestrating.

    Tying the trigger to the engine's constant means the two cannot drift: if
    a state is ever added to the reassignable set, orchestration stops firing
    for it automatically, rather than continuing to stop a mission that did
    not need stopping.
    """
    if decision.action is not ActionType.REASSIGN_MISSION:
        return False
    if decision.mission_id is None or decision.mission_id not in sim.missions:
        return False
    return sim.get_mission(decision.mission_id).status not in REASSIGNABLE_STATES


# ---------------------------------------------------------------------------
# The pieces of a plan
# ---------------------------------------------------------------------------


def checkpoint_label_for(mission: Mission) -> str:
    """A deterministic label for the checkpoint this recovery saves.

    Derived from the mission id and its current progress, because those are
    real. The brief is explicit that no telemetry may be invented, so there is
    no zone or grid reference here that the mission model does not carry — a
    caller holding genuine operational shorthand (``ZONE_B_GRID_14``) passes
    it in instead.

    Progress is rounded to a whole percent so the label is stable: planning the
    same recovery twice produces the same label, which is what makes the whole
    sequence reproducible.
    """
    return f"{mission.id}-P{mission.progress:.0f}"


def select_replacement(
    analysis: Optional[ResourceAnalysis],
    *,
    preferred: Optional[str] = None,
    exclude: Iterable[str] = (),
) -> Optional[ResourceCandidate]:
    """The best *viable* candidate, from the Resource Agent's own ranking.

    Not "the drone with the most battery". ``candidates`` arrives sorted by
    viability and then by a suitability score that already folds in endurance,
    proximity, mission conflict and remaining margin — a drone at 95% that
    cannot carry the payload, is mid-mission, or could not finish the work and
    still reach a recovery site is disqualified outright and never reachable
    from here.

    ``preferred`` is the drone the decision layer named. It wins when it is
    still viable, because it is the choice that was reasoned about and
    reference-checked in Phase 5. It loses the moment it stops being viable —
    a named replacement is a proposal, not an override.
    """
    if analysis is None:
        return None

    blocked = set(exclude)
    viable = [c for c in analysis.candidates if c.is_viable and c.drone_id not in blocked]
    if not viable:
        return None

    if preferred is not None and preferred not in blocked:
        for candidate in viable:
            if candidate.drone_id == preferred:
                return candidate

    # Already ordered by (is_viable, suitability) upstream; max() rather than
    # [0] so this stays correct if an unsorted analysis is ever handed in.
    return max(viable, key=lambda c: c.suitability)


def deadline_at_risk(sim: DroneSimulator, mission: Mission) -> bool:
    """Whether the remaining work still fits before the deadline.

    Uses only fields the mission model already carries — ``deadline`` and
    ``remaining_minutes``. A mission with no deadline is never at risk, which
    is a statement about the data rather than about the flight.
    """
    if mission.deadline is None:
        return False
    minutes_left = (mission.deadline - sim.now).total_seconds() / 60.0
    return minutes_left < mission.remaining_minutes


def escalates_on_failure(priority: Optional[MissionPriority]) -> bool:
    """Whether a failed recovery on this mission should reach a person."""
    return priority in ESCALATING_PRIORITIES


# ---------------------------------------------------------------------------
# Building the plan
# ---------------------------------------------------------------------------


def safe_destination(
    sim: DroneSimulator,
    settings: Settings,
    drone_id: Optional[str],
) -> tuple[Optional[ActionType], Optional[str], str]:
    """Where the failed drone should go, using the existing calculations.

    Section 9 of the brief, and no new arithmetic to serve it:
    :func:`app.graph.facts.reachable_sites_for` is the list the resource agent
    and the safety engine already work from, ordered main dock first, then
    sites that can charge, then the rest — each one costed with
    ``Drone.can_reach`` and the configured reserve.

    Returns the action, its destination and a line of explanation. A drone with
    nowhere reachable returns ``(None, None, reason)``: there is no safe place
    to send it, and inventing one would be the single worst thing this system
    could do.
    """
    if drone_id is None or drone_id not in sim.drones:
        return None, None, "There is no failed drone to bring down."

    drone = sim.get_drone(drone_id)
    reachable = facts.reachable_sites_for(sim, settings, drone)
    if not reachable:
        return (
            None,
            None,
            f"{drone_id} cannot reach any usable landing site at {drone.battery:.0f}%.",
        )

    site, _ = reachable[0]
    if site.id == sim.main_dock.id:
        return (
            ActionType.RETURN_TO_MAIN_DOCK,
            site.id,
            f"{drone_id} can still reach the main dock.",
        )
    return (
        ActionType.RETURN_TO_SAFE_LOCATION,
        site.id,
        f"{drone_id} cannot reach the main dock; {site.id} is the nearest usable pad it can.",
    )


def _step(
    index: int,
    action: ActionType,
    purpose: str,
    origin: DecisionOutput,
    *,
    requires_human: bool = False,
    blocking: bool = True,
    **fields,
) -> RecoveryStep:
    """One step, expressed as an ordinary proposal.

    Confidence is inherited from the decision that triggered the recovery, so
    a hesitant handover stays hesitant all the way through and still trips the
    safety engine's confidence gate at every step. ``produced_by`` is stamped
    with the orchestrator rather than the agent: a trace should never imply
    that a model proposed a step that deterministic code assembled.
    """
    return RecoveryStep(
        index=index,
        action=action,
        purpose=purpose,
        blocking=blocking,
        decision=DecisionOutput(
            action=action,
            confidence=origin.confidence,
            reasoning=purpose,
            produced_by=PRODUCED_BY,
            requires_human=requires_human,
            **fields,
        ),
    )


def build_plan(
    sim: DroneSimulator,
    settings: Settings,
    *,
    decision: DecisionOutput,
    analysis: Optional[ResourceAnalysis],
    checkpoint_label: Optional[str] = None,
    exclude: Sequence[str] = (),
    attempt: int = 1,
) -> Planning:
    """Assemble the steps that move one mission to another drone.

    Reads state; changes nothing. The plan it returns is a proposal in three
    parts, and every part still has to pass the safety engine on its way to a
    tool — building the plan authorises nothing.
    """
    mission_id = decision.mission_id
    if mission_id is None or mission_id not in sim.missions:
        return Planning(
            failure=_failure(
                sim,
                mission=None,
                mission_id=mission_id,
                failed_drone=None,
                reason=f"Recovery needs a mission to recover; {mission_id!r} is not one.",
                attempt=attempt,
            )
        )

    mission = sim.get_mission(mission_id)
    failed_drone = mission.assigned_drone

    replacement = select_replacement(analysis, preferred=decision.drone_id, exclude=exclude)
    if replacement is None:
        tried = f" Already tried: {', '.join(exclude)}." if exclude else ""
        return Planning(
            failure=_failure(
                sim,
                mission=mission,
                mission_id=mission_id,
                failed_drone=failed_drone,
                reason=(
                    f"No viable replacement for {mission_id}: "
                    f"{_viability_summary(analysis)}.{tried}"
                ),
                attempt=attempt,
            )
        )

    label = checkpoint_label or mission.resume_point or checkpoint_label_for(mission)
    steps: list[RecoveryStep] = []

    # Step one exists only when the mission is still being worked. A mission
    # that is already interrupted has stopped and has its place saved, so
    # stopping it again would be a state change with nothing behind it.
    if mission.status not in REASSIGNABLE_STATES:
        steps.append(
            _step(
                len(steps),
                ActionType.PAUSE_MISSION,
                (
                    f"Stop {mission_id} at {mission.progress:.0f}% and save the checkpoint "
                    f"{label}, so the work can be picked up rather than repeated."
                ),
                decision,
                # Only the first step carries the human gate. An operator is
                # asked whether to recover the mission, not whether to perform
                # each mechanical step of a recovery they already approved.
                requires_human=decision.requires_human,
                mission_id=mission_id,
                extra_arguments={"checkpoint_label": label},
            )
        )
        label_after_pause = label
    else:
        label_after_pause = mission.resume_point or label

    steps.append(
        _step(
            len(steps),
            ActionType.REASSIGN_MISSION,
            (
                f"Hand {mission_id} to {replacement.drone_id}, which lands with "
                f"{replacement.battery_on_arrival:.0f}% after the transit and carries "
                f"the required payload."
            ),
            decision,
            requires_human=decision.requires_human and not steps,
            mission_id=mission_id,
            drone_id=replacement.drone_id,
        )
    )

    steps.append(
        _step(
            len(steps),
            ActionType.RESUME_MISSION,
            (
                f"Resume {mission_id} on {replacement.drone_id} from {label_after_pause}, "
                f"continuing at {mission.progress:.0f}% rather than restarting."
            ),
            decision,
            mission_id=mission_id,
            resume_point=label_after_pause,
        )
    )

    # Section 9: the aircraft that could not continue still has to come down.
    # It goes last because the mission handover is the part with a deadline on
    # it, and non-blocking because a drone with nowhere to land is a reason to
    # call a person rather than to unwind a handover that worked.
    landing_action, destination, landing_reason = safe_destination(sim, settings, failed_drone)
    if landing_action is not None:
        steps.append(
            _step(
                len(steps),
                landing_action,
                f"Bring {failed_drone} down: {landing_reason}",
                decision,
                blocking=False,
                drone_id=failed_drone,
                **(
                    {"location_id": destination}
                    if landing_action is ActionType.RETURN_TO_SAFE_LOCATION
                    else {}
                ),
            )
        )

    plan = RecoveryPlan(
        mission_id=mission_id,
        failed_drone=failed_drone,
        replacement_drone=replacement.drone_id,
        checkpoint_label=label_after_pause,
        resume_point=label_after_pause,
        priority=mission.priority,
        progress_at_failure=mission.progress,
        steps=steps,
        attempt=attempt,
        rejected_drones=list(exclude),
        stranded_reason="" if landing_action is not None else landing_reason,
    )
    plan.record(
        "RECOVERY_REQUIRED",
        sim.now,
        f"{mission_id} is {mission.status.value} on {failed_drone or 'no drone'} "
        f"at {mission.progress:.0f}%.",
    )
    plan.record(
        "REPLACEMENT_SELECTED",
        sim.now,
        f"{replacement.drone_id} chosen on suitability {replacement.suitability:.2f} "
        f"from {analysis.viable_count if analysis else 0} viable candidates.",
    )

    logger.info(
        "recovery: planned %d steps for %s (%s -> %s, checkpoint %s)",
        len(steps),
        mission_id,
        failed_drone,
        replacement.drone_id,
        label_after_pause,
    )
    return Planning(plan=plan)


def _viability_summary(analysis: Optional[ResourceAnalysis]) -> str:
    """Why no candidate got through, in the resource analysis's own words."""
    if analysis is None or not analysis.candidates:
        return "no other drone was considered"
    reasons = [
        f"{c.drone_id} ({c.disqualified_because})"
        for c in analysis.candidates
        if c.disqualified_because
    ]
    if not reasons:
        return f"{analysis.considered_count} considered, none viable"
    return "; ".join(reasons)


def _failure(
    sim: DroneSimulator,
    *,
    mission: Optional[Mission],
    mission_id: Optional[str],
    failed_drone: Optional[str],
    reason: str,
    attempt: int,
) -> RecoveryResult:
    """A recovery that could not be attempted, described rather than forced.

    Section 10 of the brief: do not force a reassignment. Nothing has moved at
    this point — the mission is exactly where the incident left it — and the
    result says why, which is the thing an operator needs.
    """
    priority = mission.priority if mission is not None else None
    result = RecoveryResult(
        mission_id=mission_id,
        outcome="RECOVERY_FAILED",
        status=RecoveryStatus.FAILED,
        failed_drone=failed_drone,
        priority=priority,
        progress_before=mission.progress if mission is not None else 0.0,
        progress_after=mission.progress if mission is not None else 0.0,
        remaining_work=mission.remaining_work if mission is not None else 0.0,
        resume_point=mission.resume_point if mission is not None else None,
        checkpoint_label=mission.resume_point if mission is not None else None,
        deadline_at_risk=deadline_at_risk(sim, mission) if mission is not None else False,
        reason=reason,
        attempts=attempt,
        requires_human=escalates_on_failure(priority),
    )
    result.timeline = [
        RecoveryEvent(
            name="RECOVERY_FAILED",
            at=sim.now,
            detail=reason,
        )
    ]
    logger.warning("recovery: cannot plan a recovery — %s", reason)
    return result
