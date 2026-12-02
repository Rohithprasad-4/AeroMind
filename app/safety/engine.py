"""PHASE 6 — the Safety Engine.

Ordinary Python. No LLM, no prompt, no model call anywhere in this package.
This is the component that makes the difference between "an LLM flying drones"
and "an LLM proposing actions that a deterministic system validates", and it
only means anything if it cannot be talked round.

    DecisionOutput  ->  SafetyEngine  ->  APPROVED / REJECTED / HUMAN_REQUIRED
                                          + the checks that produced it
                                          + a one-shot Approval, if approved

Three properties worth stating plainly:

**It reads state, it does not take the model's word for anything.** Every
figure comes from the simulator through :mod:`app.safety.checks`. The decision
says "send D2"; the engine looks D2 up.

**Its rejections are explainable.** A ``SafetyResult`` carries every check that
ran, its outcome and its arithmetic. Never just "unsafe" — the dashboard has to
show an operator why, and Phase 13 has to tell a correct rejection from a lucky
one.

**Approval is a capability, not a flag.** An ``APPROVED`` verdict mints an
:class:`~app.safety.approval.Approval` bound to that action and those exact
arguments, spent once. Tools refuse to run without one. See
:mod:`app.safety.approval`.

A human approval authorises an action; it does not suspend validation. With
``settings.safety_recheck_after_human_approval`` on (the default), the checks
run again after the operator answers, so state that changed while they were
deciding still blocks execution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from app.config import Settings, get_settings
from app.graph.state import (
    ActionType,
    DecisionOutput,
    HumanResponse,
    PerceptionOutput,
    SafetyCheck,
    SafetyResult,
    SafetyVerdict,
)
from app.safety import checks as C
from app.safety.actions import tool_arguments
from app.safety.approval import APPROVALS, Approval, ApprovalRegistry
from app.simulator.models import (
    Coordinates,
    Incident,
    IncidentSeverity,
    MissionStatus,
)
from app.simulator.simulator import DroneSimulator

logger = logging.getLogger(__name__)

# Actions that change nothing in the world and therefore need no tool run.
NON_EXECUTING_ACTIONS = {ActionType.ESCALATE_TO_HUMAN, ActionType.NO_ACTION}

# Actions significant enough that low confidence should reach a person. A
# CONTINUE_MISSION proposed with weak confidence is not worth waking anyone
# for; a handover or a recovery is.
OPERATIONALLY_SIGNIFICANT = {
    ActionType.RETURN_TO_MAIN_DOCK,
    ActionType.RETURN_TO_SAFE_LOCATION,
    ActionType.REASSIGN_MISSION,
    ActionType.RESUME_MISSION,
    ActionType.DISPATCH_DRONE,
    ActionType.SEND_SECURITY_ALERT,
}

# Mission states a reassignment can start from. PENDING means the mission has
# never flown; INTERRUPTED/RECOVERING means it stopped and can be picked up.
# Anything else would need the mission stopped first, which is the multi-step
# recovery orchestration that belongs to Phase 7.
REASSIGNABLE_STATES = (
    MissionStatus.PENDING,
    MissionStatus.INTERRUPTED,
    MissionStatus.RECOVERING,
)

RESUMABLE_STATES = (MissionStatus.INTERRUPTED, MissionStatus.RECOVERING)

# How much margin above the reserve counts as comfortable. Below it the action
# still passes, but an operator is told.
COMFORTABLE_MARGIN_PERCENT = 10.0


@dataclass
class Authorisation:
    """A verdict, plus the capability to act on it when it is APPROVED."""

    result: SafetyResult
    approval: Optional[Approval] = None

    @property
    def may_execute(self) -> bool:
        return self.result.approved and self.approval is not None


class SafetyEngine:
    """Deterministic authorisation for proposed actions."""

    def __init__(
        self,
        sim: DroneSimulator,
        settings: Optional[Settings] = None,
        *,
        registry: ApprovalRegistry = APPROVALS,
    ) -> None:
        self.sim = sim
        self.settings = settings or sim.settings or get_settings()
        self.registry = registry

    # -- public API ---------------------------------------------------------

    def evaluate(
        self,
        decision: DecisionOutput,
        *,
        incident: Optional[Incident] = None,
        perception: Optional[PerceptionOutput] = None,
        human: Optional[HumanResponse] = None,
    ) -> SafetyResult:
        """Rule on a proposal. Pure: mints nothing, changes nothing.

        ``human`` is the operator's answer when this proposal has already been
        round a human. Passing it changes how the verdict is reached, not
        whether the checks run.
        """
        logger.info(
            "safety: evaluating %s for %s (confidence %.2f)",
            decision.action.value,
            decision.drone_id or "-",
            decision.confidence,
        )

        run = self._checks_for(decision, incident=incident, perception=perception)
        warnings = self._warnings_for(decision, run)
        failed = [check for check in run if not check.passed]

        if failed:
            result = SafetyResult(
                verdict=SafetyVerdict.REJECTED,
                checks=run,
                warnings=warnings,
                reason=(
                    f"{decision.action.value} rejected: "
                    + "; ".join(f"{c.name} — {c.detail}" for c in failed)
                ),
            )
            logger.warning("safety: REJECTED %s (%s)", decision.action.value, result.failed_checks)
            return result

        verdict, reason = self._verdict_when_checks_pass(decision, human)
        result = SafetyResult(verdict=verdict, checks=run, warnings=warnings, reason=reason)
        logger.info(
            "safety: %s %s (%d checks passed, %d warnings)",
            verdict.value,
            decision.action.value,
            len(run),
            len(warnings),
        )
        return result

    def authorise(
        self,
        decision: DecisionOutput,
        *,
        incident: Optional[Incident] = None,
        perception: Optional[PerceptionOutput] = None,
        human: Optional[HumanResponse] = None,
    ) -> Authorisation:
        """Evaluate, and mint a one-shot approval when the answer is APPROVED.

        The only place an :class:`Approval` is created. Actions that execute
        nothing (``NO_ACTION``, ``ESCALATE_TO_HUMAN``) get no token, because
        there is nothing for one to authorise.
        """
        result = self.evaluate(
            decision, incident=incident, perception=perception, human=human
        )
        if not result.approved or decision.action in NON_EXECUTING_ACTIONS:
            return Authorisation(result=result)

        granted_by = "safety-engine"
        if human is not None and human.approved:
            granted_by = f"safety-engine+human:{human.responder}"

        # Bound to the arguments the TOOL will receive, from the single
        # definition in app.safety.actions — not to the decision's wider
        # payload, which carries fields no tool takes.
        approval = self.registry.issue(
            decision.action, tool_arguments(decision), granted_by=granted_by
        )
        return Authorisation(result=result, approval=approval)

    # -- verdict ------------------------------------------------------------

    def _verdict_when_checks_pass(
        self,
        decision: DecisionOutput,
        human: Optional[HumanResponse],
    ) -> tuple[SafetyVerdict, str]:
        """Every hard check passed. Does a person still need to see this?"""
        if human is not None:
            if not human.approved:
                return (
                    SafetyVerdict.REJECTED,
                    f"{human.responder} declined the proposed {decision.action.value}"
                    + (f": {human.note}" if human.note else "."),
                )
            # Approval authorises the action. The checks above have just been
            # re-run against current state, so this is not a bypass.
            return (
                SafetyVerdict.APPROVED,
                f"{human.responder} approved the proposed {decision.action.value}; "
                "all safety checks still pass against current state.",
            )

        if decision.action is ActionType.ESCALATE_TO_HUMAN:
            return (
                SafetyVerdict.HUMAN_REQUIRED,
                "The decision layer could not choose an action reliably and referred "
                "it to an operator.",
            )

        if decision.requires_human:
            return (
                SafetyVerdict.HUMAN_REQUIRED,
                f"The decision layer flagged this {decision.action.value} for human "
                "confirmation.",
            )

        threshold = self.settings.hitl_confidence_threshold
        if (
            decision.confidence < threshold
            and decision.action in OPERATIONALLY_SIGNIFICANT
        ):
            return (
                SafetyVerdict.HUMAN_REQUIRED,
                f"Confidence {decision.confidence:.2f} is below the {threshold:.2f} "
                f"threshold and {decision.action.value} is operationally significant.",
            )

        if (
            decision.action is ActionType.SEND_SECURITY_ALERT
            and self.settings.safety_require_human_for_security_alert
        ):
            return (
                SafetyVerdict.HUMAN_REQUIRED,
                "Policy requires human authorisation before raising a security alert: "
                "its consequences reach outside the fleet.",
            )

        if (
            decision.action is ActionType.DISPATCH_DRONE
            and self.settings.safety_require_human_for_dispatch
        ):
            return (
                SafetyVerdict.HUMAN_REQUIRED,
                "Policy requires human authorisation before dispatching an additional "
                "aircraft.",
            )

        return (
            SafetyVerdict.APPROVED,
            f"{decision.action.value} passes every applicable safety check.",
        )

    # -- which checks apply -------------------------------------------------

    def _checks_for(
        self,
        decision: DecisionOutput,
        *,
        incident: Optional[Incident],
        perception: Optional[PerceptionOutput],
    ) -> list[SafetyCheck]:
        """The check set for this action. A lookup, not a decision tree."""
        action = decision.action
        handler = {
            ActionType.CONTINUE_MISSION: self._continue_mission,
            ActionType.PAUSE_MISSION: self._pause_mission,
            ActionType.RETURN_TO_MAIN_DOCK: self._return_to_main_dock,
            ActionType.RETURN_TO_SAFE_LOCATION: self._return_to_safe_location,
            ActionType.REASSIGN_MISSION: self._reassign_mission,
            ActionType.RESUME_MISSION: self._resume_mission,
            ActionType.DISPATCH_DRONE: self._dispatch_drone,
            ActionType.SEND_SECURITY_ALERT: self._send_security_alert,
        }.get(action)

        if handler is None:
            # ESCALATE_TO_HUMAN and NO_ACTION move nothing and need no
            # validation. Section 8 of the brief says as much.
            return [
                C.ok(
                    "no_physical_action",
                    f"{action.value} executes no tool and changes no state",
                )
            ]

        return handler(decision, incident=incident, perception=perception)

    # -- per-action check sets ---------------------------------------------

    def _continue_mission(self, decision, *, incident, perception) -> list[SafetyCheck]:
        run = [C.drone_exists(self.sim, decision.drone_id)]
        if not run[-1].passed:
            return run
        run.append(C.drone_is_operational(self.sim, decision.drone_id))
        run.append(C.mission_exists(self.sim, decision.mission_id))
        if run[-1].passed:
            run.append(C.mission_is_being_worked(self.sim, decision.mission_id))
        run.append(self._no_critical_blocker(incident, perception))
        return run

    def _pause_mission(self, decision, *, incident, perception) -> list[SafetyCheck]:
        run = [C.required_argument("mission_id", decision.mission_id)]
        run.append(C.mission_exists(self.sim, decision.mission_id))
        if run[-1].passed:
            run.append(C.mission_is_being_worked(self.sim, decision.mission_id))
        return run

    def _return_to_main_dock(self, decision, *, incident, perception) -> list[SafetyCheck]:
        dock_id = self.sim.main_dock.id
        return self._return_to(decision.drone_id, dock_id)

    def _return_to_safe_location(self, decision, *, incident, perception) -> list[SafetyCheck]:
        run = [C.required_argument("location_id", decision.location_id)]
        if not run[-1].passed:
            return run
        return run + self._return_to(decision.drone_id, decision.location_id)

    def _return_to(self, drone_id: Optional[str], site_id: str) -> list[SafetyCheck]:
        """Shared by both return actions: the difference is only which site."""
        run = [C.drone_exists(self.sim, drone_id)]
        if not run[-1].passed:
            return run
        run.append(C.drone_is_operational(self.sim, drone_id))

        run.append(C.site_exists(self.sim, site_id))
        if not run[-1].passed:
            return run
        run.append(C.site_is_usable(self.sim, site_id))
        run.append(C.site_is_reachable(self.sim, self.settings, drone_id, site_id))
        return run

    def _reassign_mission(self, decision, *, incident, perception) -> list[SafetyCheck]:
        run = [C.required_argument("mission_id", decision.mission_id)]
        run.append(C.mission_exists(self.sim, decision.mission_id))
        if not run[-1].passed:
            return run

        run.append(
            C.mission_in_status(
                self.sim, decision.mission_id, REASSIGNABLE_STATES, name="mission_is_reassignable"
            )
        )
        mission = self.sim.get_mission(decision.mission_id)
        if mission.status in RESUMABLE_STATES:
            # Handing over work already in progress means resuming it. Without
            # a checkpoint that would restart the mission from zero, which the
            # simulator refuses and an operator would never want.
            run.append(C.mission_has_checkpoint(self.sim, decision.mission_id))

        replacement = decision.drone_id
        run.append(C.drone_exists(self.sim, replacement))
        if not run[-1].passed:
            return run

        run.append(C.drone_is_assignable(self.sim, replacement))
        run.append(C.drone_is_operational(self.sim, replacement))
        run.append(
            C.drone_has_capabilities(self.sim, replacement, mission.required_capabilities)
        )
        run.append(C.battery_floor(self.settings, self.sim.get_drone(replacement)))
        run.append(C.can_finish_and_recover(self.sim, self.settings, replacement, mission))
        run.append(C.no_resource_conflict(self.sim, replacement, decision.mission_id))
        return run

    def _resume_mission(self, decision, *, incident, perception) -> list[SafetyCheck]:
        run = [C.required_argument("mission_id", decision.mission_id)]
        run.append(C.mission_exists(self.sim, decision.mission_id))
        if not run[-1].passed:
            return run

        run.append(
            C.mission_in_status(
                self.sim, decision.mission_id, RESUMABLE_STATES, name="mission_is_resumable"
            )
        )
        run.append(C.mission_has_checkpoint(self.sim, decision.mission_id))
        run.append(
            C.resume_point_matches(self.sim, decision.mission_id, decision.resume_point)
        )

        mission = self.sim.get_mission(decision.mission_id)
        holder = mission.assigned_drone
        run.append(C.drone_exists(self.sim, holder))
        if not run[-1].passed:
            return run
        run.append(C.mission_is_assigned_to(self.sim, decision.mission_id, holder))
        run.append(C.drone_is_operational(self.sim, holder))
        run.append(C.can_finish_and_recover(self.sim, self.settings, holder, mission))
        return run

    def _dispatch_drone(self, decision, *, incident, perception) -> list[SafetyCheck]:
        run = [C.drone_exists(self.sim, decision.drone_id)]
        if not run[-1].passed:
            return run

        run.append(C.drone_is_assignable(self.sim, decision.drone_id))
        run.append(C.drone_is_operational(self.sim, decision.drone_id))
        run.append(C.battery_floor(self.settings, self.sim.get_drone(decision.drone_id)))
        run.append(C.no_resource_conflict(self.sim, decision.drone_id, None))

        destination = self._dispatch_destination(decision, incident)
        if destination is None:
            run.append(
                C.fail(
                    "destination_is_reachable",
                    "no destination is available for the dispatch: the incident has no "
                    "coordinates and none were supplied",
                )
            )
            return run
        run.append(
            C.destination_is_reachable(
                self.sim, self.settings, decision.drone_id, destination, label="the incident"
            )
        )
        return run

    def _send_security_alert(self, decision, *, incident, perception) -> list[SafetyCheck]:
        incident_id = decision.extra_arguments.get("incident_id") or (
            incident.id if incident else None
        )
        run = [C.incident_exists(self.sim, incident_id)]
        run.append(
            C.ok(
                "no_physical_action",
                "raising an alert moves no aircraft and changes no drone state",
            )
        )
        return run

    # -- helpers ------------------------------------------------------------

    def _dispatch_destination(
        self, decision: DecisionOutput, incident: Optional[Incident]
    ) -> Optional[Coordinates]:
        """Where a dispatched drone would be going, from state not the model."""
        latitude = decision.extra_arguments.get("latitude")
        longitude = decision.extra_arguments.get("longitude")
        if latitude is not None and longitude is not None:
            return Coordinates(latitude=float(latitude), longitude=float(longitude))
        if incident is not None and incident.coordinates is not None:
            return incident.coordinates
        if incident is not None and incident.drone_id in self.sim.drones:
            return self.sim.get_drone(incident.drone_id).coordinates
        return None

    def _no_critical_blocker(
        self,
        incident: Optional[Incident],
        perception: Optional[PerceptionOutput],
    ) -> SafetyCheck:
        """Continuing a mission through a critical incident is not allowed.

        Perception's assessment wins over the raw event when it exists: that is
        the whole reason the perception agent is there.
        """
        severity = perception.severity if perception else (
            incident.severity if incident else None
        )
        if severity is IncidentSeverity.CRITICAL:
            return C.fail(
                "no_critical_blocker",
                "the incident is assessed CRITICAL; the mission cannot simply continue",
            )
        return C.ok(
            "no_critical_blocker",
            f"incident severity is {severity.value if severity else 'unknown'}",
        )

    def _warnings_for(
        self, decision: DecisionOutput, run: list[SafetyCheck]
    ) -> list[str]:
        """Concerns that do not block, but that an operator should know.

        A warning is the difference between "this is fine" and "this is within
        the rules". Section 20 of the brief asks for them explicitly.
        """
        warnings: list[str] = []
        reserve = self.settings.battery_safety_reserve

        for check in run:
            if check.estimate is None or not check.passed:
                continue
            margin = check.estimate.battery_on_arrival - reserve
            if margin < COMFORTABLE_MARGIN_PERCENT:
                warnings.append(
                    f"{check.name}: only {margin:.1f}% above the {reserve:.0f}% reserve "
                    f"on arrival — within limits, but with little to spare"
                )

        if decision.action is ActionType.RETURN_TO_SAFE_LOCATION and decision.location_id:
            site = self.sim.sites.get(decision.location_id)
            if site is not None and not site.has_charging:
                warnings.append(
                    f"{site.id} has no charging: the drone will need a ground crew to "
                    "recover it"
                )

        if decision.action is ActionType.REASSIGN_MISSION and decision.drone_id:
            drone = self.sim.drones.get(decision.drone_id)
            if drone is not None and drone.current_mission:
                warnings.append(
                    f"{drone.id} is being taken from {drone.current_mission}"
                )

        if decision.extra_arguments.get("save_checkpoint_first"):
            warnings.append(
                "the mission analysis asked for a checkpoint before this action; "
                "saving it is Phase 7's recovery orchestration, not this execution"
            )

        return warnings
