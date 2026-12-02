"""PHASE 6 — the tool layer's shared machinery.

Tools are thin adapters over simulator methods that already exist. They
validate their identifiers, call the domain operation, and return a structured
:class:`~app.graph.state.ToolResult`. They contain no reasoning and no
duplicated business logic — the simulator remains the authority on *how* state
may change.

The one thing this layer adds is a boundary:

    READ tools      no approval, no mutation, safe to call from anywhere
    MUTATING tools  require a spent-once Approval from the safety engine

``@mutating`` enforces the second half. A mutating tool called with no
approval, an approval for a different action, an approval whose arguments do
not match, or one that has already been used, raises
:class:`~app.safety.approval.ApprovalError` **before** touching the simulator.
The architecture diagram says tools may only run after safety approves; this is
what makes that true rather than aspirational.

Read tools are genuinely read-only. A test asserts the world snapshot is
unchanged after calling every one of them.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

from app.graph.state import ActionType, DecisionOutput, ToolResult
from app.safety.actions import TOOL_ARGUMENTS
from app.safety.approval import APPROVALS, Approval, ApprovalError, ApprovalRegistry
from app.simulator.simulator import DroneSimulator, SimulationError

logger = logging.getLogger(__name__)


class ToolError(RuntimeError):
    """A tool was called with arguments that do not refer to anything real."""


@dataclass
class ToolContext:
    """What a tool needs to do its job.

    ``persister`` is not used by the tools themselves: the ``StatePersister``
    attached to the simulator already writes drone and mission changes through
    as they happen, so a tool that called a repository directly would be
    duplicating a mechanism that exists. It is carried here for the graph node,
    which records the ``actions`` row.
    """

    sim: DroneSimulator
    persister: Optional[object] = None
    registry: ApprovalRegistry = APPROVALS


def mutating(action: ActionType) -> Callable:
    """Mark a tool as state-changing and require authorisation for it.

    The decorated function must accept ``approval`` as a keyword argument. The
    approval is checked against this exact action and the tool's own arguments
    (everything except ``ctx`` and ``approval``), and spent, before the body
    runs.
    """

    def decorator(function: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
        @functools.wraps(function)
        def wrapper(
            ctx: ToolContext,
            *args: Any,
            approval: Optional[Approval] = None,
            **kwargs: Any,
        ) -> ToolResult:
            arguments = _call_arguments(action, args, kwargs)
            logger.info("tool: %s requested with %s", function.__name__, arguments)

            ctx.registry.consume(approval, action=action, arguments=arguments)

            logger.info("tool: executing %s", function.__name__)
            try:
                result = function(ctx, *args, **kwargs)
            except SimulationError as exc:
                # The simulator refused. That is a legitimate outcome, not a
                # crash: the safety engine validates what it can see, and the
                # simulator holds the transition table.
                logger.error("tool: %s refused by the simulator: %s", function.__name__, exc)
                return ToolResult(
                    tool_name=function.__name__,
                    arguments=arguments,
                    status="FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            logger.info("tool: %s completed (%s)", function.__name__, result.status)
            return result

        wrapper.aeromind_action = action  # type: ignore[attr-defined]
        wrapper.aeromind_mutating = True  # type: ignore[attr-defined]
        return wrapper

    return decorator


def read_only(function: Callable) -> Callable:
    """Mark a tool as read-only. Documentation that a test can assert on."""
    function.aeromind_mutating = False  # type: ignore[attr-defined]
    return function


def _call_arguments(action: ActionType, args: tuple, kwargs: dict) -> dict[str, Any]:
    """The tool's own arguments, named, excluding ``ctx``.

    The names and their order come from ``app.safety.actions.TOOL_ARGUMENTS``,
    the same definition the engine fingerprints. That shared source is what
    makes the approval check meaningful: both sides are describing the same
    call, so a mismatch means the call really did change.
    """
    names = TOOL_ARGUMENTS[action]
    arguments = dict(zip(names, args))
    arguments.update({k: v for k, v in kwargs.items() if k in names})
    return {k: v for k, v in arguments.items() if v is not None}


def success(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    message: str,
    updated_state: dict[str, Any],
) -> ToolResult:
    """Build the success shape every mutating tool returns."""
    return ToolResult(
        tool_name=tool_name,
        arguments=arguments,
        status="SUCCEEDED",
        result={"success": True, "message": message, "updated_state": updated_state},
    )


# ---------------------------------------------------------------------------
# Identifier validation
# ---------------------------------------------------------------------------


def require_drone(ctx: ToolContext, drone_id: Optional[str]):
    if not drone_id:
        raise ToolError("a drone id is required")
    if drone_id not in ctx.sim.drones:
        raise ToolError(f"no such drone: {drone_id}")
    return ctx.sim.get_drone(drone_id)


def require_mission(ctx: ToolContext, mission_id: Optional[str]):
    if not mission_id:
        raise ToolError("a mission id is required")
    if mission_id not in ctx.sim.missions:
        raise ToolError(f"no such mission: {mission_id}")
    return ctx.sim.get_mission(mission_id)


def require_site(ctx: ToolContext, site_id: Optional[str]):
    if not site_id:
        raise ToolError("a site id is required")
    if site_id not in ctx.sim.sites:
        raise ToolError(f"no such site: {site_id}")
    return ctx.sim.get_site(site_id)


# ---------------------------------------------------------------------------
# State snapshots for tool results
# ---------------------------------------------------------------------------


def drone_snapshot(ctx: ToolContext, drone_id: str) -> dict[str, Any]:
    drone = ctx.sim.get_drone(drone_id)
    return {
        "drone_id": drone.id,
        "status": drone.status.value,
        "battery": round(drone.battery, 1),
        "latitude": drone.coordinates.latitude,
        "longitude": drone.coordinates.longitude,
        "current_mission": drone.current_mission,
    }


def mission_snapshot(ctx: ToolContext, mission_id: str) -> dict[str, Any]:
    mission = ctx.sim.get_mission(mission_id)
    return {
        "mission_id": mission.id,
        "status": mission.status.value,
        "progress": round(mission.progress, 1),
        "remaining_work": round(mission.remaining_work, 1),
        "assigned_drone": mission.assigned_drone,
        "resume_point": mission.resume_point,
    }


# ---------------------------------------------------------------------------
# Dispatch: action -> tool
# ---------------------------------------------------------------------------


def execute_action(
    ctx: ToolContext,
    decision: DecisionOutput,
    *,
    approval: Optional[Approval],
) -> ToolResult:
    """Run the tool that corresponds to an approved action.

    The single doorway between a decision and the world. Actions that execute
    nothing return a ``SKIPPED`` result rather than a failure: choosing to do
    nothing is a valid outcome, and recording it keeps the audit trail honest.
    """
    from app.tools import drone_tools, mission_tools, security_tools

    action = decision.action

    if action in {ActionType.NO_ACTION, ActionType.ESCALATE_TO_HUMAN}:
        return ToolResult(
            tool_name="none",
            arguments=decision.tool_arguments(),
            status="SKIPPED",
            result={
                "success": True,
                "message": f"{action.value} requires no tool execution.",
                "updated_state": {},
            },
        )

    if action is ActionType.CONTINUE_MISSION:
        # Continuing is the absence of an intervention. It reads the mission
        # back so the run records what was continued, and changes nothing.
        return ToolResult(
            tool_name="continue_mission",
            arguments=decision.tool_arguments(),
            status="SKIPPED",
            result={
                "success": True,
                "message": "The mission continues unchanged.",
                "updated_state": (
                    mission_snapshot(ctx, decision.mission_id)
                    if decision.mission_id in ctx.sim.missions
                    else {}
                ),
            },
        )

    handlers: dict[ActionType, Callable[[], ToolResult]] = {
        ActionType.PAUSE_MISSION: lambda: mission_tools.pause_mission(
            ctx,
            decision.mission_id,
            decision.extra_arguments.get("checkpoint_label"),
            approval=approval,
        ),
        ActionType.RESUME_MISSION: lambda: mission_tools.resume_mission(
            ctx, decision.mission_id, decision.resume_point, approval=approval
        ),
        ActionType.REASSIGN_MISSION: lambda: mission_tools.reassign_mission(
            ctx, decision.mission_id, decision.drone_id, approval=approval
        ),
        ActionType.RETURN_TO_MAIN_DOCK: lambda: drone_tools.return_to_main_dock(
            ctx, decision.drone_id, approval=approval
        ),
        ActionType.RETURN_TO_SAFE_LOCATION: lambda: drone_tools.return_to_safe_location(
            ctx, decision.drone_id, decision.location_id, approval=approval
        ),
        ActionType.DISPATCH_DRONE: lambda: drone_tools.dispatch_drone(
            ctx,
            decision.drone_id,
            decision.extra_arguments.get("latitude"),
            decision.extra_arguments.get("longitude"),
            approval=approval,
        ),
        ActionType.SEND_SECURITY_ALERT: lambda: security_tools.send_security_alert(
            ctx,
            decision.extra_arguments.get("incident_id"),
            approval=approval,
        ),
    }

    handler = handlers.get(action)
    if handler is None:  # pragma: no cover - every ActionType is covered above
        raise ToolError(f"no tool is registered for {action.value}")

    try:
        return handler()
    except (ToolError, ApprovalError) as exc:
        logger.error("tool: %s rejected: %s", action.value, exc)
        return ToolResult(
            tool_name=action.value.lower(),
            arguments=decision.tool_arguments(),
            status="REJECTED",
            error=f"{type(exc).__name__}: {exc}",
        )
