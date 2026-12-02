"""PHASE 6 — controlled mission tools.

    READ      get_mission_state
    MUTATING  pause_mission, reassign_mission, resume_mission

``reassign_mission`` is the one worth reading. It maps onto two existing
simulator operations and picks between them on the mission's current state:

* a ``PENDING`` mission has never flown, so it is simply assigned;
* an ``INTERRUPTED`` or ``RECOVERING`` mission is handed over, which inherits
  the simulator's guard that a mission with no saved checkpoint cannot be
  transferred — because doing so would silently restart it from zero.

What this tool deliberately does **not** do is create the conditions for its
own success. It will not interrupt a running mission, save a checkpoint and
then hand it over: that three-step sequence is recovery orchestration and
belongs to Phase 7. Phase 6's safety engine rejects the reassignment with an
explanation instead, and Phase 7 will make the precondition true before
proposing it.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from app.graph.state import ActionType, ToolResult
from app.simulator.models import MissionStatus
from app.tools.base import (
    ToolContext,
    ToolError,
    drone_snapshot,
    mission_snapshot,
    mutating,
    read_only,
    require_drone,
    require_mission,
    success,
)

logger = logging.getLogger(__name__)

HANDOVER_STATES = {MissionStatus.INTERRUPTED, MissionStatus.RECOVERING}


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


@read_only
def get_mission_state(ctx: ToolContext, mission_id: str) -> dict[str, Any]:
    """Current state of one mission, including its checkpoints."""
    mission = require_mission(ctx, mission_id)
    return {
        **mission_snapshot(ctx, mission.id),
        "name": mission.name,
        "priority": mission.priority.value,
        "remaining_minutes": round(mission.remaining_minutes, 1),
        "required_capabilities": [c.value for c in mission.required_capabilities],
        "previous_drones": list(mission.previous_drones),
        "checkpoints": [
            {"label": c.label, "progress": round(c.progress, 1)} for c in mission.checkpoints
        ],
    }


# ---------------------------------------------------------------------------
# Mutating
# ---------------------------------------------------------------------------


@mutating(ActionType.PAUSE_MISSION)
def pause_mission(
    ctx: ToolContext,
    mission_id: str,
    checkpoint_label: Optional[str] = None,
) -> ToolResult:
    """Stop work on a mission, leaving it recoverable.

    ``checkpoint_label`` is optional and was added in Phase 7. Without one this
    behaves exactly as it did in Phase 6 — the mission's state changes and
    nothing else. With one, the simulator's own ``interrupt_mission`` saves the
    checkpoint *as part of the same call*, which is what makes "stop here, and
    remember here" a single authorised operation rather than two.

    Saving the checkpoint separately would mean a window in which the mission
    had stopped but its place was not recorded — and a mission interrupted
    without a resume point is one the simulator will refuse to hand over.

    Note that the label is not the model's to choose: it is derived from live
    mission state by :func:`app.recovery.planner.checkpoint_label_for`, or
    supplied by an operator, and it is fingerprinted into the approval like
    every other argument.
    """
    mission = require_mission(ctx, mission_id)
    before = mission.status

    ctx.sim.interrupt_mission(mission.id, checkpoint_label=checkpoint_label)

    saved = f", checkpoint {mission.resume_point} at {mission.progress:.0f}%" if checkpoint_label else ""
    return success(
        "pause_mission",
        {"mission_id": mission_id, **({"checkpoint_label": checkpoint_label} if checkpoint_label else {})},
        message=f"{mission.id} paused: {before.value} -> {mission.status.value}{saved}",
        updated_state=mission_snapshot(ctx, mission.id),
    )


@mutating(ActionType.REASSIGN_MISSION)
def reassign_mission(ctx: ToolContext, mission_id: str, drone_id: str) -> ToolResult:
    """Move a mission to a different drone.

    Delegates to ``assign_mission`` or ``handover_mission`` depending on the
    mission's state. Both are Phase 1 operations with their own guards; this
    tool chooses between them and reports what happened.
    """
    mission = require_mission(ctx, mission_id)
    replacement = require_drone(ctx, drone_id)
    previous = mission.assigned_drone

    if mission.status in HANDOVER_STATES:
        ctx.sim.handover_mission(mission.id, replacement.id)
        how = "handed over"
    elif mission.status is MissionStatus.PENDING:
        ctx.sim.assign_mission(mission.id, replacement.id)
        how = "assigned"
    else:
        raise ToolError(
            f"{mission.id} is {mission.status.value}; a reassignment needs it PENDING, "
            "INTERRUPTED or RECOVERING. Stopping a running mission first is recovery "
            "orchestration, which this tool does not do."
        )

    return success(
        "reassign_mission",
        {"mission_id": mission_id, "drone_id": drone_id},
        message=(
            f"{mission.id} {how} to {replacement.id}"
            + (f" from {previous}" if previous and previous != replacement.id else "")
            + (f", resuming from {mission.resume_point}" if mission.resume_point else "")
        ),
        updated_state={
            **mission_snapshot(ctx, mission.id),
            "replacement": drone_snapshot(ctx, replacement.id),
            "previous_drone": previous,
        },
    )


@mutating(ActionType.RESUME_MISSION)
def resume_mission(
    ctx: ToolContext,
    mission_id: str,
    resume_point: Optional[str] = None,
) -> ToolResult:
    """Restart work from the saved checkpoint.

    ``resume_point`` is passed through to the simulator, which refuses a
    mismatch rather than assuming a typo — resuming from the wrong place would
    silently redo or skip work.
    """
    mission = require_mission(ctx, mission_id)
    before = mission.progress

    ctx.sim.resume_mission(mission.id, resume_point)

    return success(
        "resume_mission",
        {"mission_id": mission_id, **({"resume_point": resume_point} if resume_point else {})},
        message=(
            f"{mission.id} resumed on {mission.assigned_drone} from "
            f"{mission.resume_point} at {mission.progress:.0f}% "
            f"(was {before:.0f}%)"
        ),
        updated_state=mission_snapshot(ctx, mission.id),
    )
