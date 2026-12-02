"""PHASE 6 — what each action's tool call looks like.

One definition, used by both sides of the safety boundary:

* the safety engine fingerprints these arguments when it issues an approval;
* the tool layer is called with exactly these arguments, in this order.

They have to agree. If the engine approved ``{"drone_id": "D1",
"location_id": "SL-01"}`` and the tool were called with something else, either
the approval check would reject every legitimate call, or — far worse — it
would pass while authorising something other than what runs. Defining the
shape once removes the possibility.

Deliberately importable without touching :mod:`app.tools`, so that
``app.safety`` stays free of any dependency on the layer it authorises.
"""

from __future__ import annotations

from typing import Any, Optional

from app.graph.state import ActionType, DecisionOutput

# The named arguments each action's tool takes, in signature order. Actions
# absent from this map execute no tool.
TOOL_ARGUMENTS: dict[ActionType, tuple[str, ...]] = {
    ActionType.RETURN_TO_MAIN_DOCK: ("drone_id",),
    ActionType.RETURN_TO_SAFE_LOCATION: ("drone_id", "location_id"),
    ActionType.PAUSE_MISSION: ("mission_id", "checkpoint_label"),
    ActionType.RESUME_MISSION: ("mission_id", "resume_point"),
    ActionType.REASSIGN_MISSION: ("mission_id", "drone_id"),
    ActionType.DISPATCH_DRONE: ("drone_id", "latitude", "longitude"),
    ActionType.SEND_SECURITY_ALERT: ("incident_id",),
}

TOOL_NAMES: dict[ActionType, str] = {
    ActionType.RETURN_TO_MAIN_DOCK: "return_to_main_dock",
    ActionType.RETURN_TO_SAFE_LOCATION: "return_to_safe_location",
    ActionType.PAUSE_MISSION: "pause_mission",
    ActionType.RESUME_MISSION: "resume_mission",
    ActionType.REASSIGN_MISSION: "reassign_mission",
    ActionType.DISPATCH_DRONE: "dispatch_drone",
    ActionType.SEND_SECURITY_ALERT: "send_security_alert",
}


def tool_arguments(decision: DecisionOutput) -> dict[str, Any]:
    """The arguments this decision's tool will be called with.

    Pulled from the decision's own fields first, then from
    ``extra_arguments`` for anything an action needs that the core contract
    does not carry (a dispatch destination, an incident id). ``None`` values
    are dropped on both sides, so an omitted optional argument fingerprints
    identically whether it was absent or explicitly null.
    """
    names = TOOL_ARGUMENTS.get(decision.action, ())
    source = {
        "drone_id": decision.drone_id,
        "mission_id": decision.mission_id,
        "location_id": decision.location_id,
        "resume_point": decision.resume_point,
        **decision.extra_arguments,
    }
    return {name: source.get(name) for name in names if source.get(name) is not None}


def tool_name(action: ActionType) -> Optional[str]:
    return TOOL_NAMES.get(action)


def executes_a_tool(action: ActionType) -> bool:
    return action in TOOL_ARGUMENTS
