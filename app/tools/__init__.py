"""PHASE 6 — the controlled tool layer.

The only doorway between a decision and the world:

    READ      get_drone_state, get_mission_state, get_available_drones
    MUTATING  return_to_main_dock, return_to_safe_location, dispatch_drone,
              pause_mission, reassign_mission, resume_mission,
              send_security_alert

Read tools change nothing and need no authorisation. Every mutating tool
requires a one-shot :class:`~app.safety.approval.Approval` from the safety
engine, bound to that exact action and those exact arguments, and refuses to
run without one.

Tools are thin: each is a validated call to a simulator method that already
exists. No reasoning, no duplicated business logic, no second implementation
of anything Phase 1 already owns.
"""

from app.tools.base import (
    ToolContext,
    ToolError,
    execute_action,
    mutating,
    read_only,
)
from app.tools.drone_tools import (
    dispatch_drone,
    get_available_drones,
    get_drone_state,
    return_to_main_dock,
    return_to_safe_location,
)
from app.tools.mission_tools import (
    get_mission_state,
    pause_mission,
    reassign_mission,
    resume_mission,
)
from app.tools.security_tools import send_security_alert

#: Every tool, by name. Used by the tests to assert the read/mutating split.
TOOLS = {
    "get_drone_state": get_drone_state,
    "get_mission_state": get_mission_state,
    "get_available_drones": get_available_drones,
    "return_to_main_dock": return_to_main_dock,
    "return_to_safe_location": return_to_safe_location,
    "dispatch_drone": dispatch_drone,
    "pause_mission": pause_mission,
    "reassign_mission": reassign_mission,
    "resume_mission": resume_mission,
    "send_security_alert": send_security_alert,
}

__all__ = [
    "TOOLS",
    "ToolContext",
    "ToolError",
    "dispatch_drone",
    "execute_action",
    "get_available_drones",
    "get_drone_state",
    "get_mission_state",
    "mutating",
    "pause_mission",
    "read_only",
    "reassign_mission",
    "resume_mission",
    "return_to_main_dock",
    "return_to_safe_location",
    "send_security_alert",
]
