"""PHASE 7 — mission recovery and handover.

Recovery is workflow logic, not an agent. Nothing in this package calls a
model, and nothing in it touches the simulator: it plans a sequence of
ordinary proposals (:mod:`app.recovery.planner`) and advances through them as
each one is authorised and executed (:mod:`app.recovery.orchestrator`).

The safety engine and the tool layer stay exactly where Phase 6 put them —
between every one of those steps and the fleet.
"""

from app.recovery.orchestrator import Advance, after_tool
from app.recovery.planner import (
    Planning,
    build_plan,
    checkpoint_label_for,
    deadline_at_risk,
    escalates_on_failure,
    recovery_required,
    select_replacement,
)

__all__ = [
    "Advance",
    "Planning",
    "after_tool",
    "build_plan",
    "checkpoint_label_for",
    "deadline_at_risk",
    "escalates_on_failure",
    "recovery_required",
    "select_replacement",
]
