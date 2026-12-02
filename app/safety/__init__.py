"""PHASE 6 — deterministic authorisation.

    engine = SafetyEngine(sim)
    auth = engine.authorise(decision, incident=incident, perception=perception)
    if auth.may_execute:
        execute(decision, approval=auth.approval, ...)

No LLM is called from this package, and nothing in it changes simulator state.
It reads, it computes, it rules — and on APPROVED it mints a single-use
:class:`~app.safety.approval.Approval` that the tool layer demands before it
will act.
"""

from app.safety.approval import (
    APPROVALS,
    Approval,
    ApprovalError,
    ApprovalRegistry,
    fingerprint,
)
from app.safety.engine import (
    NON_EXECUTING_ACTIONS,
    OPERATIONALLY_SIGNIFICANT,
    Authorisation,
    SafetyEngine,
)

__all__ = [
    "APPROVALS",
    "Approval",
    "ApprovalError",
    "ApprovalRegistry",
    "Authorisation",
    "NON_EXECUTING_ACTIONS",
    "OPERATIONALLY_SIGNIFICANT",
    "SafetyEngine",
    "fingerprint",
]
