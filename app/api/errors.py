"""PHASE 14 — one error shape, and the mapping that produces it.

Section 14 asks for consistent HTTP errors and for existing domain exceptions
to be mapped sensibly. Two decisions follow from that:

**The domain does not know about HTTP.** ``SimulationError`` and its subclasses
were written in Phase 1 and say nothing about status codes, which is correct —
the simulator is not a web service. The translation lives here, at the edge,
so the mapping is in one readable table rather than a ``try/except`` in every
route.

**A refusal is not a failure.** The distinction the mapping turns on:

    UnknownEntityError      404   you asked about something that does not exist
    InvalidTransitionError  409   it exists; it cannot do that right now
    SimulationError         409   the simulator refused, for its own good reason
    anything unexpected     500   a bug, and it is logged in full and reported thin

That 409 matters more than it looks. A drone refusing to launch on 4% battery
is the system working, and answering 500 would tell an operator their request
broke something when in fact it was declined.

**Nothing internal leaves the process.** Section 29. The response carries a
code, one sentence and the request id; the traceback goes to the structured
log, where the request id joins the two.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.observability import current, event

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """A deliberate HTTP failure, raised by a service and rendered by the app.

    Carries the status, a stable machine-readable code and a sentence for a
    person — the three things :class:`~app.api.schemas.ErrorResponse` needs.
    """

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail


def status_for(exc: Exception) -> tuple[int, str]:
    """Map a domain exception to a status code and a stable error code.

    Ordered most specific first: ``UnknownEntityError`` and
    ``InvalidTransitionError`` both inherit ``SimulationError``, so checking
    the base first would answer 409 for a missing drone.
    """
    from app.safety.approval import ApprovalError
    from app.simulator.simulator import (
        InvalidTransitionError,
        SimulationError,
        UnknownEntityError,
    )
    from app.tools.base import ToolError

    if isinstance(exc, UnknownEntityError):
        return 404, "not_found"
    if isinstance(exc, InvalidTransitionError):
        return 409, "invalid_transition"
    if isinstance(exc, ApprovalError):
        # An approval that was missing, spent or did not match. Refused, not
        # broken — and never something a client can talk its way past.
        return 409, "not_authorised"
    if isinstance(exc, ToolError):
        return 409, "tool_refused"
    if isinstance(exc, SimulationError):
        return 409, "simulation_conflict"
    if isinstance(exc, (ValueError, KeyError)):
        return 400, "invalid_request"
    return 500, "internal_error"


def log_exception(exc: Exception, *, path: str, method: str, status: int) -> Optional[str]:
    """Record the failure in full, and return the request id to hand back.

    The traceback is attached only for a 5xx: a 404 for a drone that does not
    exist is a fact about the request, and a stack trace for it is noise that
    makes the real ones harder to find.
    """
    context = current()
    request_id = context.run_id if context is not None else None

    event(
        logger,
        "api.request.failed" if status >= 500 else "api.request.refused",
        level=logging.ERROR if status >= 500 else logging.WARNING,
        path=path,
        method=method,
        status=status,
        error=f"{type(exc).__name__}: {exc}",
        error_type=type(exc).__name__,
        exc_info=exc if status >= 500 else None,
    )
    return request_id
