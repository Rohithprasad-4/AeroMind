"""PHASE 14 — the dependencies routes ask for.

Small on purpose. FastAPI's ``Depends`` is the seam for handing a route the
runtime and the request's correlation id, and that is all it is used for here:
there is no per-request session, no authentication and no unit of work, because
the existing architecture already owns each of those and inventing a second one
at the API layer is what section 21 warns against.

``get_runtime`` reads the instance built once at startup and parked on
``app.state``, so a request costs a lookup rather than a world.
"""

from __future__ import annotations

from typing import Optional

from fastapi import Depends, Request

from app.api.runtime import AeroMindRuntime

# The header a client may send to name its own correlation id (section 18).
REQUEST_ID_HEADER = "X-Request-ID"


def get_runtime(request: Request) -> AeroMindRuntime:
    """The simulator, graph and capabilities built at startup."""
    runtime: Optional[AeroMindRuntime] = getattr(request.app.state, "runtime", None)
    if runtime is None:  # pragma: no cover - only reachable if lifespan was skipped
        raise RuntimeError(
            "The AeroMind runtime was never built. The app's lifespan did not run."
        )
    return runtime


def get_request_id(request: Request) -> Optional[str]:
    """The correlation id for this request.

    Set by the middleware from ``X-Request-ID`` when the client sent one, and
    generated otherwise. Routes pass it to the service layer, which opens the
    Phase 13 correlation context around the workflow call — so the id on the
    response header is the same one in every log line the request produced.
    """
    return getattr(request.state, "request_id", None)
