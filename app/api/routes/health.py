"""PHASE 14 — liveness and readiness.

Two endpoints because they answer two different questions, and conflating them
is how a deployment ends up restarting a healthy process:

``GET /health``  is the process alive? Answered without touching the database,
the knowledge index, a model or anything else that can be slow or absent.
Section 3 is explicit that it must not depend on an LLM; it does not depend on
anything at all.

``GET /ready``   are the local dependencies there? Reports each optional
subsystem with its state, so "memory is off because PostgreSQL is unreachable"
is visible. ``ready`` itself turns only on the things the API genuinely cannot
serve without — the simulator and the compiled graph — because a fleet view
and an incident run both work with every optional subsystem absent.

LangSmith is not consulted by either (section 30). Tracing is optional, and a
readiness check that failed without it would make it mandatory.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_runtime
from app.api.runtime import AeroMindRuntime
from app.api.schemas import CapabilityStatus, HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness",
    description=(
        "Is the API process running? Touches nothing else, so it stays true "
        "when the database is down and fast when it is slow."
    ),
)
def health() -> HealthResponse:
    return HealthResponse()


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness",
    description=(
        "Which local dependencies are available. `ready` is false only when "
        "the simulator or the graph is missing; optional subsystems are "
        "listed with their state instead. LangSmith is never consulted."
    ),
)
def ready(runtime: AeroMindRuntime = Depends(get_runtime)) -> ReadinessResponse:
    return ReadinessResponse(
        ready=runtime.sim is not None and runtime.graph is not None,
        drones=len(runtime.sim.drones),
        missions=len(runtime.sim.missions),
        capabilities=[
            CapabilityStatus(name=c.name, available=c.available, detail=c.detail)
            for c in runtime.capabilities
        ],
    )
