"""PHASE 14 — the FastAPI application.

    uvicorn app.api.main:app --reload
    http://localhost:8000/docs

An interface layer and nothing more. Every route resolves an id, delegates to
:mod:`app.api.services`, and projects the result into a schema; the reasoning,
the safety engine, the tools and the simulator are reached exactly as the
demos and the tests reach them.

**The safety boundary is a property of the graph, not a check in a route.**
There is no endpoint that executes a tool. ``POST /incidents`` and
``POST /missions/{id}/recover`` both go through ``run_incident``, and the
graph has no edge from the decision node to the tool node — every proposal
passes through the safety engine first. A client therefore cannot reach a tool
without an APPROVED verdict, because no such path exists to be found.
``tests/test_api.py::TestSafetyBoundary`` proves it against a genuinely
refused action rather than a mock.

**No generic tool endpoint.** Section 16, and the reason the API exposes
domain operations — submit an incident, recover a mission — rather than
``POST /tools/{name}``. A test asserts that no route mentions tools at all.

**Correlation comes from Phase 13.** The middleware takes the client's
``X-Request-ID`` or generates one, and the service layer opens the existing
correlation context around the workflow call, so one identifier spans the HTTP
request, the graph, the agents, the safety engine, the tools and the recovery.
Nothing here is a second logging system.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import REQUEST_ID_HEADER
from app.api.errors import ApiError, log_exception, status_for
from app.api.routes import drones, evaluation, health, incidents, missions
from app.api.runtime import build_runtime
from app.api.schemas import ErrorResponse
from app.config import Settings, get_settings
from app.observability import (
    configure_tracing,
    correlate,
    event,
    new_run_id,
    setup_logging,
)

logger = logging.getLogger(__name__)

DESCRIPTION = """
Agentic AI for autonomous drone operations, over HTTP.

Submit an incident and AeroMind analyses it, proposes an action, has that
action authorised by a deterministic safety engine, and executes it through a
controlled tool — recovering the mission rather than restarting it.

**This API cannot bypass the safety engine.** There is no tool-execution
endpoint, and every action reaches the simulator through the same graph the
rest of the system uses, which routes every proposal through safety first.

**It needs no credentials.** The deterministic decision policy, the offline
knowledge index and the evaluation suite all run with no API key and no
network. PostgreSQL, incident memory and maintenance are optional; `GET /ready`
reports which are actually available.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the world once, and take the optional subsystems as they come.

    Section 21: no second database system, no connections opened at import.
    The runtime probes PostgreSQL once here and the API serves without it if
    it is not there.
    """
    settings: Settings = getattr(app.state, "settings", None) or get_settings()
    app.state.settings = settings

    if getattr(app.state, "configure_logging", True):
        # An entry point configuring logging is correct; a test harness having
        # its own capture replaced is not. uvicorn gets the default.
        setup_logging(settings)
    configure_tracing(settings)   # exports LANGSMITH_TRACING=false when off

    if getattr(app.state, "runtime", None) is None:
        # adopt_persisted: this is the deployed path. A restart — a container
        # coming back, a redeploy — must resume the fleet the database holds,
        # not reset it to the seed world.
        app.state.runtime = build_runtime(settings, adopt_persisted=True)

    event(
        logger,
        "api.started",
        host=settings.api_host,
        port=settings.api_port,
        cors_origins=len(settings.cors_origins),
    )
    try:
        yield
    finally:
        event(logger, "api.stopping")


def create_app(
    settings: Settings | None = None,
    *,
    runtime: Any = None,
    configure_logging: bool = True,
) -> FastAPI:
    """Build the application.

    A factory rather than a module-level singleton so a test can supply its
    own settings and its own runtime — a world already in an interesting
    state — instead of having to drive the API into that state through the
    API. ``app`` below is the instance uvicorn serves.
    """
    settings = settings or get_settings()

    app = FastAPI(
        title="AeroMind",
        version="0.14.0",
        description=DESCRIPTION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "health", "description": "Liveness and readiness."},
            {"name": "drones", "description": "Live fleet state."},
            {
                "name": "missions",
                "description": "Mission state, timeline, and asking for a recovery.",
            },
            {
                "name": "incidents",
                "description": "Submit an incident to the workflow, and look one up.",
            },
            {"name": "evaluation", "description": "Run the deterministic scenario suite."},
        ],
    )
    app.state.settings = settings
    app.state.configure_logging = configure_logging
    if runtime is not None:
        app.state.runtime = runtime

    _add_cors(app, settings)
    _add_correlation(app)
    _add_error_handlers(app)

    for router in (health.router, drones.router, missions.router, incidents.router, evaluation.router):
        app.include_router(router)

    return app


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


def _add_cors(app: FastAPI, settings: Settings) -> None:
    """CORS from configuration, and closed by default.

    Section 19: no unrestricted CORS in a production default and no hard-coded
    domains. ``CORS_ALLOWED_ORIGINS`` is empty unless set, which means the
    middleware is not installed at all — a browser from another origin is
    refused rather than quietly allowed. The Phase 15 dashboard will set it.
    """
    origins = settings.cors_origins
    if not origins:
        return

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
    )


def _add_correlation(app: FastAPI) -> None:
    """Give every request an id, and log how it went.

    The id is the client's ``X-Request-ID`` when one is sent (section 18) and
    a fresh Phase 13 run id otherwise. It goes onto ``request.state`` for the
    routes, onto the response header for the client, and into the correlation
    context so this middleware's own log lines carry it.

    The context is also opened *again*, synchronously, inside the service
    layer around the workflow call. That is not belt and braces: a sync
    endpoint runs in a thread pool, and re-entering the context in the thread
    that actually runs the graph is what guarantees the id reaches the nodes
    rather than relying on how the ASGI server propagates context.
    """

    @app.middleware("http")
    async def correlate_request(request: Request, call_next):
        request_id = request.headers.get(REQUEST_ID_HEADER) or new_run_id()
        request.state.request_id = request_id
        started = time.perf_counter()

        with correlate(run_id=request_id, inherit=False):
            response = await call_next(request)

        response.headers[REQUEST_ID_HEADER] = request_id
        event(
            logger,
            "api.request",
            level=logging.WARNING if response.status_code >= 500 else logging.INFO,
            run_id=request_id,
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return response


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def _render(status_code: int, error: str, detail: str, request: Request) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    body = ErrorResponse(error=error, detail=detail, request_id=request_id)
    response = JSONResponse(status_code=status_code, content=body.model_dump())
    if request_id:
        response.headers[REQUEST_ID_HEADER] = request_id
    return response


def _add_error_handlers(app: FastAPI) -> None:
    """One shape for every failure, and nothing internal in it.

    Section 29: no traceback, no filesystem path and no connection string
    reaches a client. The full diagnosis goes to the structured log, joined to
    the response by the request id — which is exactly what the id is for.
    """

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError):
        log_exception(
            exc, path=request.url.path, method=request.method, status=exc.status_code
        )
        return _render(exc.status_code, exc.error, exc.detail, request)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        # FastAPI's own 422, rendered in this API's error shape so a client
        # parses one thing. The field-level detail is kept because it is about
        # the request the client sent, not about the server's internals.
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        message = first.get("msg", "The request body is not valid.")
        detail = f"{location}: {message}" if location else message
        return _render(422, "validation_error", detail, request)

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception):
        # A domain exception that escaped a service is mapped by its type; a
        # genuine bug becomes a 500 whose body says nothing useful to an
        # attacker and whose log says everything useful to an engineer.
        status_code, error = status_for(exc)
        log_exception(exc, path=request.url.path, method=request.method, status=status_code)

        detail = (
            str(exc)
            if status_code < 500
            else "The request could not be completed. The failure has been logged."
        )
        return _render(status_code, error, detail, request)


app = create_app()
