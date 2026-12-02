"""PHASE 14 — submitting an incident, and looking one up.

``POST /incidents`` is the API's reason to exist: it is how something outside
the process asks AeroMind to handle a situation. The handler is two lines,
because everything it would otherwise do already exists.

Synchronous, and that is a considered choice rather than a shortcut. Section 7
asks the response to carry the decision, the safety verdict, the tool result
and the recovery state — which only exist once the run has finished. A run is
milliseconds in the deterministic mode this API serves, and section 28 says
not to introduce job infrastructure for Phase 14. A run that suspends at the
human-approval interrupt returns immediately with `awaiting_human: true`; it
does not block waiting for a person.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, status

from app.api import services
from app.api.deps import get_request_id, get_runtime
from app.api.runtime import AeroMindRuntime
from app.api.schemas import (
    ErrorResponse,
    IncidentRecordResponse,
    IncidentRequest,
    IncidentRunResponse,
)

router = APIRouter(prefix="/incidents", tags=["incidents"])


@router.post(
    "",
    response_model=IncidentRunResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit an incident to the workflow",
    description=(
        "Injects the incident into the simulator and runs the existing "
        "AeroMind workflow: perception, mission and resource analysis in "
        "parallel, then the decision, then the safety engine, and a tool only "
        "if the verdict is APPROVED.\n\n"
        "The response is a projection of what the run produced, not the "
        "LangGraph state. `execute_actions: false` gives the full analysis and "
        "safety ruling without reaching a tool.\n\n"
        "A run that needs a person returns immediately with "
        "`awaiting_human: true` and no tool result."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "Unknown incident type or severity."},
        404: {"model": ErrorResponse, "description": "No such drone."},
        409: {"model": ErrorResponse, "description": "The simulator refused the incident."},
    },
)
def submit_incident(
    request: IncidentRequest,
    runtime: AeroMindRuntime = Depends(get_runtime),
    request_id: Optional[str] = Depends(get_request_id),
) -> IncidentRunResponse:
    return services.submit_incident(runtime, request, request_id=request_id)


@router.get(
    "/{incident_id}",
    response_model=IncidentRecordResponse,
    summary="One incident",
    description=(
        "The incident as the system currently holds it: live simulator state "
        "always, plus the remembered outcome when PostgreSQL is reachable and "
        "the run concluded. Fields with no stored answer are null rather than "
        "filled in."
    ),
    responses={404: {"model": ErrorResponse, "description": "No such incident."}},
)
def get_incident(
    incident_id: str, runtime: AeroMindRuntime = Depends(get_runtime)
) -> IncidentRecordResponse:
    return services.incident_record(runtime, incident_id)
