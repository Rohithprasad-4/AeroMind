"""PHASE 14 — missions, their timeline, and asking for a recovery.

``POST /missions/{id}/recover`` is the endpoint worth reading. It takes no
replacement drone and performs no reassignment: it reports what has gone wrong
with the mission's assigned drone and lets the existing workflow decide.
Everything after that — resource suitability, the safety engine, the tool —
belongs to Phases 3-7 and is reached the only way anything reaches it.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends

from app.api import services
from app.api.deps import get_request_id, get_runtime
from app.api.runtime import AeroMindRuntime
from app.api.schemas import (
    ErrorResponse,
    IncidentRunResponse,
    MissionListResponse,
    MissionResponse,
    MissionTimelineResponse,
    RecoveryRequest,
)

router = APIRouter(prefix="/missions", tags=["missions"])


@router.get(
    "",
    response_model=MissionListResponse,
    summary="List missions",
    description="Every mission with its status, progress, checkpoint and deadline.",
)
def list_missions(runtime: AeroMindRuntime = Depends(get_runtime)) -> MissionListResponse:
    missions = sorted(runtime.sim.missions.values(), key=lambda m: m.id)
    return MissionListResponse(
        count=len(missions),
        missions=[MissionResponse.from_domain(m) for m in missions],
    )


@router.get(
    "/{mission_id}",
    response_model=MissionResponse,
    summary="One mission",
    description=(
        "Live mission state, including the latest checkpoint and the drones it "
        "has already been handed away from."
    ),
    responses={404: {"model": ErrorResponse, "description": "No such mission."}},
)
def get_mission(
    mission_id: str, runtime: AeroMindRuntime = Depends(get_runtime)
) -> MissionResponse:
    return MissionResponse.from_domain(services.get_mission(runtime, mission_id))


@router.get(
    "/{mission_id}/timeline",
    response_model=MissionTimelineResponse,
    summary="What happened to this mission",
    description=(
        "A chronological timeline assembled only from records that exist: the "
        "simulator's mission state, checkpoints and incidents, plus the "
        "recovery history and remembered outcomes when PostgreSQL is "
        "reachable. Every event names its source. Events whose timestamp is "
        "genuinely unknown are listed last rather than given one."
    ),
    responses={404: {"model": ErrorResponse, "description": "No such mission."}},
)
def mission_timeline(
    mission_id: str, runtime: AeroMindRuntime = Depends(get_runtime)
) -> MissionTimelineResponse:
    return services.mission_timeline(runtime, mission_id)


@router.post(
    "/{mission_id}/recover",
    response_model=IncidentRunResponse,
    summary="Hand a mission's trouble to the workflow",
    description=(
        "Reports a problem with the mission's assigned drone and runs the "
        "existing AeroMind workflow over it.\n\n"
        "There is no `replacement_drone` field, deliberately: choosing one "
        "belongs to the Phase 7 planner and the safety engine, not to the "
        "caller. This endpoint cannot reassign a mission by itself and cannot "
        "reach a tool without an APPROVED verdict — the graph has no edge "
        "that would allow it.\n\n"
        "Returns the full structured result: the analyses, the proposal, the "
        "safety ruling, the tool result and the recovery state."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "No such mission."},
        409: {
            "model": ErrorResponse,
            "description": "The mission has no assigned drone, or the simulator refused.",
        },
    },
)
def recover_mission(
    mission_id: str,
    request: RecoveryRequest,
    runtime: AeroMindRuntime = Depends(get_runtime),
    request_id: Optional[str] = Depends(get_request_id),
) -> IncidentRunResponse:
    return services.recover_mission(runtime, mission_id, request, request_id=request_id)
