"""PHASE 14 — running the Phase 12 suite over HTTP.

Synchronous, because the whole suite takes seconds and section 28 says not to
introduce job infrastructure for this phase. Deterministic and offline: no
model, no LangSmith, no credentials.

The suite builds its own worlds, so a run does not touch the API's simulator —
calling this endpoint leaves the fleet exactly as it found it.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api import services
from app.api.deps import get_runtime
from app.api.runtime import AeroMindRuntime
from app.api.schemas import (
    ErrorResponse,
    EvaluationRequest,
    EvaluationResponse,
    ScenarioCatalogueEntry,
    ScenarioCatalogueResponse,
)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.get(
    "/scenarios",
    response_model=ScenarioCatalogueResponse,
    summary="The scenario catalogue",
    description=(
        "Every scenario the evaluation suite can run, with the category it "
        "belongs to and whether it needs PostgreSQL. Use these ids to filter "
        "`POST /evaluation/run`."
    ),
)
def list_scenarios(
    runtime: AeroMindRuntime = Depends(get_runtime),
) -> ScenarioCatalogueResponse:
    from app.evaluation import build_catalogue
    from app.evaluation.scenarios import CATEGORIES

    catalogue = build_catalogue()
    return ScenarioCatalogueResponse(
        count=len(catalogue),
        categories=list(CATEGORIES),
        scenarios=[
            ScenarioCatalogueEntry(
                scenario_id=s.scenario_id,
                name=s.name,
                category=s.category,
                description=s.description,
                needs_database=s.needs_database,
            )
            for s in catalogue
        ],
    )


@router.post(
    "/run",
    response_model=EvaluationResponse,
    summary="Run the evaluation suite",
    description=(
        "Runs the deterministic scenario suite and returns the measured "
        "result. With no filter it runs everything; `scenario_ids` or "
        "`categories` narrow it.\n\n"
        "Needs no API key, no LangSmith and no network. Scenarios that "
        "require PostgreSQL are skipped with a reason when it is not "
        "reachable, and skipped scenarios are never counted as passed.\n\n"
        "`accuracy` contains only the metrics some scenario actually "
        "asserted — a metric nothing exercised is absent rather than reported "
        "as perfect."
    ),
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Unknown scenario id or category, or a filter matching nothing.",
        }
    },
)
def run_evaluation(
    request: EvaluationRequest | None = None,
    runtime: AeroMindRuntime = Depends(get_runtime),
) -> EvaluationResponse:
    return services.run_evaluation(runtime, request or EvaluationRequest())


@router.get(
    "/results",
    response_model=EvaluationResponse,
    summary="The most recent evaluation result",
    description=(
        "The result of the last `POST /evaluation/run` in this process, kept "
        "in memory. No storage was added for it (Phase 12's results are "
        "written to a file by the CLI, not to a table), so this is empty "
        "after a restart and returns 404 until a run has happened."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "No evaluation has been run yet."}
    },
)
def evaluation_results(
    runtime: AeroMindRuntime = Depends(get_runtime),
) -> EvaluationResponse:
    return services.latest_evaluation(runtime)
