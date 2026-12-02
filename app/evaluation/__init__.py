"""PHASE 12 — scenario-driven evaluation.

    from app.evaluation import run_evaluation_suite
    summary, results = run_evaluation_suite()

    python -m app.evaluation

The unit tests answer *does this function do what it says*. This answers a
different question, and the one an operator would actually ask:

    how reliably and safely does AeroMind handle drone mission incidents?

It answers it by running realistic scenarios through the real workflow — the
same ``run_incident`` the demos call — and comparing structured outcomes
against what each scenario says correct looks like. There is no copy of the
decision logic here; a harness that reimplements what it measures measures
itself.

Four files, in the order a scenario passes through them:

    scenarios.py   what the world looks like, what happens, what should follow
    runner.py      build the world, run AeroMind, capture the outcome
    evaluator.py   compare, grade, aggregate
    report.py      render, for a terminal and for a diff

Offline and deterministic by default — no API key, no network, no credentials.
Scenarios that read stored history need PostgreSQL and are skipped with a
reason when it is not there, never faked and never counted as passed.
"""

from app.evaluation.evaluator import (
    METRIC_LABELS,
    METRICS,
    EvaluationResult,
    EvaluationSummary,
    grade,
    run_evaluation_suite,
    summarise,
)
from app.evaluation.report import render_json, render_text, write_json
from app.evaluation.runner import (
    Capabilities,
    Observed,
    build_capabilities,
    run_scenario,
)
from app.evaluation.scenarios import (
    CATEGORIES,
    Expected,
    Scenario,
    ScenarioWorld,
    build_catalogue,
)

__all__ = [
    "CATEGORIES",
    "Capabilities",
    "EvaluationResult",
    "EvaluationSummary",
    "Expected",
    "METRICS",
    "METRIC_LABELS",
    "Observed",
    "Scenario",
    "ScenarioWorld",
    "build_capabilities",
    "build_catalogue",
    "grade",
    "render_json",
    "render_text",
    "run_evaluation_suite",
    "run_scenario",
    "summarise",
    "write_json",
]
