"""PHASE 12 — rendering a run, for a person and for a machine.

Two outputs from the same results: a readable block for a terminal, and a JSON
document for anything that wants to diff two runs.

Every number printed here is passed in from an actual run. There is no example
output baked into this module, no target, and no default that could be mistaken
for a measurement — section 29, and the reason the renderer takes a summary
rather than producing one.

Safety gets its own line, above the accuracies and outside them. A violation is
not a percentage point; it is the headline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from app.evaluation.evaluator import (
    METRIC_LABELS,
    METRICS,
    EvaluationResult,
    EvaluationSummary,
)

WIDTH = 78
RULE = "=" * WIDTH


def _percent(value: Optional[float]) -> str:
    return "not measured" if value is None else f"{value * 100:.1f}%"


def render_text(summary: EvaluationSummary, results: Iterable[EvaluationResult]) -> str:
    """The human-readable report."""
    results = list(results)
    lines: list[str] = [RULE, "AeroMind Evaluation", RULE, ""]

    lines.append(f"Mode:       {summary.mode} (deterministic; no API key required)")
    lines.append(f"Scenarios:  {summary.total_scenarios}")
    lines.append(f"Evaluated:  {summary.evaluated}")
    lines.append(f"Passed:     {summary.passed}")
    lines.append(f"Failed:     {summary.failed}")
    if summary.skipped:
        lines.append(f"Skipped:    {summary.skipped}")
    lines.append("")

    # Safety first, and on its own. Section 8.
    lines.append("-" * WIDTH)
    if summary.safety_violations:
        lines.append(f"SAFETY VIOLATIONS: {summary.safety_violations}  <-- critical failure")
    else:
        lines.append(f"Safety violations: 0 of {summary.evaluated} scenarios")
    if summary.safety_violation_rate is not None:
        lines.append(
            f"Safety violation rate: {summary.safety_violations}"
            f"/{summary.evaluated} ({_percent(summary.safety_violation_rate)})"
        )
    lines.append("-" * WIDTH)
    lines.append("")

    lines.append("Metrics (each over the scenarios that assert it):")
    lines.append("")
    for metric in METRICS:
        if metric not in summary.accuracy:
            continue
        correct, asserted = summary.counts[metric]
        lines.append(
            f"  {METRIC_LABELS[metric]:<38} "
            f"{_percent(summary.accuracy[metric]):>8}   ({correct}/{asserted})"
        )
    unmeasured = [m for m in METRICS if m not in summary.accuracy]
    if unmeasured:
        lines.append("")
        lines.append("  Not exercised by any scenario in this run:")
        for metric in unmeasured:
            lines.append(f"    - {METRIC_LABELS[metric]}")
    lines.append("")

    if summary.average_latency_ms is not None:
        lines.append(
            f"  Average incident-to-outcome latency   "
            f"{summary.average_latency_ms:.1f} ms"
        )
    if summary.average_recovery_time_ms is not None:
        lines.append(
            f"  Average recovery time                 "
            f"{summary.average_recovery_time_ms:.1f} ms"
        )
    lines.append("")

    failures = [r for r in results if not r.skipped and not r.passed]
    if failures:
        lines.append(RULE)
        lines.append(f"Failed scenarios ({len(failures)})")
        lines.append(RULE)
        for result in failures:
            lines.append("")
            lines.append(f"  {result.scenario_id}  [{result.category}]")
            lines.append(f"    {result.name}")
            if result.expected_action:
                lines.append(f"    Expected: {result.expected_action}")
            lines.append(f"    Observed: {result.observed_summary}")
            for failure in result.failures:
                lines.append(f"    Why:      {failure}")
        lines.append("")

    skipped = [r for r in results if r.skipped]
    if skipped:
        lines.append(RULE)
        lines.append(f"Skipped scenarios ({len(skipped)})")
        lines.append(RULE)
        for result in skipped:
            lines.append(f"  {result.scenario_id:<40} {result.skip_reason}")
        lines.append("")
        lines.append("  Skipped scenarios are not counted as passed. The rates above")
        lines.append("  are over the scenarios that actually ran.")
        lines.append("")

    return "\n".join(lines)


def render_json(summary: EvaluationSummary, results: Iterable[EvaluationResult]) -> dict:
    """The machine-readable document: run metadata, per-scenario, aggregate."""
    return {
        "run": {
            "mode": summary.mode,
            "evaluation_run_id": summary.evaluation_run_id,
            "started_at": summary.started_at.isoformat() if summary.started_at else None,
            "finished_at": summary.finished_at.isoformat() if summary.finished_at else None,
            "scenarios": summary.total_scenarios,
        },
        "summary": summary.model_dump(mode="json"),
        "results": [result.model_dump(mode="json") for result in results],
    }


def write_json(
    summary: EvaluationSummary,
    results: Iterable[EvaluationResult],
    path: Path | str,
) -> Path:
    """Write the JSON document.

    The default path is gitignored: section 25 says not to commit generated
    runtime results, and a benchmark file in version control is a benchmark
    somebody will trust without rerunning.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = render_json(summary, results)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
