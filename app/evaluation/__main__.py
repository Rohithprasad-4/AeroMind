"""PHASE 12 — the entry point.

    python -m app.evaluation
    python -m app.evaluation --category battery --category recovery
    python -m app.evaluation --json results/evaluation.json

Offline by default: no key, no network, no credentials. Scenarios that need
PostgreSQL are skipped with a reason when none is reachable, and the report
says so rather than quietly reporting a smaller suite as a complete one.

The exit code is 1 when a scenario failed or a safety violation was recorded,
so this is usable in CI without anybody reading the output — but the output is
written to be read.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from app.evaluation.evaluator import run_evaluation_suite
from app.evaluation.report import render_text, write_json
from app.evaluation.scenarios import CATEGORIES
from app.observability import configure_tracing, setup_logging

DEFAULT_JSON = Path("results/evaluation_results.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluation",
        description="Run the AeroMind scenario evaluation suite.",
    )
    parser.add_argument(
        "--category",
        action="append",
        choices=list(CATEGORIES),
        help="Run only these categories. Repeatable. Default: all.",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const=str(DEFAULT_JSON),
        default=None,
        metavar="PATH",
        help=f"Also write the machine-readable results (default {DEFAULT_JSON}).",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Print the summary without the failure detail."
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show the workflow's own logging."
    )
    parser.add_argument(
        "--log-format",
        choices=("text", "json"),
        default="text",
        help="How --verbose logs are rendered. Default: text.",
    )
    args = parser.parse_args(argv)

    # Structured logging through the project's own configuration (Phase 13).
    # CRITICAL by default because the report is the output here and the
    # per-node events would bury it; --verbose turns the full run on.
    setup_logging(level="INFO" if args.verbose else "CRITICAL", log_format=args.log_format)

    # Configures LangSmith if and only if settings say so. With tracing off —
    # the default, and what CI and the demos run — this exports
    # LANGSMITH_TRACING=false and nothing else happens.
    if configure_tracing():
        print("LangSmith tracing: enabled\n")

    summary, results = run_evaluation_suite(categories=args.category)

    if args.quiet:
        print(
            f"{summary.passed}/{summary.evaluated} passed, "
            f"{summary.safety_violations} safety violations, "
            f"{summary.skipped} skipped"
        )
    else:
        print(render_text(summary, results))

    print(f"\nEvaluation run id: {summary.evaluation_run_id}")

    if args.json:
        path = write_json(summary, results, args.json)
        print(f"Results written to {path}")

    return 1 if (summary.failed or summary.safety_violations) else 0


if __name__ == "__main__":
    sys.exit(main())
