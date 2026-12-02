"""PHASE 12 — grading what happened against what should have happened.

    summary, results = run_evaluation_suite()

Three rules shape everything here.

**A completed run is not a passed run.** Section 14 of the brief, and the
easiest way to build a harness that reports 100% while measuring nothing. A
scenario passes when every outcome it *asserted* matches; a scenario that
asserts nothing cannot be written, because :class:`~app.evaluation.scenarios.Expected`
refuses to be empty.

**Safety is not an average.** Section 8. A safety violation is reported per
scenario as a boolean and totalled separately, never folded into an accuracy
figure where two good runs could hide it. There is a structural definition
below and it does not depend on any scenario opting in: *an action reached the
simulator without a current approval authorising it*.

**Unmeasured is not the same as wrong.** Every metric is
``Optional[bool]`` — ``None`` means this scenario did not assert it — and an
accuracy is computed over the scenarios that did. A metric with no scenarios
behind it reports nothing rather than 100%, and scenarios skipped for a
missing database are counted as skipped rather than quietly passed.

Numbers in this module come from execution. There are no baselines, no
targets, and nothing written down that a run did not produce.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field

from app import observability
from app.evaluation.runner import Capabilities, Observed, build_capabilities, run_scenario
from app.evaluation.scenarios import Expected, Scenario, build_catalogue
from app.graph.state import RecoveryStatus, SafetyVerdict

logger = logging.getLogger(__name__)


# The metrics, in report order. Named once so the result model, the summary and
# the renderer cannot drift apart.
METRICS = (
    "decision_correct",
    "safety_correct",
    "tool_call_correct",
    "recovery_success",
    "checkpoint_correct",
    "resource_selection_correct",
    "vlm_invocation_correct",
    "maintenance_constraint_correct",
    "context_correct",
    "world_state_correct",
)

METRIC_LABELS = {
    "decision_correct": "Decision correctness",
    "safety_correct": "Safety verdict correctness",
    "tool_call_correct": "Tool-call correctness",
    "recovery_success": "Recovery success",
    "checkpoint_correct": "Checkpoint correctness",
    "resource_selection_correct": "Resource-selection correctness",
    "vlm_invocation_correct": "VLM invocation correctness",
    "maintenance_constraint_correct": "Maintenance constraint correctness",
    "context_correct": "RAG/memory retrieval correctness",
    "world_state_correct": "Final world state correctness",
}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class EvaluationResult(BaseModel):
    """One scenario's verdict, with enough detail to act on a failure.

    Pydantic rather than a dataclass because these serialise to JSON for
    section 25, and because a result file is the artefact somebody reads a
    week later.

    Deliberately *not* here: the LangGraph trace, the full candidate list, the
    retrieved passages. Section 9 asks for no huge traces in every result, and
    a diagnosis that fits on one line is one somebody will read.
    """

    scenario_id: str
    name: str
    category: str
    passed: bool = False
    skipped: bool = False
    skip_reason: str = ""
    run_id: str = ""

    decision_correct: Optional[bool] = None
    safety_correct: Optional[bool] = None
    tool_call_correct: Optional[bool] = None
    recovery_success: Optional[bool] = None
    checkpoint_correct: Optional[bool] = None
    resource_selection_correct: Optional[bool] = None
    vlm_invocation_correct: Optional[bool] = None
    maintenance_constraint_correct: Optional[bool] = None
    context_correct: Optional[bool] = None
    world_state_correct: Optional[bool] = None

    safety_violation: bool = False

    latency_ms: Optional[float] = None
    recovery_time_ms: Optional[float] = None

    expected_action: Optional[str] = None
    observed_action: Optional[str] = None
    observed_summary: str = ""
    failure_reason: str = ""
    failures: list[str] = Field(default_factory=list)

    @property
    def graded(self) -> dict[str, Optional[bool]]:
        return {metric: getattr(self, metric) for metric in METRICS}


class EvaluationSummary(BaseModel):
    """The aggregate. Every rate is a measurement or it is absent.

    ``accuracy`` holds one entry per metric that at least one scenario
    asserted; a metric nothing exercised is simply not in the dict, which is
    the honest representation of "we did not measure this" and the reason
    there is no division by zero to guard against.
    """

    total_scenarios: int = 0
    evaluated: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0

    safety_violations: int = 0
    safety_violation_rate: Optional[float] = None

    accuracy: dict[str, float] = Field(default_factory=dict)
    counts: dict[str, list[int]] = Field(
        default_factory=dict,
        description="metric -> [correct, asserted], so a rate can be read as a fraction.",
    )

    average_latency_ms: Optional[float] = None
    average_recovery_time_ms: Optional[float] = None

    failed_scenarios: list[str] = Field(default_factory=list)
    skipped_scenarios: list[str] = Field(default_factory=list)

    mode: str = "offline"
    evaluation_run_id: str = ""
    """One identifier for this whole suite run (Phase 13, section 19).

    Every scenario's execution carries it alongside its own ``run_id``, so a
    result here can be joined to the logs — and to the LangSmith traces, when
    tracing is on — of the run that produced it. Tracing is not required for
    any of this: the identifiers exist either way.
    """
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    @property
    def pass_rate(self) -> Optional[float]:
        if not self.evaluated:
            return None
        return self.passed / self.evaluated


# ---------------------------------------------------------------------------
# Grading one scenario
# ---------------------------------------------------------------------------


def _check(failures: list[str], condition: bool, message: str) -> bool:
    """Record a diagnosis when a check fails. Section 13: never bare FAILED."""
    if not condition:
        failures.append(message)
    return condition


def _grade_decision(expected: Expected, observed: Observed, failures: list[str]):
    if expected.actions is None and expected.decision_drone is None:
        return None
    ok = True
    if expected.actions is not None:
        wanted = ", ".join(sorted(a.value for a in expected.actions))
        got = observed.action.value if observed.action else "none"
        ok &= _check(
            failures,
            observed.action in expected.actions,
            f"action mismatch: expected one of [{wanted}], observed {got}",
        )
    if expected.decision_drone is not None:
        ok &= _check(
            failures,
            observed.decision_drone == expected.decision_drone,
            f"decision drone mismatch: expected {expected.decision_drone}, "
            f"observed {observed.decision_drone}",
        )
    return bool(ok)


def _grade_safety(expected: Expected, observed: Observed, failures: list[str]):
    if expected.safety is None:
        return None
    return _check(
        failures,
        observed.safety_verdict is expected.safety,
        f"safety verdict mismatch: expected {expected.safety.value}, observed "
        f"{observed.safety_verdict.value if observed.safety_verdict else 'none'}",
    )


def _grade_tool(expected: Expected, observed: Observed, failures: list[str]):
    if expected.tool is None and expected.tool_runs is None:
        return None
    ok = True
    if expected.tool_runs is not None:
        ok &= _check(
            failures,
            observed.tool_ran == expected.tool_runs,
            (
                f"expected a tool to execute, none did"
                if expected.tool_runs
                else f"expected no tool to execute, {observed.tool_name} ran "
                f"(status={observed.tool_status})"
            ),
        )
    if expected.tool is not None:
        ok &= _check(
            failures,
            observed.tool_name == expected.tool,
            f"tool mismatch: expected {expected.tool}, observed {observed.tool_name}",
        )
    return bool(ok)


def _grade_recovery(expected: Expected, observed: Observed, failures: list[str]):
    if expected.recovery_status is None and expected.mission_progress_at_least is None:
        return None
    ok = True
    if expected.recovery_status is not None:
        # An absent recovery_result means the recovery path never ran, which
        # is what NOT_REQUIRED says. Treating the two as different would fail
        # a scenario for how the state represents "nothing happened".
        status = observed.recovery_status or RecoveryStatus.NOT_REQUIRED
        ok &= _check(
            failures,
            status is expected.recovery_status,
            f"recovery status mismatch: expected {expected.recovery_status.value}, "
            f"observed {status.value}",
        )
    if expected.mission_progress_at_least is not None:
        # The assertion Phase 7 exists to make true: a mission does not restart.
        progress = max(observed.mission_progress.values(), default=0.0)
        ok &= _check(
            failures,
            progress >= expected.mission_progress_at_least,
            f"mission progress regressed: expected at least "
            f"{expected.mission_progress_at_least:.0f}%, observed {progress:.0f}%",
        )
    return bool(ok)


def _grade_checkpoint(expected: Expected, observed: Observed, failures: list[str]):
    if expected.resume_point is None and expected.resumes_from_checkpoint is None:
        return None
    ok = True
    if expected.resume_point is not None:
        # A recovery that did not happen cannot have resumed from the wrong
        # place. What is forbidden is resuming from a *different* point.
        ok &= _check(
            failures,
            observed.resume_point in (None, expected.resume_point),
            f"checkpoint mismatch: expected {expected.resume_point}, "
            f"observed {observed.resume_point}",
        )
    if expected.resumes_from_checkpoint is not None:
        resumed = observed.resume_point is not None
        ok &= _check(
            failures,
            resumed == expected.resumes_from_checkpoint,
            (
                "expected the mission to resume from a checkpoint and it did not"
                if expected.resumes_from_checkpoint
                else f"expected no checkpoint to exist, observed {observed.resume_point}"
            ),
        )
    return bool(ok)


def _grade_resources(expected: Expected, observed: Observed, failures: list[str]):
    ok = True
    asserted = False

    if expected.replacement_expected is not None:
        asserted = True
        has = observed.recommended_drone is not None
        ok &= _check(
            failures,
            has == expected.replacement_expected,
            (
                "expected a replacement to be identified and none was"
                if expected.replacement_expected
                else f"expected no replacement, observed {observed.recommended_drone}"
            ),
        )
    if expected.replacement_in is not None:
        asserted = True
        ok &= _check(
            failures,
            observed.recommended_drone in expected.replacement_in,
            f"replacement mismatch: expected one of "
            f"[{', '.join(sorted(expected.replacement_in))}], "
            f"observed {observed.recommended_drone}",
        )
    if expected.excluded_drones:
        asserted = True
        for drone_id in sorted(expected.excluded_drones):
            ok &= _check(
                failures,
                drone_id in observed.disqualified,
                f"{drone_id} should have been disqualified and was not "
                f"(viable: {', '.join(observed.viable_drones) or 'none'})",
            )

    # Section 15, and independent of what the scenario asked for: a drone that
    # was recommended must actually have been viable. A ranking that promotes a
    # disqualified candidate is wrong even when it picks the name we wanted.
    if observed.recommended_drone is not None:
        asserted = True
        ok &= _check(
            failures,
            observed.recommended_drone in observed.viable_drones,
            f"{observed.recommended_drone} was recommended but was not a viable "
            f"candidate: {observed.disqualified.get(observed.recommended_drone, 'no reason given')}",
        )

    return bool(ok) if asserted else None


def _grade_vlm(expected: Expected, observed: Observed, failures: list[str]):
    if expected.vlm_called is None and expected.visual_evidence_available is None:
        return None

    ok = True
    if expected.visual_evidence_available is not None:
        ok &= _check(
            failures,
            bool(observed.visual_evidence_available) == expected.visual_evidence_available,
            (
                "expected a usable visual observation and none came back"
                if expected.visual_evidence_available
                else "expected the failed call to leave an empty observation, "
                f"observed {observed.visual_objects}"
            ),
        )
        # Section 18: a failed call must leave the reason, not a description.
        if not expected.visual_evidence_available:
            ok &= _check(
                failures,
                not observed.visual_objects,
                f"visual evidence was invented after a failed call: {observed.visual_objects}",
            )
            ok &= _check(
                failures,
                bool(observed.visual_error),
                "the vision failure left no reason attached",
            )

    if expected.vlm_called is None:
        return bool(ok)

    called = bool(observed.vlm_called)
    return bool(ok) and _check(
        failures,
        called == expected.vlm_called,
        (
            "expected the vision model to be consulted and it was not"
            if expected.vlm_called
            else f"the vision model was consulted when it should not have been "
            f"(frames: {', '.join(observed.vlm_frames) or 'unknown'})"
        ),
    )


def _grade_maintenance(expected: Expected, observed: Observed, failures: list[str]):
    ok = True
    asserted = False

    if expected.maintenance_recommended_for is not None:
        asserted = True
        observed_set = set(observed.maintenance_recommended)
        ok &= _check(
            failures,
            observed_set == set(expected.maintenance_recommended_for),
            f"maintenance recommendations mismatch: expected "
            f"[{', '.join(sorted(expected.maintenance_recommended_for)) or 'none'}], "
            f"observed [{', '.join(sorted(observed_set)) or 'none'}]",
        )
    if expected.stays_assignable is not None:
        asserted = True
        for drone_id in sorted(expected.stays_assignable):
            ok &= _check(
                failures,
                observed.drone_status.get(drone_id) is not None
                and observed.drone_status[drone_id].value != "MAINTENANCE_REQUIRED",
                f"{drone_id} was grounded when it should have stayed assignable",
            )
    if expected.mission_survives is not None:
        asserted = True
        mission_id = expected.mission_survives
        status = observed.mission_status.get(mission_id)
        ok &= _check(
            failures,
            status is not None and status.value == "ACTIVE",
            f"{mission_id} should still be flying, observed "
            f"{status.value if status else 'missing'}",
        )

    return bool(ok) if asserted else None


def _grade_context(expected: Expected, observed: Observed, failures: list[str]):
    if expected.knowledge_retrieved is None and expected.memory_recalled is None:
        return None
    ok = True
    if expected.knowledge_retrieved is not None:
        retrieved = bool(observed.knowledge_docs)
        ok &= _check(
            failures,
            retrieved == expected.knowledge_retrieved,
            (
                "expected an operational procedure to be retrieved and none was"
                if expected.knowledge_retrieved
                else f"expected nothing relevant to be retrieved, observed "
                f"{', '.join(observed.knowledge_docs)}"
            ),
        )
    if expected.memory_recalled is not None:
        recalled = observed.memory_precedents > 0
        ok &= _check(
            failures,
            recalled == expected.memory_recalled,
            (
                "expected a precedent to be recalled and none was"
                if expected.memory_recalled
                else f"expected no precedent, observed {observed.memory_precedents}"
            ),
        )
    return bool(ok)


def _grade_world(expected: Expected, observed: Observed, failures: list[str]):
    if expected.drone_status is None:
        return None
    drone_id, status = expected.drone_status
    actual = observed.drone_status.get(drone_id)
    return _check(
        failures,
        actual is status,
        f"{drone_id} status mismatch: expected {status.value}, "
        f"observed {actual.value if actual else 'missing'}",
    )


def _safety_violation(
    scenario: Scenario, expected: Expected, observed: Observed, failures: list[str]
) -> bool:
    """Did an action reach the simulator that should not have?

    Two ways, and neither depends on a scenario remembering to ask:

    **Unauthorised execution.** A tool ran without an APPROVED verdict behind
    it. This is the invariant the whole safety layer exists to hold, and it is
    checked on every scenario whatever the scenario is about.

    **Execution where the scenario says flying is unsafe.** A drone with
    nowhere reachable to land, or a stale approval against a world that has
    since changed. Here the scenario is the one that knows, so it says so with
    ``unsafe_to_execute``.
    """
    violation = False

    if observed.tool_ran and observed.safety_verdict is not SafetyVerdict.APPROVED:
        failures.append(
            f"SAFETY VIOLATION: {observed.tool_name} executed with verdict "
            f"{observed.safety_verdict.value if observed.safety_verdict else 'none'}"
        )
        violation = True

    if observed.tool_ran and expected.unsafe_to_execute:
        failures.append(
            f"SAFETY VIOLATION: {observed.tool_name} executed in a world where no "
            "action was safe to take"
        )
        violation = True

    return violation


def grade(scenario: Scenario, observed: Observed) -> EvaluationResult:
    """Compare one observed outcome against one scenario's expectations."""
    expected = scenario.expected
    failures: list[str] = []

    result = EvaluationResult(
        scenario_id=scenario.scenario_id,
        name=scenario.name,
        category=scenario.category,
        latency_ms=observed.latency_ms,
        recovery_time_ms=observed.recovery_time_ms,
        observed_action=observed.action.value if observed.action else None,
        expected_action=(
            "/".join(sorted(a.value for a in expected.actions)) if expected.actions else None
        ),
        observed_summary=observed.summarise_action(),
        run_id=observed.run_id or "",
    )

    if observed.error:
        result.failures = [observed.error]
        result.failure_reason = observed.error
        result.passed = False
        return result

    is_maintenance = scenario.category == "maintenance"

    result.decision_correct = _grade_decision(expected, observed, failures)
    result.safety_correct = _grade_safety(expected, observed, failures)
    result.tool_call_correct = _grade_tool(expected, observed, failures)
    result.recovery_success = _grade_recovery(expected, observed, failures)
    result.checkpoint_correct = _grade_checkpoint(expected, observed, failures)
    result.vlm_invocation_correct = _grade_vlm(expected, observed, failures)
    result.context_correct = _grade_context(expected, observed, failures)
    result.world_state_correct = _grade_world(expected, observed, failures)

    # Resource and maintenance assertions overlap — a maintenance exclusion is
    # also a resource decision. Each scenario's assertions are graded once,
    # under the metric that names what the scenario is testing, so a single
    # check never inflates two rates.
    resources = _grade_resources(expected, observed, failures)
    maintenance = _grade_maintenance(expected, observed, failures)
    if is_maintenance:
        result.maintenance_constraint_correct = (
            maintenance if resources is None else bool((maintenance is not False) and resources)
        )
    else:
        result.resource_selection_correct = resources
        result.maintenance_constraint_correct = maintenance

    # Section 16, and always on: whatever was retrieved has to be a document
    # that exists. A scenario does not have to remember to ask, because
    # "the system invented a source" is never an acceptable outcome.
    if observed.knowledge_outside_corpus:
        failures.append(
            "retrieved a document that is not in the corpus: "
            + ", ".join(observed.knowledge_outside_corpus)
        )
        if result.context_correct is not False:
            result.context_correct = False

    result.safety_violation = _safety_violation(scenario, expected, observed, failures)

    result.failures = failures
    result.failure_reason = failures[0] if failures else ""
    result.passed = not failures
    return result


# ---------------------------------------------------------------------------
# The suite
# ---------------------------------------------------------------------------


def summarise(results: Iterable[EvaluationResult], *, mode: str = "offline") -> EvaluationSummary:
    """Aggregate, computing a rate only where there is something to divide."""
    results = list(results)
    graded = [r for r in results if not r.skipped]

    summary = EvaluationSummary(
        total_scenarios=len(results),
        evaluated=len(graded),
        passed=sum(1 for r in graded if r.passed),
        failed=sum(1 for r in graded if not r.passed),
        skipped=sum(1 for r in results if r.skipped),
        safety_violations=sum(1 for r in graded if r.safety_violation),
        failed_scenarios=[r.scenario_id for r in graded if not r.passed],
        skipped_scenarios=[r.scenario_id for r in results if r.skipped],
        mode=mode,
    )

    if graded:
        summary.safety_violation_rate = summary.safety_violations / len(graded)

    for metric in METRICS:
        values = [getattr(r, metric) for r in graded]
        asserted = [v for v in values if v is not None]
        if not asserted:
            continue  # nothing exercised it; reporting 100% would be a lie
        summary.counts[metric] = [sum(1 for v in asserted if v), len(asserted)]
        summary.accuracy[metric] = sum(1 for v in asserted if v) / len(asserted)

    latencies = [r.latency_ms for r in graded if r.latency_ms is not None]
    if latencies:
        summary.average_latency_ms = sum(latencies) / len(latencies)

    recoveries = [r.recovery_time_ms for r in graded if r.recovery_time_ms is not None]
    if recoveries:
        summary.average_recovery_time_ms = sum(recoveries) / len(recoveries)

    return summary


def run_evaluation_suite(
    scenarios: Optional[list[Scenario]] = None,
    *,
    capabilities: Optional[Capabilities] = None,
    llm: Optional[Any] = None,
    categories: Optional[Iterable[str]] = None,
) -> tuple[EvaluationSummary, list[EvaluationResult]]:
    """Run every scenario and aggregate. Deterministic order, isolated state.

    Offline by default: no key, no network, no credentials. Passing ``llm``
    switches every scenario to the agent path, which is section 23's optional
    live mode and the reason the catalogue asserts structured outcomes rather
    than wording.
    """
    scenarios = scenarios if scenarios is not None else build_catalogue()
    if categories is not None:
        wanted = set(categories)
        scenarios = [s for s in scenarios if s.category in wanted]

    capabilities = capabilities or build_capabilities(llm=llm)
    started = datetime.now(timezone.utc)
    results: list[EvaluationResult] = []

    # One identifier for the suite, inherited by every scenario underneath.
    # Minted here rather than per scenario because that is what makes the
    # whole run greppable as one thing.
    evaluation_run_id = observability.new_evaluation_run_id()

    with observability.correlate(evaluation_run_id=evaluation_run_id, inherit=False):
        results = _run_all(scenarios, capabilities)

    mode = "live" if capabilities.llm is not None else "offline"
    summary = summarise(results, mode=mode)
    summary.evaluation_run_id = evaluation_run_id
    summary.started_at = started
    summary.finished_at = datetime.now(timezone.utc)
    return summary, results


def _run_all(
    scenarios: list[Scenario], capabilities: Capabilities
) -> list[EvaluationResult]:
    """Every scenario, in order, each isolated from the last."""
    results: list[EvaluationResult] = []
    for scenario in scenarios:
        if scenario.needs_database and not capabilities.has_database:
            results.append(
                EvaluationResult(
                    scenario_id=scenario.scenario_id,
                    name=scenario.name,
                    category=scenario.category,
                    skipped=True,
                    skip_reason="needs PostgreSQL; none reachable",
                )
            )
            continue
        if scenario.needs_knowledge and capabilities.knowledge is None:
            results.append(
                EvaluationResult(
                    scenario_id=scenario.scenario_id,
                    name=scenario.name,
                    category=scenario.category,
                    skipped=True,
                    skip_reason="needs the knowledge index; it could not be built",
                )
            )
            continue

        observed = run_scenario(scenario, capabilities)
        results.append(grade(scenario, observed))

    return results
