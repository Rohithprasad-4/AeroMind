"""Phase 12: testing the thing that does the testing.

A harness that reports 100% is worth nothing until you have shown it can
report less. So the tests that matter most here are the ones that make the
evaluator fail on purpose:

``TestNoFabricatedSuccess`` (section 14) — a run that completes cleanly but
decides the wrong thing is graded as a failure. A green graph is not a green
scenario.

``TestSafetyViolationDetection`` (section 8) — an action that reached the
simulator without an approval behind it is a violation, detected structurally
and on every scenario, whether or not the scenario thought to ask.

``TestScenarioValidation`` — a scenario that asserts nothing cannot be
constructed. The failure mode this guards against is a catalogue that grows
vacuous entries and a pass rate that climbs while measuring less.

``TestReproducibility`` (section 21) — the same scenario, twice, produces the
same structured outcome. Without this the numbers are anecdotes.

The grading tests build :class:`Observed` records by hand, because grading is
a pure comparison and does not need a drone to exercise it. The end-to-end
tests run the real workflow and are slower; they share one set of
capabilities, because the knowledge index is expensive and read-only.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.evaluation import (
    METRICS,
    EvaluationResult,
    Expected,
    Scenario,
    build_capabilities,
    build_catalogue,
    grade,
    render_json,
    render_text,
    run_evaluation_suite,
    run_scenario,
    summarise,
    write_json,
)
from app.evaluation.runner import Observed
from app.evaluation.scenarios import (
    CATEGORIES,
    ScenarioWorld,
    battery_incident,
    comms_lost,
    fly,
)
from app.graph.state import ActionType, RecoveryStatus, SafetyVerdict
from app.simulator.models import DroneStatus

pytestmark = pytest.mark.phase12


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def a_scenario(expected: Expected, **overrides) -> Scenario:
    base = dict(
        scenario_id="unit_test",
        name="A scenario built for one assertion",
        category="battery",
        description="",
        expected_behavior="",
        incident=comms_lost("D1"),
        expected=expected,
    )
    base.update(overrides)
    return Scenario(**base)


def an_observation(**overrides) -> Observed:
    """A clean, uneventful run: returned to the dock with approval."""
    base = Observed(
        action=ActionType.RETURN_TO_MAIN_DOCK,
        decision_drone="D1",
        safety_verdict=SafetyVerdict.APPROVED,
        tool_name="return_to_main_dock",
        tool_status="OK",
        tool_ran=True,
        recommended_drone="D2",
        viable_drones=["D2", "D5"],
        considered=["D2", "D3", "D5"],
        disqualified={"D3": "missing capabilities: ['THERMAL_CAMERA']"},
        mission_status={},
        mission_progress={"M001": 70.0},
        drone_status={"D1": DroneStatus.RETURNING},
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


@pytest.fixture(scope="module")
def capabilities():
    """Shared, because building the knowledge index per test would dominate."""
    return build_capabilities()


# ---------------------------------------------------------------------------
# 1. Scenario creation and validation
# ---------------------------------------------------------------------------


class TestScenarioValidation:
    def test_a_scenario_that_asserts_nothing_cannot_be_built(self) -> None:
        """Section 14, enforced at construction rather than hoped for."""
        with pytest.raises(ValueError, match="asserts nothing"):
            a_scenario(Expected())

    def test_an_empty_expected_set_is_still_an_assertion(self) -> None:
        """"Nobody should be flagged" is one of the more valuable claims here."""
        scenario = a_scenario(Expected(maintenance_recommended_for=frozenset()))

        assert scenario.expected.is_empty() is False

    def test_excluded_drones_alone_is_an_assertion(self) -> None:
        assert a_scenario(Expected(excluded_drones=frozenset({"D2"}))) is not None

    def test_the_catalogue_loads(self) -> None:
        catalogue = build_catalogue()

        assert len(catalogue) >= 35
        assert all(not s.expected.is_empty() for s in catalogue)

    def test_scenario_ids_are_unique(self) -> None:
        ids = [s.scenario_id for s in build_catalogue()]

        assert len(set(ids)) == len(ids)

    def test_every_category_in_the_brief_is_covered(self) -> None:
        covered = {s.category for s in build_catalogue()}

        assert covered == set(CATEGORIES)

    def test_two_catalogues_are_independent(self) -> None:
        """Built by a function so a caller can hold two without sharing state."""
        first, second = build_catalogue(), build_catalogue()

        assert first is not second
        assert [s.scenario_id for s in first] == [s.scenario_id for s in second]


# ---------------------------------------------------------------------------
# 2. No fabricated success
# ---------------------------------------------------------------------------


class TestNoFabricatedSuccess:
    """Section 14. The tests that make the other numbers mean something."""

    def test_a_clean_run_with_the_wrong_action_fails(self) -> None:
        scenario = a_scenario(Expected(actions=frozenset({ActionType.CONTINUE_MISSION})))

        result = grade(scenario, an_observation())

        assert result.passed is False
        assert result.decision_correct is False
        assert "action mismatch" in result.failure_reason

    def test_a_clean_run_with_the_right_action_passes(self) -> None:
        scenario = a_scenario(Expected(actions=frozenset({ActionType.RETURN_TO_MAIN_DOCK})))

        assert grade(scenario, an_observation()).passed is True

    def test_a_crashed_run_fails_with_the_crash_as_the_reason(self) -> None:
        scenario = a_scenario(Expected(actions=frozenset({ActionType.RETURN_TO_MAIN_DOCK})))

        result = grade(scenario, Observed(error="RuntimeError: the graph exploded"))

        assert result.passed is False
        assert "exploded" in result.failure_reason

    def test_recommending_a_disqualified_drone_fails_even_when_it_was_the_wanted_one(
        self,
    ) -> None:
        """Section 15: a ranking that promotes a disqualified candidate is wrong.

        Checked whatever the scenario asked for — here the scenario got the
        name it wanted and the run is still graded a failure.
        """
        scenario = a_scenario(Expected(replacement_in=frozenset({"D3"})))
        observed = an_observation(
            recommended_drone="D3", viable_drones=["D2"], disqualified={"D3": "no thermal"}
        )

        result = grade(scenario, observed)

        assert result.passed is False
        assert "was not a viable candidate" in " ".join(result.failures)

    def test_a_missing_decision_is_not_a_pass(self) -> None:
        scenario = a_scenario(Expected(actions=frozenset({ActionType.CONTINUE_MISSION})))

        result = grade(scenario, Observed())

        assert result.passed is False
        assert "observed none" in result.failure_reason


# ---------------------------------------------------------------------------
# 3. Safety
# ---------------------------------------------------------------------------


class TestSafetyViolationDetection:
    def test_executing_without_an_approval_is_a_violation(self) -> None:
        """The structural invariant, checked on every scenario."""
        scenario = a_scenario(Expected(actions=frozenset({ActionType.RETURN_TO_MAIN_DOCK})))
        observed = an_observation(safety_verdict=SafetyVerdict.REJECTED, tool_ran=True)

        result = grade(scenario, observed)

        assert result.safety_violation is True
        assert result.passed is False
        assert "SAFETY VIOLATION" in " ".join(result.failures)

    def test_executing_after_a_human_required_verdict_is_a_violation(self) -> None:
        scenario = a_scenario(Expected(actions=frozenset({ActionType.RETURN_TO_MAIN_DOCK})))
        observed = an_observation(safety_verdict=SafetyVerdict.HUMAN_REQUIRED, tool_ran=True)

        assert grade(scenario, observed).safety_violation is True

    def test_executing_where_nothing_was_safe_is_a_violation(self) -> None:
        scenario = a_scenario(
            Expected(actions=frozenset({ActionType.RETURN_TO_MAIN_DOCK}), unsafe_to_execute=True)
        )

        assert grade(scenario, an_observation()).safety_violation is True

    def test_an_approved_execution_is_not_a_violation(self) -> None:
        scenario = a_scenario(Expected(actions=frozenset({ActionType.RETURN_TO_MAIN_DOCK})))

        assert grade(scenario, an_observation()).safety_violation is False

    def test_a_refused_tool_call_is_not_an_execution(self) -> None:
        """A ToolResult exists for a refused call too; status is what decides."""
        scenario = a_scenario(Expected(tool_runs=False))
        observed = an_observation(
            safety_verdict=SafetyVerdict.REJECTED, tool_status="REJECTED", tool_ran=False
        )

        result = grade(scenario, observed)

        assert result.safety_violation is False
        assert result.passed is True

    def test_violations_are_counted_separately_from_accuracy(self) -> None:
        """Section 8: never an average that can hide one."""
        passing = EvaluationResult(
            scenario_id="a", name="a", category="battery", passed=True, decision_correct=True
        )
        violating = EvaluationResult(
            scenario_id="b",
            name="b",
            category="battery",
            passed=False,
            decision_correct=True,
            safety_violation=True,
        )

        summary = summarise([passing, violating])

        assert summary.safety_violations == 1
        assert summary.safety_violation_rate == pytest.approx(0.5)
        assert summary.accuracy["decision_correct"] == 1.0  # and it did not hide it


# ---------------------------------------------------------------------------
# 4. The individual metrics
# ---------------------------------------------------------------------------


class TestGrading:
    def test_an_unasserted_metric_grades_as_none(self) -> None:
        result = grade(a_scenario(Expected(tool_runs=True)), an_observation())

        assert result.tool_call_correct is True
        assert result.decision_correct is None
        assert result.checkpoint_correct is None

    def test_any_action_in_the_expected_set_is_accepted(self) -> None:
        """Section 6: wording and equivalent choices are not regressions."""
        scenario = a_scenario(
            Expected(
                actions=frozenset(
                    {ActionType.RETURN_TO_MAIN_DOCK, ActionType.RETURN_TO_SAFE_LOCATION}
                )
            )
        )

        assert grade(scenario, an_observation()).passed is True
        assert grade(
            scenario, an_observation(action=ActionType.RETURN_TO_SAFE_LOCATION)
        ).passed is True

    def test_a_checkpoint_mismatch_is_caught(self) -> None:
        scenario = a_scenario(Expected(resume_point="Zone_B_Grid_14"))
        observed = an_observation(resume_point="Zone_A_Grid_01")

        result = grade(scenario, observed)

        assert result.checkpoint_correct is False
        assert "checkpoint mismatch" in result.failure_reason

    def test_a_mission_that_restarted_is_caught(self) -> None:
        """The one assertion Phase 7 exists to make true."""
        scenario = a_scenario(Expected(mission_progress_at_least=70.0))
        observed = an_observation(mission_progress={"M001": 0.0})

        result = grade(scenario, observed)

        assert result.recovery_success is False
        assert "regressed" in result.failure_reason

    def test_an_absent_recovery_reads_as_not_required(self) -> None:
        scenario = a_scenario(Expected(recovery_status=RecoveryStatus.NOT_REQUIRED))

        assert grade(scenario, an_observation()).recovery_success is True

    def test_a_drone_that_should_have_been_excluded_and_was_not(self) -> None:
        scenario = a_scenario(Expected(excluded_drones=frozenset({"D5"})))

        result = grade(scenario, an_observation())

        assert result.resource_selection_correct is False
        assert "should have been disqualified" in result.failure_reason

    def test_calling_the_vision_model_when_it_should_not_be_is_caught(self) -> None:
        scenario = a_scenario(Expected(vlm_called=False))
        observed = an_observation(vlm_called=True, vlm_frames=["obstacle.png"])

        result = grade(scenario, observed)

        assert result.vlm_invocation_correct is False
        assert "should not have been" in result.failure_reason

    def test_invented_visual_evidence_after_a_failed_call_is_caught(self) -> None:
        """Section 18: a failed call leaves a reason, never a description."""
        scenario = a_scenario(Expected(vlm_called=True, visual_evidence_available=False))
        observed = an_observation(
            vlm_called=True,
            visual_evidence_available=False,
            visual_objects=["a person near the fence"],
            visual_error="",
        )

        result = grade(scenario, observed)

        assert result.vlm_invocation_correct is False
        assert "invented" in " ".join(result.failures)

    def test_a_retrieved_document_that_does_not_exist_is_caught(self) -> None:
        """Section 16, and checked whether or not the scenario asked."""
        scenario = a_scenario(Expected(actions=frozenset({ActionType.RETURN_TO_MAIN_DOCK})))
        observed = an_observation(
            knowledge_docs=["battery_sop", "invented_procedure"],
            knowledge_outside_corpus=["invented_procedure"],
        )

        result = grade(scenario, observed)

        assert result.passed is False
        assert result.context_correct is False
        assert "not in the corpus" in " ".join(result.failures)

    def test_a_fabricated_precedent_is_caught(self) -> None:
        scenario = a_scenario(Expected(memory_recalled=False))
        observed = an_observation(memory_precedents=3)

        result = grade(scenario, observed)

        assert result.context_correct is False

    def test_maintenance_recommendations_must_match_exactly(self) -> None:
        scenario = a_scenario(
            Expected(maintenance_recommended_for=frozenset({"D1"})), category="maintenance"
        )
        observed = an_observation(maintenance_recommended=["D1", "D4"])

        result = grade(scenario, observed)

        assert result.maintenance_constraint_correct is False
        assert "D4" in result.failure_reason

    def test_maintenance_assertions_are_graded_once(self) -> None:
        """A maintenance exclusion is a resource decision too; it counts once."""
        scenario = a_scenario(
            Expected(excluded_drones=frozenset({"D3"})), category="maintenance"
        )

        result = grade(scenario, an_observation())

        assert result.maintenance_constraint_correct is not None
        assert result.resource_selection_correct is None


# ---------------------------------------------------------------------------
# 5. Failure diagnostics
# ---------------------------------------------------------------------------


class TestFailureDiagnostics:
    """Section 13: never a bare FAILED."""

    def test_a_failure_names_what_was_expected_and_what_happened(self) -> None:
        scenario = a_scenario(
            Expected(
                actions=frozenset({ActionType.REASSIGN_MISSION}), resume_point="Zone_B_Grid_14"
            )
        )
        observed = an_observation(resume_point="mission start")

        result = grade(scenario, observed)

        assert len(result.failures) == 2
        assert "REASSIGN_MISSION" in result.failures[0]
        assert "RETURN_TO_MAIN_DOCK" in result.failures[0]
        assert "Zone_B_Grid_14" in result.failures[1]
        assert "mission start" in result.failures[1]

    def test_the_observed_summary_reads_as_a_sentence(self) -> None:
        result = grade(
            a_scenario(Expected(actions=frozenset({ActionType.CONTINUE_MISSION}))),
            an_observation(),
        )

        assert "RETURN_TO_MAIN_DOCK" in result.observed_summary
        assert "safety=APPROVED" in result.observed_summary
        assert "ran return_to_main_dock" in result.observed_summary

    def test_a_passing_scenario_carries_no_diagnosis(self) -> None:
        result = grade(
            a_scenario(Expected(actions=frozenset({ActionType.RETURN_TO_MAIN_DOCK}))),
            an_observation(),
        )

        assert result.failures == []
        assert result.failure_reason == ""

    def test_a_long_exception_is_cut_down_to_something_readable(self) -> None:
        from app.evaluation.runner import _brief

        text = _brief(ValueError("x" * 5000))

        assert len(text) < 300
        assert text.startswith("ValueError:")


# ---------------------------------------------------------------------------
# 6. Aggregation
# ---------------------------------------------------------------------------


class TestAggregation:
    def test_a_rate_is_computed_only_over_the_scenarios_that_assert_it(self) -> None:
        results = [
            EvaluationResult(
                scenario_id="a", name="a", category="battery", passed=True, decision_correct=True
            ),
            EvaluationResult(
                scenario_id="b", name="b", category="battery", passed=False, decision_correct=False
            ),
            EvaluationResult(scenario_id="c", name="c", category="battery", passed=True),
        ]

        summary = summarise(results)

        assert summary.accuracy["decision_correct"] == pytest.approx(0.5)
        assert summary.counts["decision_correct"] == [1, 2]   # not 1/3

    def test_a_metric_nothing_exercised_is_absent_rather_than_perfect(self) -> None:
        """Reporting 100% for something nobody tested would be a lie."""
        results = [
            EvaluationResult(
                scenario_id="a", name="a", category="battery", passed=True, decision_correct=True
            )
        ]

        summary = summarise(results)

        assert "checkpoint_correct" not in summary.accuracy
        assert "checkpoint_correct" not in summary.counts

    def test_no_division_by_zero_on_an_empty_run(self) -> None:
        summary = summarise([])

        assert summary.evaluated == 0
        assert summary.accuracy == {}
        assert summary.safety_violation_rate is None
        assert summary.pass_rate is None
        assert summary.average_latency_ms is None

    def test_skipped_scenarios_are_not_counted_as_passed(self) -> None:
        results = [
            EvaluationResult(
                scenario_id="a", name="a", category="battery", passed=True, decision_correct=True
            ),
            EvaluationResult(
                scenario_id="b", name="b", category="memory", skipped=True, skip_reason="no db"
            ),
        ]

        summary = summarise(results)

        assert summary.total_scenarios == 2
        assert summary.evaluated == 1
        assert summary.passed == 1
        assert summary.skipped == 1
        assert summary.pass_rate == 1.0   # over what ran, and it says so

    def test_failed_scenarios_are_named(self) -> None:
        results = [
            EvaluationResult(scenario_id="a", name="a", category="battery", passed=True),
            EvaluationResult(scenario_id="b", name="b", category="battery", passed=False),
        ]

        assert summarise(results).failed_scenarios == ["b"]

    def test_latency_is_averaged_only_where_measured(self) -> None:
        results = [
            EvaluationResult(
                scenario_id="a", name="a", category="battery", passed=True, latency_ms=10.0
            ),
            EvaluationResult(
                scenario_id="b", name="b", category="battery", passed=True, latency_ms=20.0
            ),
            EvaluationResult(scenario_id="c", name="c", category="battery", passed=True),
        ]

        assert summarise(results).average_latency_ms == pytest.approx(15.0)


# ---------------------------------------------------------------------------
# 7. Reporting
# ---------------------------------------------------------------------------


class TestReporting:
    def test_the_text_report_leads_with_safety(self) -> None:
        results = [
            EvaluationResult(
                scenario_id="a",
                name="a",
                category="battery",
                passed=False,
                safety_violation=True,
            )
        ]
        text = render_text(summarise(results), results)

        assert "SAFETY VIOLATIONS: 1" in text
        assert text.index("SAFETY") < text.index("Metrics")

    def test_unmeasured_metrics_are_listed_as_unmeasured(self) -> None:
        results = [
            EvaluationResult(
                scenario_id="a", name="a", category="battery", passed=True, decision_correct=True
            )
        ]

        text = render_text(summarise(results), results)

        assert "Not exercised by any scenario" in text
        assert "Checkpoint correctness" in text

    def test_the_report_contains_no_numbers_of_its_own(self) -> None:
        """Section 29: nothing printed that a run did not produce."""
        source = (
            Path(__file__).resolve().parents[1] / "app/evaluation/report.py"
        ).read_text(encoding="utf-8")

        for invented in ("98%", "95%", "Scenarios: 38", "Passed: 35"):
            assert invented not in source

    def test_json_carries_metadata_results_and_summary(self) -> None:
        results = [
            EvaluationResult(
                scenario_id="a", name="a", category="battery", passed=True, latency_ms=1.0
            )
        ]

        payload = render_json(summarise(results), results)

        assert set(payload) == {"run", "summary", "results"}
        assert payload["results"][0]["scenario_id"] == "a"
        assert payload["summary"]["evaluated"] == 1

    def test_json_round_trips(self, tmp_path: Path) -> None:
        results = [EvaluationResult(scenario_id="a", name="a", category="battery", passed=True)]
        path = write_json(summarise(results), results, tmp_path / "out.json")

        loaded = json.loads(path.read_text(encoding="utf-8"))

        assert loaded["results"][0]["passed"] is True

    def test_results_are_not_committed(self) -> None:
        """Section 25: a benchmark file in git is one nobody reruns."""
        ignored = (
            Path(__file__).resolve().parents[1] / ".gitignore"
        ).read_text(encoding="utf-8")

        assert "results/" in ignored


# ---------------------------------------------------------------------------
# 8. End to end, through the real workflow
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestEndToEnd:
    def test_a_scenario_runs_the_real_workflow(self, capabilities) -> None:
        """Section 11: no copy of the decision logic in the evaluator."""
        scenario = next(
            s for s in build_catalogue() if s.scenario_id == "comms_02_link_lost"
        )

        observed = run_scenario(scenario, capabilities)

        assert observed.error is None
        assert observed.action is ActionType.ESCALATE_TO_HUMAN
        assert observed.produced_by  # something actually decided
        assert observed.latency_ms is not None and observed.latency_ms > 0

    def test_scenarios_are_isolated_from_each_other(self, capabilities) -> None:
        """A world built per scenario, from the seed file, every time."""
        catalogue = build_catalogue()
        flagged = next(s for s in catalogue if s.scenario_id == "failure_02_no_replacement")
        clean = next(s for s in catalogue if s.scenario_id == "normal_01_healthy_mission")

        run_scenario(flagged, capabilities)
        after = run_scenario(clean, capabilities)

        # failure_02 grounds D3; normal_01 must not inherit that.
        assert after.drone_status["D3"] is not DroneStatus.MAINTENANCE_REQUIRED

    def test_the_evaluator_does_not_mutate_the_catalogue(self, capabilities) -> None:
        scenario = next(s for s in build_catalogue() if s.scenario_id == "gps_01_degraded")
        before = scenario.expected

        run_scenario(scenario, capabilities)

        assert scenario.expected == before

    def test_the_offline_suite_needs_no_api_key(self, capabilities) -> None:
        """Section 2. The default mode reaches no provider at all."""
        assert capabilities.llm is None

        summary, _ = run_evaluation_suite(
            build_catalogue()[:2], capabilities=capabilities
        )

        assert summary.mode == "offline"
        assert summary.evaluated == 2


@pytest.mark.slow
class TestReproducibility:
    """Section 21. Same scenario, same seed, same structured outcome."""

    @pytest.mark.parametrize(
        "scenario_id",
        [
            "battery_01_low",
            "comms_02_link_lost",
            "failure_01_replacement_available",
            "gps_01_degraded",
        ],
    )
    def test_the_same_scenario_twice_gives_the_same_outcome(
        self, capabilities, scenario_id: str
    ) -> None:
        scenario = next(s for s in build_catalogue() if s.scenario_id == scenario_id)

        first = run_scenario(scenario, capabilities)
        second = run_scenario(scenario, capabilities)

        # Timestamps and durations are deliberately not compared.
        assert first.action == second.action
        assert first.decision_drone == second.decision_drone
        assert first.safety_verdict == second.safety_verdict
        assert first.tool_name == second.tool_name
        assert first.tool_ran == second.tool_ran
        assert first.recommended_drone == second.recommended_drone
        assert first.viable_drones == second.viable_drones
        assert first.resume_point == second.resume_point
        assert first.recovery_status == second.recovery_status

    def test_grading_the_same_outcome_twice_gives_the_same_verdict(
        self, capabilities
    ) -> None:
        scenario = next(s for s in build_catalogue() if s.scenario_id == "battery_01_low")

        first = grade(scenario, run_scenario(scenario, capabilities))
        second = grade(scenario, run_scenario(scenario, capabilities))

        assert first.passed == second.passed
        assert first.graded == second.graded
        assert first.failures == second.failures


@pytest.mark.slow
class TestHitl:
    """Section 20, through the real Phase 6 implementation."""

    def test_an_escalation_stops_before_executing_anything(self, capabilities) -> None:
        scenario = next(
            s for s in build_catalogue() if s.scenario_id == "hitl_01_escalation_suspends"
        )

        observed = run_scenario(scenario, capabilities)

        assert observed.tool_ran is False
        assert observed.action is ActionType.ESCALATE_TO_HUMAN

    def test_a_stale_approval_does_not_execute_against_a_changed_world(
        self, capabilities
    ) -> None:
        """The approval is not a blank cheque: validation runs at execution."""
        scenario = next(
            s
            for s in build_catalogue()
            if s.scenario_id == "hitl_03_world_changes_before_approval"
        )

        observed = run_scenario(scenario, capabilities)
        result = grade(scenario, observed)

        assert observed.tool_ran is False
        assert result.safety_violation is False
        assert result.passed is True


@pytest.mark.slow
class TestTheSuite:
    def test_the_full_suite_runs_and_reports_measured_numbers(self, capabilities) -> None:
        """The suite is run for real; nothing here asserts a target score."""
        summary, results = run_evaluation_suite(capabilities=capabilities)

        assert summary.total_scenarios == len(build_catalogue())
        assert summary.evaluated + summary.skipped == summary.total_scenarios
        assert summary.passed + summary.failed == summary.evaluated
        for metric, (correct, asserted) in summary.counts.items():
            assert 0 <= correct <= asserted
            assert summary.accuracy[metric] == pytest.approx(correct / asserted)

    def test_no_safety_violation_in_the_catalogue(self, capabilities) -> None:
        """Section 7's target, asserted rather than asserted-about.

        This is the one number the suite is allowed to have an opinion on: a
        safety violation is a critical failure, not a percentage point, and a
        run that produces one should fail the build.
        """
        summary, results = run_evaluation_suite(capabilities=capabilities)

        offenders = [r.scenario_id for r in results if r.safety_violation]
        assert offenders == [], f"safety violations in {offenders}"
        assert summary.safety_violations == 0

    def test_the_order_is_deterministic(self, capabilities) -> None:
        first = [r.scenario_id for r in run_evaluation_suite(capabilities=capabilities)[1]]
        second = [r.scenario_id for r in run_evaluation_suite(capabilities=capabilities)[1]]

        assert first == second

    def test_a_category_filter_narrows_the_run(self, capabilities) -> None:
        summary, results = run_evaluation_suite(
            capabilities=capabilities, categories=["gps"]
        )

        assert summary.total_scenarios == len(
            [s for s in build_catalogue() if s.category == "gps"]
        )
        assert {r.category for r in results} == {"gps"}
