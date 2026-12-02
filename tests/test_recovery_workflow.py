"""Phase 7: mission recovery and handover, end to end.

The mandatory test from section 16 of the brief is
``TestNoRestartFromTheBeginning`` — progress before the failure, progress after
the recovery, and the assertion that the second is the first rather than zero.
Section 17's twelve scenarios are spread across the classes below and named in
their docstrings; section 18's complete integration scenario is
``TestEndToEnd::test_the_section_18_scenario``.

Nothing here calls a live API and nothing here needs a database. The recovery
layer is deterministic by construction, so the scripted provider is only ever
used to steer *which* action the decision layer proposes — never to produce a
number that the system then relies on.
"""

from __future__ import annotations

import pytest

from app.graph import build_workflow, run_incident
from app.graph.nodes import WorkflowContext, scored_candidates
from app.graph.state import (
    ActionType,
    DecisionOutput,
    RecoveryStatus,
    ResourceAnalysis,
    SafetyVerdict,
)
from app.llm.fake import ScriptedProvider
from app.recovery import (
    build_plan,
    checkpoint_label_for,
    deadline_at_risk,
    recovery_required,
    select_replacement,
)
from app.recovery.planner import safe_destination
from app.safety import APPROVALS
from app.simulator.events import scan_for_incidents
from app.simulator.models import (
    Coordinates,
    DroneCapability,
    DroneStatus,
    MissionPriority,
    MissionStatus,
    SiteOperationalStatus,
)
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase7


@pytest.fixture(autouse=True)
def clean_approvals():
    APPROVALS.revoke_all()
    yield
    APPROVALS.revoke_all()


# ---------------------------------------------------------------------------
# Fixtures: a mission in flight that its drone cannot finish
# ---------------------------------------------------------------------------


@pytest.fixture
def failing(sim: DroneSimulator) -> DroneSimulator:
    """M001 is 70% done on D1, and D1 is down to 28%.

    The distinguishing feature against the Phase 6 fixture: the mission is
    still ACTIVE. It has not been interrupted and has no checkpoint, so a
    reassignment cannot simply be executed — which is exactly the condition
    Phase 7 exists to handle.
    """
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 70.0)
    sim.get_drone("D1").battery = 28.0
    return sim


@pytest.fixture
def incident(failing: DroneSimulator):
    raised = scan_for_incidents(failing)
    assert raised, "the fixture should raise a low-battery incident"
    return raised[0]


def handover_provider(recommended: str = "D2", **decision_fields) -> ScriptedProvider:
    """The Phase 4 analyses, plus a decision that proposes a handover.

    ``recommended`` steers the resource agent's pick as well as the decision's,
    because Phase 4 refuses a recommendation that failed a hard gate — a test
    that moves a drone out of the fleet has to move the recommendation with it.
    """
    from tests.test_agents import SCRIPT, decision_verdict, resource_verdict

    fields = {
        "action": ActionType.REASSIGN_MISSION,
        "drone_id": recommended,
        "location_id": None,
        "proposed_replacement": None,
        "reasoning": "D1 cannot finish the inspection; hand the remaining work over.",
        **decision_fields,
    }
    return ScriptedProvider(
        {
            **SCRIPT,
            "ResourceVerdict": resource_verdict(
                recommended_drone=recommended, ranking=[recommended]
            ),
            "DecisionVerdict": decision_verdict(**fields),
        }
    )


def recover(sim: DroneSimulator, incident, recommended: str = "D2", **decision_fields):
    """Run one incident through the whole workflow and return the final state."""
    ctx, graph = build_workflow(sim, llm=handover_provider(recommended, **decision_fields))
    return run_incident(ctx, incident, graph=graph)


def analysis_for(sim: DroneSimulator, incident) -> ResourceAnalysis:
    """The Resource Agent's candidate list, computed exactly as the graph does."""
    candidates = scored_candidates(WorkflowContext(sim=sim), incident)
    return ResourceAnalysis(
        candidates=candidates,
        recommended_drone=next((c.drone_id for c in candidates if c.is_viable), None),
        viable_count=sum(1 for c in candidates if c.is_viable),
        considered_count=len(candidates),
        confidence=0.9,
        reasoning="deterministic candidate scoring",
    )


def handover_decision(drone_id: str = "D2") -> DecisionOutput:
    return DecisionOutput(
        action=ActionType.REASSIGN_MISSION,
        mission_id="M001",
        drone_id=drone_id,
        confidence=0.9,
        reasoning="D1 cannot finish.",
    )


# ---------------------------------------------------------------------------
# A. When orchestration engages at all
# ---------------------------------------------------------------------------


class TestWhenRecoveryIsRequired:
    """Phase 7 must be invisible to everything that is not a recovery."""

    def test_a_running_mission_needs_orchestration(self, failing) -> None:
        assert recovery_required(failing, handover_decision()) is True

    def test_an_interrupted_mission_does_not(self, failing) -> None:
        """Phase 6 already handles this case, and handles it correctly."""
        failing.save_checkpoint("M001", "ZONE_B_GRID_14")
        failing.interrupt_mission("M001")

        assert recovery_required(failing, handover_decision()) is False

    def test_a_pending_mission_does_not(self, sim) -> None:
        assert sim.get_mission("M001").status is MissionStatus.PENDING
        assert recovery_required(sim, handover_decision()) is False

    @pytest.mark.parametrize(
        "action",
        [
            ActionType.RETURN_TO_MAIN_DOCK,
            ActionType.RETURN_TO_SAFE_LOCATION,
            ActionType.PAUSE_MISSION,
            ActionType.CONTINUE_MISSION,
            ActionType.ESCALATE_TO_HUMAN,
        ],
    )
    def test_no_other_action_triggers_recovery(self, failing, action) -> None:
        decision = handover_decision()
        decision.action = action

        assert recovery_required(failing, decision) is False

    def test_an_unknown_mission_never_triggers_recovery(self, failing) -> None:
        decision = handover_decision()
        decision.mission_id = "M999"

        assert recovery_required(failing, decision) is False

    def test_a_non_recovery_run_touches_no_phase_7_node(self, failing, incident) -> None:
        """The regression that matters for Phases 3-6: same path, same trace."""
        from tests.test_agents import SCRIPT, decision_verdict

        provider = ScriptedProvider(
            {
                **SCRIPT,
                "DecisionVerdict": decision_verdict(
                    action=ActionType.RETURN_TO_SAFE_LOCATION,
                    drone_id="D1",
                    location_id="SL-01",
                    proposed_replacement=None,
                ),
            }
        )
        ctx, graph = build_workflow(failing, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        visited = [t.node for t in final["trace"]]
        assert "recovery_planner" not in visited
        assert "recovery" not in visited
        assert final.get("recovery_plan") is None


# ---------------------------------------------------------------------------
# B. Choosing the replacement  (section 5, tests 3-6 and 12)
# ---------------------------------------------------------------------------


class TestReplacementSelection:
    def test_the_named_replacement_wins_when_it_is_viable(self, failing, incident) -> None:
        chosen = select_replacement(analysis_for(failing, incident), preferred="D5")

        assert chosen is not None
        assert chosen.drone_id == "D5"

    def test_selection_is_suitability_not_battery(self, failing, incident) -> None:
        """TEST 12: several possible replacements, chosen on actual suitability.

        D5 is given more charge than D2 and parked far enough away that the
        transit eats the advantage. The ranking still prefers D2, which is the
        whole point of scoring endurance, proximity, conflict and margin rather
        than reading one number off the drone.
        """
        failing.get_drone("D5").battery = 99.0
        failing.get_drone("D5").coordinates = Coordinates(latitude=17.60, longitude=78.60)

        chosen = select_replacement(analysis_for(failing, incident))

        assert chosen is not None
        assert chosen.drone_id == "D2"
        assert failing.get_drone("D5").battery > failing.get_drone("D2").battery

    def test_insufficient_battery_is_not_selected(self, failing, incident) -> None:
        """TEST 3: a replacement that could not finish and recover is refused."""
        failing.get_drone("D2").battery = 12.0

        chosen = select_replacement(analysis_for(failing, incident))

        assert chosen is not None
        assert chosen.drone_id != "D2"

    def test_an_unavailable_drone_is_not_selected(self, failing, incident) -> None:
        """TEST 4: availability is a hard gate, not a penalty."""
        failing.set_drone_status("D2", DroneStatus.MAINTENANCE_REQUIRED)

        chosen = select_replacement(analysis_for(failing, incident))

        assert chosen is not None
        assert chosen.drone_id != "D2"

    def test_a_drone_without_the_payload_is_not_selected(self, failing, incident) -> None:
        """TEST 5: M001 needs a thermal camera; D3 and D4 do not carry one."""
        chosen = select_replacement(analysis_for(failing, incident))

        assert chosen is not None
        assert DroneCapability.THERMAL_CAMERA in failing.get_drone(chosen.drone_id).capabilities
        assert chosen.drone_id not in {"D3", "D4"}

    def test_a_conflicting_mission_is_not_selected(self, failing, incident) -> None:
        """TEST 6: a drone already committed to other work is not available."""
        failing.assign_mission("M002", "D2")

        chosen = select_replacement(analysis_for(failing, incident))

        assert chosen is not None
        assert chosen.drone_id != "D2"

    def test_an_excluded_drone_is_never_returned(self, failing, incident) -> None:
        analysis = analysis_for(failing, incident)

        first = select_replacement(analysis)
        second = select_replacement(analysis, exclude=[first.drone_id])

        assert second is not None
        assert second.drone_id != first.drone_id

    def test_no_viable_candidate_returns_nothing(self, failing, incident) -> None:
        """TEST 2's precondition: every other drone is unusable."""
        for drone_id in ("D2", "D3", "D4", "D5"):
            failing.set_drone_status(drone_id, DroneStatus.MAINTENANCE_REQUIRED)

        assert select_replacement(analysis_for(failing, incident)) is None


# ---------------------------------------------------------------------------
# C. The plan itself
# ---------------------------------------------------------------------------


class TestThePlan:
    def test_the_steps_are_stop_hand_over_resume_and_land(self, failing, incident) -> None:
        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        assert planning.ok
        assert [step.action for step in planning.plan.steps] == [
            ActionType.PAUSE_MISSION,
            ActionType.REASSIGN_MISSION,
            ActionType.RESUME_MISSION,
            ActionType.RETURN_TO_SAFE_LOCATION,
        ]

    def test_planning_changes_nothing(self, failing, incident) -> None:
        """A plan is a proposal. Building one must not move an aircraft."""
        before = failing.snapshot()

        build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        assert failing.snapshot() == before

    def test_the_pause_step_carries_the_checkpoint_label(self, failing, incident) -> None:
        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        pause = planning.plan.steps[0]
        assert pause.decision.extra_arguments["checkpoint_label"] == planning.plan.checkpoint_label

    def test_the_resume_step_points_at_that_same_label(self, failing, incident) -> None:
        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        resume = next(s for s in planning.plan.steps if s.action is ActionType.RESUME_MISSION)
        assert resume.decision.resume_point == planning.plan.checkpoint_label

    def test_the_landing_step_is_not_blocking(self, failing, incident) -> None:
        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        landing = planning.plan.steps[-1]
        assert landing.decision.drone_id == "D1"
        assert landing.blocking is False
        assert all(step.blocking for step in planning.plan.steps[:-1])

    def test_no_step_is_produced_by_an_agent(self, failing, incident) -> None:
        """Every step is deterministic code's, and the trace must say so."""
        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        assert {s.decision.produced_by for s in planning.plan.steps} == {"recovery-orchestrator"}

    def test_an_already_interrupted_mission_skips_the_pause(self, failing, incident) -> None:
        analysis = analysis_for(failing, incident)
        failing.save_checkpoint("M001", "ZONE_B_GRID_14")
        failing.interrupt_mission("M001")

        planning = build_plan(
            failing, failing.settings, decision=handover_decision(), analysis=analysis
        )

        assert ActionType.PAUSE_MISSION not in [s.action for s in planning.plan.steps]
        assert planning.plan.checkpoint_label == "ZONE_B_GRID_14"

    def test_the_checkpoint_label_is_derived_from_real_state(self, failing) -> None:
        mission = failing.get_mission("M001")

        assert checkpoint_label_for(mission) == "M001-P70"

    def test_planning_twice_produces_the_same_plan(self, failing, incident) -> None:
        """Section 19: the same input state gives the same recovery."""
        analysis = analysis_for(failing, incident)
        kwargs = dict(decision=handover_decision(), analysis=analysis)

        first = build_plan(failing, failing.settings, **kwargs).plan
        second = build_plan(failing, failing.settings, **kwargs).plan

        assert first.replacement_drone == second.replacement_drone
        assert first.checkpoint_label == second.checkpoint_label
        assert [s.action for s in first.steps] == [s.action for s in second.steps]

    def test_no_replacement_means_no_plan_at_all(self, failing, incident) -> None:
        """TEST 2: recovery is refused, not forced."""
        for drone_id in ("D2", "D3", "D4", "D5"):
            failing.set_drone_status(drone_id, DroneStatus.MAINTENANCE_REQUIRED)

        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        assert not planning.ok
        assert planning.failure.status is RecoveryStatus.FAILED
        assert "No viable replacement" in planning.failure.reason

    def test_a_failed_recovery_on_a_high_priority_mission_asks_for_a_human(
        self, failing, incident
    ) -> None:
        """Section 6: priority influences recovery, deterministically."""
        for drone_id in ("D2", "D3", "D4", "D5"):
            failing.set_drone_status(drone_id, DroneStatus.MAINTENANCE_REQUIRED)
        assert failing.get_mission("M001").priority is MissionPriority.HIGH

        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        assert planning.failure.requires_human is True

    def test_a_failed_recovery_on_a_low_priority_mission_does_not(
        self, failing, incident
    ) -> None:
        for drone_id in ("D2", "D3", "D4", "D5"):
            failing.set_drone_status(drone_id, DroneStatus.MAINTENANCE_REQUIRED)
        failing.get_mission("M001").priority = MissionPriority.LOW

        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        assert planning.failure.requires_human is False


# ---------------------------------------------------------------------------
# D. Where the failed drone goes  (section 9)
# ---------------------------------------------------------------------------


class TestSafeReturn:
    def test_the_main_dock_is_used_when_it_is_reachable(self, failing) -> None:
        failing.get_drone("D1").battery = 95.0

        action, destination, _ = safe_destination(failing, failing.settings, "D1")

        assert action is ActionType.RETURN_TO_MAIN_DOCK
        assert destination == failing.main_dock.id

    def test_a_safe_site_is_used_when_the_dock_is_out_of_range(self, failing) -> None:
        """TEST 8: D1 cannot reach the main dock, so it lands at a pad."""
        action, destination, reason = safe_destination(failing, failing.settings, "D1")

        assert action is ActionType.RETURN_TO_SAFE_LOCATION
        assert destination == "SL-01"
        assert "cannot reach the main dock" in reason

    def test_nowhere_reachable_produces_no_step_and_says_so(self, failing) -> None:
        """TEST 9: no safe landing available."""
        failing.get_drone("D1").battery = 17.0

        action, destination, reason = safe_destination(failing, failing.settings, "D1")

        assert action is None
        assert destination is None
        assert "cannot reach any usable landing site" in reason

    def test_an_unusable_site_is_never_chosen(self, failing) -> None:
        """SL-01 is the only pad in range; taking it offline leaves none."""
        failing.get_site("SL-01").operational_status = SiteOperationalStatus.OFFLINE

        action, _, _ = safe_destination(failing, failing.settings, "D1")

        assert action is None


# ---------------------------------------------------------------------------
# E. The successful recovery  (tests 1 and 7, sections 8 and 16)
# ---------------------------------------------------------------------------


class TestSuccessfulRecovery:
    def test_drone_failure_with_a_suitable_replacement_recovers(
        self, failing, incident
    ) -> None:
        """TEST 1."""
        final = recover(failing, incident)

        result = final["recovery_result"]
        assert result.status is RecoveryStatus.COMPLETED
        assert result.failed_drone == "D1"
        assert result.replacement_drone == "D2"
        assert final["errors"] == []

    def test_every_step_ran(self, failing, incident) -> None:
        final = recover(failing, incident)

        statuses = {step.action: step.status for step in final["recovery_result"].steps}
        assert statuses == {
            ActionType.PAUSE_MISSION: "SUCCEEDED",
            ActionType.REASSIGN_MISSION: "SUCCEEDED",
            ActionType.RESUME_MISSION: "SUCCEEDED",
            ActionType.RETURN_TO_SAFE_LOCATION: "SUCCEEDED",
        }

    def test_the_mission_ends_up_on_the_replacement(self, failing, incident) -> None:
        recover(failing, incident)

        mission = failing.get_mission("M001")
        assert mission.assigned_drone == "D2"
        assert mission.previous_drones == ["D1"]
        assert mission.status is MissionStatus.RESUMED

    def test_the_failed_drone_is_brought_down(self, failing, incident) -> None:
        """TEST 8, through the whole workflow rather than in isolation."""
        recover(failing, incident)

        d1 = failing.get_drone("D1")
        assert d1.status in {DroneStatus.LANDED, DroneStatus.CHARGING}
        assert d1.current_mission is None

    def test_the_timeline_records_the_recovery(self, failing, incident) -> None:
        """Section 13, using the existing event infrastructure."""
        final = recover(failing, incident)

        names = [event.name for event in final["recovery_result"].timeline]
        for expected in (
            "RECOVERY_REQUIRED",
            "REPLACEMENT_SELECTED",
            "SAFETY_APPROVED",
            "CHECKPOINT_SAVED",
            "MISSION_REASSIGNED",
            "MISSION_RESUMED",
            "RECOVERY_COMPLETED",
        ):
            assert expected in names, f"{expected} missing from {names}"

    def test_the_result_is_structured_not_a_string(self, failing, incident) -> None:
        """Section 14."""
        result = recover(failing, incident)["recovery_result"]

        assert result.mission_id == "M001"
        assert result.checkpoint_label
        assert result.resume_point == result.checkpoint_label
        assert result.priority is MissionPriority.HIGH
        assert result.remaining_work == pytest.approx(30.0, abs=0.01)
        assert result.attempts == 1
        assert result.steps and result.timeline


class TestNoRestartFromTheBeginning:
    """Section 16 — mandatory. The mission must not reset to zero."""

    def test_progress_survives_the_handover(self, failing, incident) -> None:
        before = failing.get_mission("M001").progress
        assert before == pytest.approx(70.0)

        result = recover(failing, incident)["recovery_result"]

        assert result.progress_before == pytest.approx(70.0)
        assert result.progress_after == pytest.approx(70.0)
        assert failing.get_mission("M001").progress == pytest.approx(70.0)

    def test_the_replacement_resumes_from_the_saved_checkpoint(
        self, failing, incident
    ) -> None:
        result = recover(failing, incident)["recovery_result"]

        mission = failing.get_mission("M001")
        assert mission.resume_point == result.checkpoint_label
        assert mission.latest_checkpoint.progress == pytest.approx(70.0)
        assert result.resumed_from_checkpoint is True

    def test_the_checkpoint_is_saved_before_the_handover(self, failing, incident) -> None:
        """The ordering that makes the rest possible."""
        result = recover(failing, incident)["recovery_result"]

        names = [event.name for event in result.timeline]
        assert names.index("CHECKPOINT_SAVED") < names.index("MISSION_REASSIGNED")


# ---------------------------------------------------------------------------
# F. Safety stays the gate  (section 11, tests 10 and 11)
# ---------------------------------------------------------------------------


class TestSafetyRemainsTheGate:
    def test_a_rejected_step_mutates_nothing(self, failing, incident) -> None:
        """TEST 10: the safety engine refuses, so no mission state changes.

        The named replacement is sent to a drone that cannot carry the payload.
        The decision layer's reference checks and the safety engine both have a
        view on that, and between them nothing moves.
        """
        before = failing.snapshot()

        final = recover(failing, incident, recommended="D2", drone_id="D4")

        assert failing.get_mission("M001").assigned_drone == "D1"
        assert failing.get_mission("M001").status is MissionStatus.ACTIVE
        assert failing.snapshot() == before

    def test_a_rejected_reassignment_leaves_no_half_handover(
        self, failing, incident
    ) -> None:
        """Section 12: never a mission that thinks it belongs to two drones."""
        failing.get_drone("D2").battery = 12.0
        failing.get_drone("D5").battery = 12.0

        recover(failing, incident)

        mission = failing.get_mission("M001")
        assert mission.assigned_drone in {"D1", None}
        assert mission.previous_drones == []

    def test_every_executed_step_was_authorised(self, failing, incident) -> None:
        """One safety ruling per step, and no step without one."""
        final = recover(failing, incident)

        visited = [t.node for t in final["trace"]]
        executed = sum(1 for step in final["recovery_result"].steps if step.status == "SUCCEEDED")
        assert visited.count("safety_engine") == executed
        assert visited.count("tool_executor") == executed

    def test_no_approval_outlives_the_recovery(self, failing, incident) -> None:
        """Every token minted during the sequence was spent on its own step."""
        recover(failing, incident)

        assert APPROVALS.outstanding() == 0

    def test_the_recovery_layer_calls_no_model(self) -> None:
        """Section 25: recovery is deterministic, and must stay that way."""
        import app.recovery.orchestrator as orchestrator
        import app.recovery.planner as planner

        for module in (planner, orchestrator):
            source = open(module.__file__, encoding="utf-8").read()
            assert "app.llm" not in source
            assert "provider" not in source.lower().replace("provided", "")


class TestToolFailure:
    def test_a_failing_step_ends_the_recovery_as_failed(self, failing, incident) -> None:
        """TEST 11: the status is FAILED, consistently, with a reason."""
        analysis = analysis_for(failing, incident)
        planning = build_plan(
            failing, failing.settings, decision=handover_decision(), analysis=analysis
        )
        from app.graph.state import ToolResult
        from app.recovery import after_tool

        advance = after_tool(
            failing,
            failing.settings,
            plan=planning.plan,
            tool_result=ToolResult(
                tool_name="pause_mission",
                status="FAILED",
                error="SimulationError: the simulator refused.",
            ),
            safety_result=None,
            analysis=analysis,
        )

        assert advance.finished
        assert advance.result.status is RecoveryStatus.FAILED
        assert "the simulator refused" in advance.result.reason
        assert advance.result.steps[0].status == "FAILED"

    def test_a_failed_step_does_not_advance_the_plan(self, failing, incident) -> None:
        analysis = analysis_for(failing, incident)
        planning = build_plan(
            failing, failing.settings, decision=handover_decision(), analysis=analysis
        )
        from app.graph.state import ToolResult
        from app.recovery import after_tool

        advance = after_tool(
            failing,
            failing.settings,
            plan=planning.plan,
            tool_result=ToolResult(tool_name="pause_mission", status="FAILED", error="no"),
            safety_result=None,
            analysis=analysis,
        )

        assert [s.status for s in advance.plan.steps[1:]] == ["PENDING", "PENDING", "PENDING"]


# ---------------------------------------------------------------------------
# G. Recovery that cannot succeed  (section 10, tests 2 and 9)
# ---------------------------------------------------------------------------


class TestRecoveryFailure:
    def test_no_replacement_fails_safely(self, failing, incident) -> None:
        """TEST 2: recovery is never reached, and the fleet does not move.

        With nothing viable in the fleet the run does not even get as far as a
        recovery plan: Phase 4 declines to recommend a replacement, Phase 5
        refuses a handover that names one anyway, and the proposal becomes an
        escalation. Recovery failing safely here means never starting.
        """
        for drone_id in ("D2", "D3", "D4", "D5"):
            failing.set_drone_status(drone_id, DroneStatus.MAINTENANCE_REQUIRED)
        before = failing.snapshot()

        final = recover(failing, incident)

        assert final["resource_analysis"].recommended_drone is None
        assert final["decision"].action is ActionType.ESCALATE_TO_HUMAN
        assert final.get("recovery_plan") is None
        assert failing.get_mission("M001").assigned_drone == "D1"
        assert failing.snapshot() == before

    def test_the_planner_refuses_rather_than_forcing_a_handover(
        self, failing, incident
    ) -> None:
        """The same case put straight to the planner, which must still refuse."""
        for drone_id in ("D2", "D3", "D4", "D5"):
            failing.set_drone_status(drone_id, DroneStatus.MAINTENANCE_REQUIRED)
        before = failing.snapshot()

        planning = build_plan(
            failing,
            failing.settings,
            decision=handover_decision(),
            analysis=analysis_for(failing, incident),
        )

        assert not planning.ok
        assert planning.failure.status is RecoveryStatus.FAILED
        assert "D2" in planning.failure.reason
        assert failing.snapshot() == before

    def test_a_stranded_drone_completes_the_mission_and_asks_for_a_human(
        self, failing, incident
    ) -> None:
        """TEST 9: nowhere safe for D1, but the mission is still recovered."""
        failing.get_drone("D1").battery = 17.0
        raised = scan_for_incidents(failing)
        incident = raised[0] if raised else incident

        result = recover(failing, incident)["recovery_result"]

        assert result.status is RecoveryStatus.COMPLETED
        assert result.requires_human is True
        assert "operator" in result.reason.lower()
        assert failing.get_mission("M001").assigned_drone == "D2"


# ---------------------------------------------------------------------------
# H. More than one possible replacement  (section 15)
# ---------------------------------------------------------------------------


class TestMultiDroneHandover:
    def test_the_second_choice_takes_over_when_the_first_is_unsuitable(
        self, failing, incident
    ) -> None:
        """D1 fails, D2 is unsuitable, D5 is suitable, D5 takes over.

        Nothing about the replacement is hard-coded: D2 is removed from the
        fleet's available set and the selection falls through to whichever
        drone actually qualifies.
        """
        failing.set_drone_status("D2", DroneStatus.MAINTENANCE_REQUIRED)

        result = recover(failing, incident, recommended="D5")["recovery_result"]

        assert result.status is RecoveryStatus.COMPLETED
        assert result.replacement_drone == "D5"
        assert failing.get_mission("M001").assigned_drone == "D5"

    def test_the_replacement_comes_from_live_fleet_state(self, failing, incident) -> None:
        """Change who is available, and the answer changes with it."""
        first = select_replacement(analysis_for(failing, incident))
        failing.set_drone_status(first.drone_id, DroneStatus.MAINTENANCE_REQUIRED)

        second = select_replacement(analysis_for(failing, incident))

        assert second is not None
        assert second.drone_id != first.drone_id


class TestBoundedRetry:
    """Section 21 — a recovery loop that stops."""

    def test_the_attempt_limit_is_configured_and_finite(self, failing) -> None:
        assert 1 <= failing.settings.recovery_max_attempts <= 5

    def test_a_refused_replacement_is_swapped_not_repeated(
        self, failing, incident
    ) -> None:
        analysis = analysis_for(failing, incident)
        planning = build_plan(
            failing, failing.settings, decision=handover_decision(), analysis=analysis
        )
        plan = planning.plan
        plan.current = 1  # the reassignment step
        from app.graph.state import ToolResult
        from app.recovery import after_tool

        advance = after_tool(
            failing,
            failing.settings,
            plan=plan,
            tool_result=ToolResult(
                tool_name="reassign_mission",
                status="REJECTED",
                error="ApprovalError: D2 is no longer assignable.",
            ),
            safety_result=None,
            analysis=analysis,
        )

        assert not advance.finished
        assert advance.plan.replacement_drone != "D2"
        assert "D2" in advance.plan.rejected_drones
        assert advance.plan.attempt == 2

    def test_the_retry_stops_at_the_limit(self, failing, incident) -> None:
        analysis = analysis_for(failing, incident)
        planning = build_plan(
            failing, failing.settings, decision=handover_decision(), analysis=analysis
        )
        plan = planning.plan
        plan.current = 1
        plan.attempt = failing.settings.recovery_max_attempts
        from app.graph.state import ToolResult
        from app.recovery import after_tool

        advance = after_tool(
            failing,
            failing.settings,
            plan=plan,
            tool_result=ToolResult(
                tool_name="reassign_mission", status="REJECTED", error="refused again"
            ),
            safety_result=None,
            analysis=analysis,
        )

        assert advance.finished
        assert advance.result.status is RecoveryStatus.FAILED

    def test_a_recovery_run_terminates(self, failing, incident) -> None:
        """The graph's only cycle, bounded by the plan it is walking."""
        final = recover(failing, incident)

        assert final["recovery_result"].status in {
            RecoveryStatus.COMPLETED,
            RecoveryStatus.FAILED,
        }
        assert len([t for t in final["trace"] if t.node == "recovery"]) <= 6


# ---------------------------------------------------------------------------
# I. Determinism, advisory mode and the deadline
# ---------------------------------------------------------------------------


class TestReproducible:
    """Section 19 — the same state recovers the same way, every time."""

    def test_two_identical_worlds_recover_identically(self, settings) -> None:
        from app.simulator.seed import build_default_world

        outcomes = []
        for _ in range(2):
            sim = build_default_world(settings=settings)
            sim.assign_mission("M001", "D1")
            sim.start_mission("M001")
            sim.advance_mission("M001", 70.0)
            sim.get_drone("D1").battery = 28.0
            raised = scan_for_incidents(sim)
            result = recover(sim, raised[0])["recovery_result"]
            outcomes.append(
                (
                    result.status,
                    result.replacement_drone,
                    result.checkpoint_label,
                    round(result.progress_after, 3),
                    [s.action for s in result.steps],
                )
            )

        assert outcomes[0] == outcomes[1]


class TestAdvisoryMode:
    def test_a_plan_is_produced_and_nothing_is_executed(self, failing, incident) -> None:
        """What Phase 13 will score: the full recommendation, no consequences."""
        before = failing.snapshot()
        ctx, graph = build_workflow(
            failing, llm=handover_provider(), execute_actions=False
        )

        final = run_incident(ctx, incident, graph=graph)

        plan = final["recovery_plan"]
        assert plan is not None
        assert plan.replacement_drone == "D2"
        assert final["recovery_result"].status is RecoveryStatus.REQUIRED
        assert final.get("tool_result") is None
        assert failing.snapshot() == before


class TestDeadline:
    """Section 7 — existing mission fields only, no invented telemetry."""

    def test_a_mission_with_no_deadline_is_never_at_risk(self, failing) -> None:
        mission = failing.get_mission("M001")
        mission.deadline = None

        assert deadline_at_risk(failing, mission) is False

    def test_a_deadline_inside_the_remaining_work_is_at_risk(self, failing) -> None:
        from datetime import timedelta

        mission = failing.get_mission("M001")
        mission.deadline = failing.now + timedelta(minutes=1)

        assert deadline_at_risk(failing, mission) is True
        assert mission.remaining_minutes > 1

    def test_the_result_reports_it(self, failing, incident) -> None:
        from datetime import timedelta

        failing.get_mission("M001").deadline = failing.now + timedelta(minutes=1)

        result = recover(failing, incident)["recovery_result"]

        assert result.deadline_at_risk is True


# ---------------------------------------------------------------------------
# J. The complete scenario from section 18
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_the_section_18_scenario(self, sim: DroneSimulator) -> None:
        """M001 at 70% on D1; D2 viable, D5 short of charge, D3 busy elsewhere.

        The expected chain, asserted end to end:

            D1 incident -> checkpoint saved -> recovery required -> D2 selected
            -> safety approved -> reassigned -> resumed at the checkpoint
            -> recovery completed
        """
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 70.0)
        sim.get_drone("D1").battery = 28.0
        sim.get_drone("D5").battery = 14.0          # available, not enough charge
        sim.set_drone_status("D3", DroneStatus.CHARGING)   # busy on the pad
        incident = scan_for_incidents(sim)[0]

        final = recover(sim, incident)

        result = final["recovery_result"]
        assert result.status is RecoveryStatus.COMPLETED
        assert result.failed_drone == "D1"
        assert result.replacement_drone == "D2"
        assert result.progress_before == pytest.approx(70.0)
        assert result.progress_after == pytest.approx(70.0)

        mission = sim.get_mission("M001")
        assert mission.assigned_drone == "D2"
        assert mission.status is MissionStatus.RESUMED
        assert mission.resume_point == result.checkpoint_label
        assert mission.previous_drones == ["D1"]

        assert sim.get_drone("D2").status is DroneStatus.ACTIVE
        assert sim.get_drone("D1").status in {DroneStatus.LANDED, DroneStatus.CHARGING}
        assert sim.get_drone("D3").status is DroneStatus.CHARGING   # untouched
        assert final["errors"] == []


# ---------------------------------------------------------------------------
# K. State consistency, against a real database  (section 12)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestPersistedRecovery:
    """The simulator and PostgreSQL must agree once a recovery is over.

    Every step is one simulator operation and therefore one write-through
    transaction, so a step either happened in both places or in neither. The
    *sequence* is deliberately not one transaction: a checkpoint that was
    saved before a handover failed is worth keeping, and rolling it back would
    discard the very thing that makes the mission recoverable at all.
    """

    @pytest.fixture
    def persisted_failing(self, persisted_sim):
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 70.0)
        sim.get_drone("D1").battery = 28.0
        return sim, persister

    def test_the_database_matches_the_simulator_afterwards(
        self, persisted_failing, db_factory
    ) -> None:
        from app.memory.session import UnitOfWork

        sim, persister = persisted_failing
        incident = scan_for_incidents(sim)[0]
        ctx, graph = build_workflow(sim, persister=persister, llm=handover_provider())

        run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            mission = uow.missions.get("M001")
            assert mission.assigned_drone == sim.get_mission("M001").assigned_drone == "D2"
            assert mission.progress == pytest.approx(70.0)
            assert mission.resume_point == sim.get_mission("M001").resume_point
            assert uow.drones.get("D2").current_mission == "M001"
            assert uow.drones.get("D1").current_mission is None

    def test_the_checkpoint_is_persisted(self, persisted_failing, db_factory) -> None:
        from app.memory.session import UnitOfWork

        sim, persister = persisted_failing
        incident = scan_for_incidents(sim)[0]
        ctx, graph = build_workflow(sim, persister=persister, llm=handover_provider())

        final = run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            stored = uow.missions.get("M001")
            assert stored.resume_point == final["recovery_result"].checkpoint_label
            assert any(
                c.label == final["recovery_result"].checkpoint_label
                for c in stored.checkpoints
            )

    def test_the_recovery_is_recorded_in_its_history_table(
        self, persisted_failing, db_factory
    ) -> None:
        """Section 13, in the table Phase 2 built for it and never wrote to."""
        from app.memory.session import UnitOfWork

        sim, persister = persisted_failing
        incident = scan_for_incidents(sim)[0]
        ctx, graph = build_workflow(sim, persister=persister, llm=handover_provider())

        run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            rows = uow.recovery.for_mission("M001")
            assert len(rows) == 1
            assert rows[0].outcome == "HANDOVER"
            assert rows[0].failed_drone == "D1"
            assert rows[0].replacement_drone == "D2"
            assert rows[0].resume_point == sim.get_mission("M001").resume_point
            assert rows[0].incident_id == incident.id

    def test_every_step_is_recorded_as_an_action(
        self, persisted_failing, db_factory
    ) -> None:
        from app.memory.session import UnitOfWork

        sim, persister = persisted_failing
        incident = scan_for_incidents(sim)[0]
        ctx, graph = build_workflow(sim, persister=persister, llm=handover_provider())

        final = run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            decision = uow.decisions.for_incident(incident.id)[0]
            actions = uow.actions.for_decision(decision.id)

        executed = [s for s in final["recovery_result"].steps if s.status == "SUCCEEDED"]
        assert len(actions) == len(executed)
        assert {a.tool_name for a in actions} == {
            "pause_mission",
            "reassign_mission",
            "resume_mission",
            "return_to_safe_location",
        }
