"""Phase 5: the LLM-backed Decision Agent.

Fake providers throughout — nothing here calls a paid API, exactly as Phase 4
does. The optional live-API test at the bottom skips unless a key is present.

The tests worth reading are not the happy path. They are:

* ``TestReferenceChecks`` — a proposal naming a drone or site that does not fit
  the situation is rejected, never quietly repaired;
* ``TestNothingIsExecuted`` — a ``REASSIGN_MISSION`` proposal changes nothing,
  which is the safety boundary this whole phase rests on;
* ``TestFailure`` — a decision agent that fails escalates rather than inventing
  an action.
"""

from __future__ import annotations

import pytest

from app.agents.decision import DecisionAgent, DecisionVerdict
from app.config import Settings
from app.graph import facts
from app.graph.nodes import (
    WorkflowContext,
    deterministic_mission,
    deterministic_perception,
    deterministic_resource,
)
from app.graph.state import ActionType, MissionOutlook
from app.graph.workflow import DECISION_NODE, build_workflow, run_incident
from app.llm.fake import FailingProvider, ScriptedProvider
from app.llm.provider import LLMCallError, LLMResponseError, build_provider
from app.simulator.events import scan_for_incidents
from app.simulator.models import DroneStatus, IncidentSeverity, MissionStatus
from app.simulator.seed import build_default_world
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase5


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def stranded(sim: DroneSimulator) -> DroneSimulator:
    """D1, 40% through the high-priority inspection, unable to reach the dock."""
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    return sim


@pytest.fixture
def incident(stranded: DroneSimulator):
    raised = scan_for_incidents(stranded)
    assert raised
    return raised[0]


@pytest.fixture
def ctx(stranded: DroneSimulator) -> WorkflowContext:
    return WorkflowContext(sim=stranded)


def analyses(ctx: WorkflowContext, incident):
    """The three analyses, produced by the deterministic implementations.

    Real analyses rather than hand-built ones: the decision agent is being
    tested against the output it will actually receive.
    """
    return (
        deterministic_perception(ctx, incident)["perception"],
        deterministic_mission(ctx, incident)["mission_analysis"],
        deterministic_resource(ctx, incident)["resource_analysis"],
    )


def decision_context(ctx: WorkflowContext, incident):
    """Facts plus the keyword arguments the agent needs for its checks."""
    perception, mission_analysis, resource_analysis = analyses(ctx, incident)
    payload = facts.decision_facts(
        ctx.sim, ctx.settings, incident, perception, mission_analysis, resource_analysis
    )
    return payload, {
        "sim": ctx.sim,
        "incident": incident,
        "mission_analysis": mission_analysis,
        "resource_analysis": resource_analysis,
    }


def verdict(**overrides) -> DecisionVerdict:
    base = {
        "action": ActionType.RETURN_TO_SAFE_LOCATION,
        "drone_id": "D1",
        "location_id": "SL-01",
        "proposed_replacement": "D2",
        "confidence": 0.86,
        "reasoning": "SL-01 is the only reachable site and it can recharge D1.",
        "alternatives_considered": ["RETURN_TO_MAIN_DOCK (unreachable)"],
    }
    return DecisionVerdict(**{**base, **overrides})


def propose(ctx, incident, answer) -> object:
    payload, kwargs = decision_context(ctx, incident)
    return DecisionAgent(ScriptedProvider([answer])).propose(payload, **kwargs)


def raises(error: Exception):
    """A scripted answer that raises instead of returning.

    Lets one agent fail while the others succeed, which is the only way to
    test the decision node's own failure path — a provider that fails for
    everything never gets as far as the decision.
    """

    def answer(system: str, user: str, schema: type):
        raise error

    return answer


def _analysis_script() -> dict:
    """The three Phase 4 analysis answers, without a decision answer.

    Reused from the Phase 4 test module so the two files cannot drift about
    what a valid analysis looks like. Tests add their own ``DecisionVerdict``
    on top.
    """
    from tests.test_agents import SCRIPT

    return {k: v for k, v in SCRIPT.items() if k != "DecisionVerdict"}


# ---------------------------------------------------------------------------
# 1-2. Valid output and ActionType validation
# ---------------------------------------------------------------------------


class TestValidDecision:
    def test_produces_a_valid_decision_output(self, ctx, incident) -> None:
        result = propose(ctx, incident, verdict())

        assert result.action is ActionType.RETURN_TO_SAFE_LOCATION
        assert result.drone_id == "D1"
        assert result.location_id == "SL-01"
        assert result.mission_id == "M001"
        assert result.confidence == pytest.approx(0.86)
        assert result.reasoning
        assert result.produced_by == "scripted:scripted-1"

    def test_the_replacement_is_carried_as_a_proposal(self, ctx, incident) -> None:
        """Precedence: recover the aircraft, propose the handover alongside."""
        result = propose(ctx, incident, verdict())

        assert result.extra_arguments["proposed_replacement"] == "D2"
        assert result.action is not ActionType.REASSIGN_MISSION

    def test_checkpoint_need_is_carried_from_the_mission_analysis(self, ctx, incident) -> None:
        result = propose(ctx, incident, verdict())
        assert result.extra_arguments["save_checkpoint_first"] is True

    def test_alternatives_are_preserved(self, ctx, incident) -> None:
        result = propose(ctx, incident, verdict())
        assert "RETURN_TO_MAIN_DOCK (unreachable)" in result.alternatives_considered

    def test_the_action_comes_from_the_closed_enum(self) -> None:
        """A free-text action cannot even be constructed."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            DecisionVerdict(action="FLY_SOMEWHERE_NICE", confidence=0.9, reasoning="x")

    def test_an_invalid_action_string_is_rejected_on_the_wire(self, ctx, incident) -> None:
        payload, kwargs = decision_context(ctx, incident)
        provider = ScriptedProvider([{"action": "IMPROVISE", "confidence": 0.9, "reasoning": "x"}])

        with pytest.raises(LLMResponseError, match="validation"):
            DecisionAgent(provider).propose(payload, **kwargs)

    @pytest.mark.parametrize(
        "action",
        [
            ActionType.CONTINUE_MISSION,
            ActionType.PAUSE_MISSION,
            ActionType.RETURN_TO_MAIN_DOCK,
            ActionType.ESCALATE_TO_HUMAN,
            ActionType.NO_ACTION,
        ],
    )
    def test_every_available_action_is_accepted(self, ctx, incident, action) -> None:
        result = propose(
            ctx, incident, verdict(action=action, location_id=None, proposed_replacement=None)
        )
        assert result.action is action

    def test_reassign_targets_the_replacement_drone(self, ctx, incident) -> None:
        result = propose(
            ctx,
            incident,
            verdict(
                action=ActionType.REASSIGN_MISSION,
                drone_id="D2",
                location_id=None,
                proposed_replacement=None,
                reasoning="D1 cannot continue; D2 is viable and carries the payload.",
            ),
        )

        assert result.action is ActionType.REASSIGN_MISSION
        assert result.drone_id == "D2"


# ---------------------------------------------------------------------------
# Reference checks: the model's answer is verified against live state
# ---------------------------------------------------------------------------


class TestReferenceChecks:
    def test_an_unavailable_action_is_rejected(self, ctx, incident) -> None:
        """No checkpoint has been saved, so RESUME_MISSION has no referent."""
        payload, _ = decision_context(ctx, incident)
        assert "RESUME_MISSION" not in payload["available_actions"]

        with pytest.raises(LLMResponseError, match="not available"):
            propose(ctx, incident, verdict(action=ActionType.RESUME_MISSION))

    def test_resume_becomes_available_once_a_checkpoint_exists(self, ctx, incident) -> None:
        ctx.sim.save_checkpoint("M001", "ZONE_B_GRID_14")
        payload, _ = decision_context(ctx, incident)

        assert "RESUME_MISSION" in payload["available_actions"]

    def test_a_recovery_for_the_wrong_drone_is_rejected(self, ctx, incident) -> None:
        """The emergency belongs to D1; a recovery cannot be aimed elsewhere."""
        with pytest.raises(LLMResponseError, match="the incident is on"):
            propose(ctx, incident, verdict(drone_id="D2"))

    def test_an_omitted_drone_defaults_to_the_affected_one(self, ctx, incident) -> None:
        result = propose(ctx, incident, verdict(drone_id=None))
        assert result.drone_id == "D1"

    def test_reassigning_to_a_drone_that_is_not_viable_is_rejected(self, ctx, incident) -> None:
        """D3 has no thermal camera; the resource agent disqualified it."""
        with pytest.raises(LLMResponseError, match="not a viable candidate"):
            propose(
                ctx,
                incident,
                verdict(action=ActionType.REASSIGN_MISSION, drone_id="D3", location_id=None),
            )

    def test_reassigning_without_naming_a_drone_is_rejected(self, ctx, incident) -> None:
        with pytest.raises(LLMResponseError, match="without naming a drone"):
            propose(
                ctx,
                incident,
                verdict(action=ActionType.REASSIGN_MISSION, drone_id=None, location_id=None),
            )

    def test_an_unknown_site_is_rejected(self, ctx, incident) -> None:
        with pytest.raises(LLMResponseError, match="does not exist"):
            propose(ctx, incident, verdict(location_id="SL-99"))

    def test_a_safe_landing_without_a_site_is_rejected(self, ctx, incident) -> None:
        with pytest.raises(LLMResponseError, match="without naming a site"):
            propose(ctx, incident, verdict(location_id=None))

    def test_returning_to_the_dock_needs_no_site_id(self, ctx, incident) -> None:
        result = propose(
            ctx,
            incident,
            verdict(action=ActionType.RETURN_TO_MAIN_DOCK, location_id=None),
        )
        assert result.location_id == ctx.sim.main_dock.id

    def test_a_replacement_that_is_not_viable_is_rejected(self, ctx, incident) -> None:
        with pytest.raises(LLMResponseError, match="not viable"):
            propose(ctx, incident, verdict(proposed_replacement="D4"))

    def test_an_unsafe_proposal_is_still_accepted(self, ctx, incident) -> None:
        """The agent is not the safety engine.

        The dock is provably unreachable from 28%, and proposing it anyway is
        allowed here. Rejecting it is Phase 6's job — encoding that constraint
        now would put safety inside the model's caller rather than in the
        deterministic layer built for it.
        """
        payload, _ = decision_context(ctx, incident)
        assert payload["recovery_options"]["main_dock_reachable"] is False

        result = propose(
            ctx, incident, verdict(action=ActionType.RETURN_TO_MAIN_DOCK, location_id=None)
        )
        assert result.action is ActionType.RETURN_TO_MAIN_DOCK


class TestModelCannotInventState:
    def test_the_verdict_schema_has_no_numeric_state_fields(self) -> None:
        """Confidence aside, there is nothing numeric for a model to invent."""
        fields = set(DecisionVerdict.model_fields)
        for forbidden in ("battery", "distance", "progress", "remaining_work", "deadline"):
            assert forbidden not in fields

    def test_the_resume_point_comes_from_state_not_the_model(self, ctx, incident) -> None:
        assert "resume_point" not in DecisionVerdict.model_fields

        ctx.sim.save_checkpoint("M001", "ZONE_B_GRID_14")
        result = propose(ctx, incident, verdict())

        assert result.resume_point == "ZONE_B_GRID_14"

    def test_the_facts_carry_live_state(self, ctx, incident) -> None:
        payload, _ = decision_context(ctx, incident)

        assert payload["affected_drone_state"]["battery_percent"] == pytest.approx(28.0)
        assert payload["mission_analysis"]["progress_percent"] == pytest.approx(40.0)
        assert [s["site_id"] for s in payload["recovery_options"]["reachable_sites"]] == ["SL-01"]
        assert payload["resource_analysis"]["viable_drones"] == ["D2", "D5"]

    def test_the_prompt_actually_contains_the_state(self, ctx, incident) -> None:
        payload, kwargs = decision_context(ctx, incident)
        provider = ScriptedProvider([verdict()])

        DecisionAgent(provider).propose(payload, **kwargs)

        prompt = provider.last_prompt
        assert "SL-01" in prompt
        assert "available_actions" in prompt
        assert "28.0" in prompt

    def test_the_system_prompt_states_the_safety_boundary(self, ctx, incident) -> None:
        payload, kwargs = decision_context(ctx, incident)
        provider = ScriptedProvider([verdict()])

        DecisionAgent(provider).propose(payload, **kwargs)

        system = provider.calls[-1]["system"].lower()
        assert "not the safety engine" in system
        assert "do not act" in system


# ---------------------------------------------------------------------------
# 3. Malformed structured output
# ---------------------------------------------------------------------------


class TestMalformedOutput:
    def test_a_missing_action_is_rejected(self, ctx, incident) -> None:
        payload, kwargs = decision_context(ctx, incident)
        provider = ScriptedProvider([{"confidence": 0.9, "reasoning": "something"}])

        with pytest.raises(LLMResponseError, match="validation"):
            DecisionAgent(provider).propose(payload, **kwargs)

    def test_a_missing_reasoning_is_rejected(self, ctx, incident) -> None:
        """An unexplained proposal is not reviewable, so it is not usable."""
        payload, kwargs = decision_context(ctx, incident)
        provider = ScriptedProvider([{"action": "PAUSE_MISSION", "confidence": 0.9}])

        with pytest.raises(LLMResponseError, match="validation"):
            DecisionAgent(provider).propose(payload, **kwargs)

    def test_an_out_of_range_confidence_is_rejected(self, ctx, incident) -> None:
        payload, kwargs = decision_context(ctx, incident)
        provider = ScriptedProvider(
            [{"action": "PAUSE_MISSION", "confidence": 1.7, "reasoning": "x"}]
        )

        with pytest.raises(LLMResponseError, match="validation"):
            DecisionAgent(provider).propose(payload, **kwargs)

    def test_no_answer_at_all_is_rejected(self, ctx, incident) -> None:
        payload, kwargs = decision_context(ctx, incident)

        with pytest.raises(LLMResponseError, match="no answer queued"):
            DecisionAgent(ScriptedProvider([])).propose(payload, **kwargs)


# ---------------------------------------------------------------------------
# 4, 7. Failure and escalation
# ---------------------------------------------------------------------------


class TestFailure:
    def test_the_agent_lets_an_api_failure_propagate(self, ctx, incident) -> None:
        payload, kwargs = decision_context(ctx, incident)
        provider = FailingProvider(LLMCallError("gemini unavailable", attempts=3))

        with pytest.raises(LLMCallError):
            DecisionAgent(provider).propose(payload, **kwargs)

    def test_a_failed_decision_agent_escalates_rather_than_inventing(
        self, stranded, incident
    ) -> None:
        """Section 13: no fabricated decision when the agent fails.

        The three analyses succeed, so the decision node has everything it
        needs and fails on its own account — which is the case under test.
        """
        provider = ScriptedProvider(
            {**_analysis_script(), "DecisionVerdict": raises(LLMCallError("rate limited"))}
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)
        decision = final["decision"]

        assert decision.action is ActionType.ESCALATE_TO_HUMAN
        assert decision.requires_human
        assert decision.confidence == 0.0
        assert decision.produced_by == "system-escalation"
        assert any("decision_agent" in e for e in final["errors"])

    def test_a_malformed_decision_also_escalates(self, stranded, incident) -> None:
        provider = ScriptedProvider(
            {
                **_analysis_script(),
                "DecisionVerdict": {"action": "PAUSE_MISSION"},  # no confidence, no reasoning
            }
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].action is ActionType.ESCALATE_TO_HUMAN
        assert final["decision"].produced_by == "system-escalation"

    def test_a_rejected_reference_escalates(self, stranded, incident) -> None:
        """A proposal naming an ineligible drone must not reach Phase 6."""
        provider = ScriptedProvider(
            {
                **_analysis_script(),
                "DecisionVerdict": verdict(action=ActionType.REASSIGN_MISSION, drone_id="D4"),
            }
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].action is ActionType.ESCALATE_TO_HUMAN
        assert any("not a viable candidate" in e for e in final["errors"])

    def test_opt_in_fallback_uses_the_deterministic_policy(self, incident) -> None:
        settings = Settings(
            battery_percent_per_km=4.0,
            battery_safety_reserve=15.0,
            battery_critical_threshold=20.0,
            battery_warning_threshold=35.0,
            llm_fallback_to_deterministic=True,
        )
        world = build_default_world(settings=settings)
        world.assign_mission("M001", "D1")
        world.start_mission("M001")
        world.advance_mission("M001", 40.0)
        world.get_drone("D1").battery = 28.0
        raised = scan_for_incidents(world)[0]

        provider = ScriptedProvider(
            {**_analysis_script(), "DecisionVerdict": raises(LLMCallError("boom"))}
        )
        ctx, graph = build_workflow(world, llm=provider)
        final = run_incident(ctx, raised, graph=graph)

        assert final["decision"].produced_by == "deterministic-fallback"
        assert final["decision"].action is ActionType.RETURN_TO_SAFE_LOCATION
        assert final["errors"], "the failure must still be recorded"

    def test_missing_analysis_still_escalates(self, stranded, incident) -> None:
        """Unchanged from Phase 3, now marked as the system's own escalation."""
        provider = ScriptedProvider({"DecisionVerdict": verdict()})  # analyses unscripted
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].action is ActionType.ESCALATE_TO_HUMAN
        assert final["decision"].produced_by == "system-escalation"


class TestEscalationIsALegitimateAnswer:
    def test_the_agent_may_choose_to_escalate(self, ctx, incident) -> None:
        result = propose(
            ctx,
            incident,
            verdict(
                action=ActionType.ESCALATE_TO_HUMAN,
                location_id=None,
                proposed_replacement=None,
                requires_human=True,
                confidence=0.35,
                reasoning="The analyses disagree about whether the drone can continue.",
            ),
        )

        assert result.action is ActionType.ESCALATE_TO_HUMAN
        assert result.requires_human


# ---------------------------------------------------------------------------
# 5. Low confidence, 6. conflicting analyses
# ---------------------------------------------------------------------------


class TestConfidence:
    def test_confidence_is_capped_by_the_evidence(self, stranded, incident) -> None:
        """A confident model over shaky evidence does not get to be confident."""
        provider = ScriptedProvider(
            {**_analysis_script(), "DecisionVerdict": verdict(confidence=0.99)}
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        evidence = (
            0.4 * final["perception"].confidence
            + 0.3 * final["mission_analysis"].confidence
            + 0.3 * final["resource_analysis"].confidence
        )
        assert final["decision"].confidence == pytest.approx(round(evidence, 3))
        assert final["decision"].confidence < 0.99

    def test_confidence_is_also_capped_by_the_agent(self, stranded, incident) -> None:
        """And solid evidence does not rescue a hesitant model."""
        provider = ScriptedProvider(
            {**_analysis_script(), "DecisionVerdict": verdict(confidence=0.21)}
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].confidence == pytest.approx(0.21)

    def test_low_confidence_routes_to_a_human(self, stranded, incident) -> None:
        provider = ScriptedProvider(
            {**_analysis_script(), "DecisionVerdict": verdict(confidence=0.2)}
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)
        decision = final["decision"]

        assert decision.confidence < stranded.settings.hitl_confidence_threshold
        assert decision.requires_human
        assert "threshold" in decision.reasoning
        # The action itself is still proposed; HITL gates it, it does not erase it.
        assert decision.action is ActionType.RETURN_TO_SAFE_LOCATION

    def test_conflicting_analyses_drag_confidence_down(self, ctx, incident) -> None:
        """Analyses that disagree produce a decision nobody should act on alone.

        Perception is sure it is CRITICAL; the mission agent, barely sure of
        anything, calls the mission UNAFFECTED. The blend reflects that.
        """
        from app.graph.nodes import _finalise

        perception, mission_analysis, resource_analysis = analyses(ctx, incident)
        perception.confidence = 0.95
        perception.severity = IncidentSeverity.CRITICAL
        mission_analysis.confidence = 0.2
        mission_analysis.outlook = MissionOutlook.UNAFFECTED  # contradicts CRITICAL
        resource_analysis.confidence = 0.3

        decision = propose(ctx, incident, verdict(confidence=0.8))
        _finalise(
            ctx, decision, perception, mission_analysis, resource_analysis,
            agent_confidence=0.8,
        )

        assert decision.confidence < ctx.settings.hitl_confidence_threshold
        assert decision.requires_human


# ---------------------------------------------------------------------------
# 8. Integration with the Phase 4 graph
# ---------------------------------------------------------------------------


class TestGraphIntegration:
    def test_the_agent_consumes_the_phase_4_analysis_outputs(
        self, stranded, incident
    ) -> None:
        """The integration that matters: agent analyses feeding an agent decision."""
        provider = ScriptedProvider({**_analysis_script(), "DecisionVerdict": verdict()})
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["errors"] == []
        for key in ("perception", "mission_analysis", "resource_analysis", "decision"):
            assert final[key].produced_by.startswith("scripted:")

        # The decision agent was handed the analyses' own conclusions.
        decision_prompt = next(
            call["user"] for call in provider.calls if call["schema"] == "DecisionVerdict"
        )
        assert final["perception"].reasoning in decision_prompt
        assert final["resource_analysis"].reasoning in decision_prompt

    def test_full_run_with_every_agent_scripted(self, stranded, incident) -> None:
        from tests.test_agents import SCRIPT

        ctx, graph = build_workflow(stranded, llm=ScriptedProvider(SCRIPT))
        final = run_incident(ctx, incident, graph=graph)

        assert final["errors"] == []
        assert final["decision"].produced_by.startswith("scripted:")
        assert final["decision"].action is ActionType.RETURN_TO_SAFE_LOCATION

    def test_the_graph_topology_is_unchanged(self, stranded) -> None:
        _, deterministic = build_workflow(stranded)
        _, with_agents = build_workflow(stranded, llm=ScriptedProvider([verdict()]))

        assert set(deterministic.get_graph().nodes) == set(with_agents.get_graph().nodes)
        assert {(e.source, e.target) for e in deterministic.get_graph().edges} == {
            (e.source, e.target) for e in with_agents.get_graph().edges
        }

    def test_the_decision_node_still_runs_once(self, stranded, incident) -> None:
        from tests.test_agents import SCRIPT

        ctx, graph = build_workflow(stranded, llm=ScriptedProvider(SCRIPT))
        final = run_incident(ctx, incident, graph=graph)

        assert [t.node for t in final["trace"]].count(DECISION_NODE) == 1

    def test_deterministic_mode_is_unaffected(self, stranded, incident) -> None:
        """Phase 3 behaviour with no provider, unchanged."""
        ctx, graph = build_workflow(stranded)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].produced_by == "deterministic"
        assert final["decision"].action is ActionType.RETURN_TO_SAFE_LOCATION
        assert final["errors"] == []


# ---------------------------------------------------------------------------
# The safety boundary: a proposal is not an action
# ---------------------------------------------------------------------------


class TestNothingIsExecuted:
    """Section 15 of the Phase 5 brief, and the point of the architecture.

    Run in advisory mode. Phase 6 put a safety engine and a tool layer behind
    the decision, so "a proposal changes nothing" is now a statement about the
    decision layer specifically: the workflow runs to a full safety ruling and
    stops before any tool. Phase 6's own tests cover what happens when it does
    not stop.
    """

    def test_a_reassign_proposal_changes_nothing(self, stranded, incident) -> None:
        from tests.test_agents import SCRIPT

        before = stranded.snapshot()
        provider = ScriptedProvider(
            {
                **SCRIPT,
                "DecisionVerdict": verdict(
                    action=ActionType.REASSIGN_MISSION,
                    drone_id="D2",
                    location_id=None,
                    proposed_replacement=None,
                ),
            }
        )
        ctx, graph = build_workflow(stranded, llm=provider, execute_actions=False)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].action is ActionType.REASSIGN_MISSION
        assert final["decision"].drone_id == "D2"

        # Nothing moved.
        assert stranded.snapshot() == before
        assert stranded.get_mission("M001").assigned_drone == "D1"
        assert stranded.get_drone("D2").current_mission is None
        assert stranded.get_drone("D2").status is DroneStatus.AVAILABLE
        assert stranded.get_mission("M001").status is MissionStatus.ACTIVE

    def test_a_return_proposal_does_not_move_the_drone(self, stranded, incident) -> None:
        from tests.test_agents import SCRIPT

        position = stranded.get_drone("D1").coordinates
        battery = stranded.get_drone("D1").battery

        ctx, graph = build_workflow(
            stranded, llm=ScriptedProvider(SCRIPT), execute_actions=False
        )
        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].action is ActionType.RETURN_TO_SAFE_LOCATION
        assert stranded.get_drone("D1").coordinates == position
        assert stranded.get_drone("D1").battery == pytest.approx(battery)
        assert stranded.get_drone("D1").status is DroneStatus.ACTIVE

    def test_a_pause_proposal_does_not_pause_the_mission(self, stranded, incident) -> None:
        from tests.test_agents import SCRIPT

        provider = ScriptedProvider(
            {
                **SCRIPT,
                "DecisionVerdict": verdict(
                    action=ActionType.PAUSE_MISSION, location_id=None, proposed_replacement=None
                ),
            }
        )
        ctx, graph = build_workflow(stranded, llm=provider, execute_actions=False)

        run_incident(ctx, incident, graph=graph)

        assert stranded.get_mission("M001").status is MissionStatus.ACTIVE

    def test_the_agent_has_no_tool_or_mutation_surface(self) -> None:
        """Structural, not behavioural: there is nothing to call.

        The agent holds a provider and nothing else. Its only simulator access
        is read-only reference checking.
        """
        agent = DecisionAgent(ScriptedProvider([verdict()]))

        assert set(vars(agent)) == {"provider"}
        assert not hasattr(agent, "sim")
        assert not hasattr(agent, "persister")

        import app.agents.decision as module

        source = module.__file__
        with open(source, encoding="utf-8") as handle:
            text = handle.read()
        for mutator in (
            "assign_mission", "start_mission", "handover_mission", "resume_mission",
            "return_to_site", "move_drone", "drain_battery", "set_drone_status",
            "set_mission_status", "complete_mission", "flag_maintenance",
        ):
            assert mutator not in text, f"{mutator} must not appear in the decision agent"

    @pytest.mark.db
    def test_no_database_write_beyond_the_proposal_record(
        self, persisted_sim, db_factory
    ) -> None:
        """The proposal is recorded; the fleet is not touched."""
        from app.memory.session import UnitOfWork
        from tests.test_agents import SCRIPT

        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        raised = scan_for_incidents(sim)[0]

        ctx, graph = build_workflow(
            sim, persister=persister, llm=ScriptedProvider(SCRIPT), execute_actions=False
        )
        final = run_incident(ctx, raised, graph=graph)

        with UnitOfWork(db_factory) as uow:
            rows = uow.decisions.for_incident(raised.id)
            mission = uow.missions.get("M001")
            d2 = uow.drones.get("D2")
            actions = uow.actions.for_decision(rows[0].id)

        assert len(rows) == 1
        assert rows[0].action == final["decision"].action.value
        # No action row: nothing was executed.
        assert actions == []
        # The fleet is where it was.
        assert mission.assigned_drone == "D1"
        assert d2.current_mission is None


# ---------------------------------------------------------------------------
# Optional: the real API.
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestLiveGemini:
    """Optional. Runs only with a real key.

        LLM_API_KEY=... pytest -m integration

    Asserts shape and legality rather than a specific action: which action a
    live model picks is a judgement, and a test that demands one particular
    answer will fail for reasons unrelated to this codebase.
    """

    @pytest.fixture
    def live_provider(self):
        settings = Settings()
        if not settings.resolved_llm_api_key:
            pytest.skip(
                "No LLM_API_KEY (or GEMINI_API_KEY) configured. This optional test "
                "calls the real API; it is skipped rather than faked."
            )
        return build_provider(settings)

    def test_the_real_model_proposes_a_legal_action(self, live_provider, ctx, incident) -> None:
        payload, kwargs = decision_context(ctx, incident)

        result = DecisionAgent(live_provider).propose(payload, **kwargs)

        assert result.action.value in payload["available_actions"]
        assert result.reasoning
        assert 0.0 <= result.confidence <= 1.0
        assert result.produced_by.startswith("gemini:")

    def test_the_real_model_does_not_move_anything(self, live_provider, ctx, incident) -> None:
        before = ctx.sim.snapshot()
        payload, kwargs = decision_context(ctx, incident)

        DecisionAgent(live_provider).propose(payload, **kwargs)

        assert ctx.sim.snapshot() == before
