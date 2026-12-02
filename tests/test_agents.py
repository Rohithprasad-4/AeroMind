"""Phase 4: the LLM-backed analysis agents.

Every test here uses a fake provider. **Nothing in this file touches a paid
API**, and the suite is reproducible on a machine with no key. A live-API test
would make the build non-deterministic and cost money on every run; there is an
optional one at the bottom, marked ``integration``, which skips unless a key is
present — the same honest-skip pattern the Phase 2 database tests use.

The tests that matter most are not the happy paths. They are:

* the agent is given **real** state (``TestFactsAreReal``);
* the model cannot smuggle in a number of its own (``TestModelCannotInventState``);
* a failed agent escalates instead of inventing an analysis (``TestFailure``).
"""

from __future__ import annotations

import pytest

from app.agents.decision import DecisionVerdict
from app.agents.mission import MissionAgent, MissionVerdict
from app.agents.perception import PerceptionAgent, PerceptionVerdict
from app.agents.resource import ResourceAgent, ResourceVerdict
from app.config import Settings
from app.graph import facts
from app.graph.nodes import WorkflowContext, scored_candidates
from app.graph.state import ActionType, MissionOutlook
from app.graph.workflow import ANALYSIS_NODES, DECISION_NODE, build_workflow, run_incident
from app.llm.fake import FailingProvider, ScriptedProvider
from app.llm.provider import (
    GeminiProvider,
    LLMCallError,
    LLMConfigurationError,
    LLMResponseError,
    build_provider,
    is_retryable,
    try_build_provider,
)
from app.simulator.events import scan_for_incidents
from app.simulator.models import IncidentSeverity, IncidentType, MissionStatus
from app.simulator.seed import build_default_world
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase4


# ---------------------------------------------------------------------------
# Fixtures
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


def perception_verdict(**overrides) -> PerceptionVerdict:
    base = {
        "incident_type": IncidentType.LOW_BATTERY,
        "severity": IncidentSeverity.CRITICAL,
        "confidence": 0.93,
        "evidence": ["D1 cannot reach the main dock with reserve intact."],
        "requires_immediate_action": True,
        "reasoning": "Battery is insufficient to reach the dock.",
    }
    return PerceptionVerdict(**{**base, **overrides})


def mission_verdict(**overrides) -> MissionVerdict:
    base = {
        "outlook": MissionOutlook.NEEDS_HANDOVER,
        "checkpoint_needed": True,
        "deadline_at_risk": False,
        "confidence": 0.88,
        "reasoning": "60% of a HIGH-priority inspection remains.",
    }
    return MissionVerdict(**{**base, **overrides})


def resource_verdict(**overrides) -> ResourceVerdict:
    base = {
        "recommended_drone": "D2",
        "ranking": ["D2", "D5"],
        "confidence": 0.81,
        "reasoning": "D2 carries the thermal payload and lands with the most margin.",
    }
    return ResourceVerdict(**{**base, **overrides})


def decision_verdict(**overrides) -> DecisionVerdict:
    """Phase 5 added a fourth agent to the graph, so graph-level runs need it.

    Kept here rather than imported from the Phase 5 tests so this file stays
    self-contained.
    """
    base = {
        "action": ActionType.RETURN_TO_SAFE_LOCATION,
        "drone_id": "D1",
        "location_id": "SL-01",
        "proposed_replacement": "D2",
        "confidence": 0.85,
        "reasoning": "SL-01 is the only reachable site and it has charging.",
    }
    return DecisionVerdict(**{**base, **overrides})


def script() -> dict:
    """One valid answer per agent, keyed by schema.

    Keyed rather than queued because the three analysis nodes run in the same
    LangGraph superstep; a positional queue would hand the resource agent
    whatever answer happened to be at the front.
    """
    return {
        "PerceptionVerdict": perception_verdict(),
        "MissionVerdict": mission_verdict(),
        "ResourceVerdict": resource_verdict(),
        "DecisionVerdict": decision_verdict(),
    }


SCRIPT = script()


# ---------------------------------------------------------------------------
# 1-3. Structured-output validation
# ---------------------------------------------------------------------------


class TestPerceptionAgent:
    def test_produces_a_valid_perception_output(self, ctx, incident) -> None:
        provider = ScriptedProvider([perception_verdict()])
        agent = PerceptionAgent(provider)

        result = agent.analyse(
            facts.perception_facts(ctx.sim, ctx.settings, incident),
            raw_severity=incident.severity,
        )

        assert result.incident_type is IncidentType.LOW_BATTERY
        assert result.severity is IncidentSeverity.CRITICAL
        assert result.confidence == pytest.approx(0.93)
        assert result.evidence
        assert result.produced_by == "scripted:scripted-1"

    def test_severity_changed_is_derived_not_asked_for(self, ctx, incident) -> None:
        """The model reports a severity; the code works out whether it moved."""
        assert incident.severity is IncidentSeverity.WARNING

        escalated = PerceptionAgent(ScriptedProvider([perception_verdict()])).analyse(
            facts.perception_facts(ctx.sim, ctx.settings, incident),
            raw_severity=incident.severity,
        )
        unchanged = PerceptionAgent(
            ScriptedProvider([perception_verdict(severity=IncidentSeverity.WARNING)])
        ).analyse(
            facts.perception_facts(ctx.sim, ctx.settings, incident),
            raw_severity=incident.severity,
        )

        assert escalated.severity_changed
        assert not unchanged.severity_changed

    def test_a_verdict_with_no_evidence_is_rejected(self, ctx, incident) -> None:
        """A severity nobody can review is not usable output."""
        provider = ScriptedProvider([perception_verdict(evidence=[])])

        with pytest.raises(LLMResponseError, match="no supporting evidence"):
            PerceptionAgent(provider).analyse(
                facts.perception_facts(ctx.sim, ctx.settings, incident),
                raw_severity=incident.severity,
            )

    def test_visual_analysis_is_carried_not_invented(self, ctx, incident) -> None:
        result = PerceptionAgent(ScriptedProvider([perception_verdict()])).analyse(
            facts.perception_facts(ctx.sim, ctx.settings, incident),
            raw_severity=incident.severity,
            visual_analysis="two people near the fence line",
        )
        assert result.visual_analysis == "two people near the fence line"

    def test_no_visual_analysis_stays_none(self, ctx, incident) -> None:
        result = PerceptionAgent(ScriptedProvider([perception_verdict()])).analyse(
            facts.perception_facts(ctx.sim, ctx.settings, incident),
            raw_severity=incident.severity,
        )
        assert result.visual_analysis is None


class TestMissionAgent:
    def test_produces_a_valid_mission_analysis(self, ctx, incident) -> None:
        provider = ScriptedProvider([mission_verdict()])

        result = MissionAgent(provider).analyse(
            facts.mission_facts(ctx.sim, ctx.settings, incident)
        )

        assert result.mission_id == "M001"
        assert result.status is MissionStatus.ACTIVE
        assert result.outlook is MissionOutlook.NEEDS_HANDOVER
        assert result.checkpoint_needed
        assert result.produced_by == "scripted:scripted-1"

    def test_no_mission_needs_no_model_call(self, sim: DroneSimulator) -> None:
        """Nothing to judge, so nothing is spent."""
        from app.simulator.events import gps_degraded

        provider = ScriptedProvider([mission_verdict()])
        free_drone_incident = gps_degraded(sim, "D3")
        ctx = WorkflowContext(sim=sim)

        result = MissionAgent(provider).analyse(
            facts.mission_facts(ctx.sim, ctx.settings, free_drone_incident)
        )

        assert result.outlook is MissionOutlook.UNAFFECTED
        assert provider.calls == []


class TestResourceAgent:
    def test_produces_a_valid_resource_analysis(self, ctx, incident) -> None:
        candidates = scored_candidates(ctx, incident)
        provider = ScriptedProvider([resource_verdict()])

        result = ResourceAgent(provider).analyse(
            facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
            candidates=candidates,
        )

        assert result.recommended_drone == "D2"
        assert result.considered_count == len(candidates)
        assert result.viable_count == len([c for c in candidates if c.is_viable])
        assert result.produced_by == "scripted:scripted-1"

    def test_no_viable_candidate_needs_no_model_call(self, ctx, incident) -> None:
        """Asking a model to pick from an empty list invites it to pick anyway."""
        ctx.sim.flag_maintenance("D2", reason="test")
        ctx.sim.flag_maintenance("D5", reason="test")
        candidates = scored_candidates(ctx, incident)
        provider = ScriptedProvider([resource_verdict()])

        result = ResourceAgent(provider).analyse(
            facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
            candidates=candidates,
        )

        assert result.recommended_drone is None
        assert result.viable_count == 0
        assert provider.calls == []

    def test_recommending_an_unknown_drone_is_rejected(self, ctx, incident) -> None:
        candidates = scored_candidates(ctx, incident)
        provider = ScriptedProvider([resource_verdict(recommended_drone="D99")])

        with pytest.raises(LLMResponseError, match="not in the fleet"):
            ResourceAgent(provider).analyse(
                facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
                candidates=candidates,
            )

    def test_recommending_a_disqualified_drone_is_rejected(self, ctx, incident) -> None:
        """Hard gates are not the model's to overrule."""
        candidates = scored_candidates(ctx, incident)
        disqualified = next(c for c in candidates if not c.is_viable)
        provider = ScriptedProvider([resource_verdict(recommended_drone=disqualified.drone_id)])

        with pytest.raises(LLMResponseError, match="failed a hard gate"):
            ResourceAgent(provider).analyse(
                facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
                candidates=candidates,
            )

    def test_recommending_nothing_is_a_valid_answer(self, ctx, incident) -> None:
        candidates = scored_candidates(ctx, incident)
        provider = ScriptedProvider(
            [resource_verdict(recommended_drone=None, ranking=[], reasoning="None is a good fit.")]
        )

        result = ResourceAgent(provider).analyse(
            facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
            candidates=candidates,
        )

        assert result.recommended_drone is None
        assert result.viable_count > 0  # viable, but the agent still declined

    def test_the_agents_ranking_reorders_the_deterministic_candidates(
        self, ctx, incident
    ) -> None:
        candidates = scored_candidates(ctx, incident)
        provider = ScriptedProvider([resource_verdict(recommended_drone="D5", ranking=["D5", "D2"])])

        result = ResourceAgent(provider).analyse(
            facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
            candidates=candidates,
        )

        assert [c.drone_id for c in result.candidates][:2] == ["D5", "D2"]
        # The objects themselves are still the computed ones.
        assert {c.drone_id: c.suitability for c in result.candidates} == {
            c.drone_id: c.suitability for c in candidates
        }

    def test_an_unknown_id_in_the_ranking_is_dropped_not_raised(self, ctx, incident) -> None:
        """A bad ordering is cosmetic; a bad pick is not."""
        candidates = scored_candidates(ctx, incident)
        provider = ScriptedProvider([resource_verdict(ranking=["D2", "GHOST", "D5"])])

        result = ResourceAgent(provider).analyse(
            facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
            candidates=candidates,
        )

        assert result.recommended_drone == "D2"
        assert "GHOST" not in {c.drone_id for c in result.candidates}


# ---------------------------------------------------------------------------
# The anti-hallucination contract
# ---------------------------------------------------------------------------


class TestFactsAreReal:
    """Every number in a prompt comes from the simulator."""

    def test_perception_facts_match_live_state(self, ctx, incident) -> None:
        payload = facts.perception_facts(ctx.sim, ctx.settings, incident)
        drone = ctx.sim.get_drone("D1")

        assert payload["drone"]["battery_percent"] == pytest.approx(drone.battery, abs=0.05)
        assert payload["drone"]["status"] == drone.status.value
        assert payload["recovery_options"]["main_dock_reachable"] is False
        assert [s["site_id"] for s in payload["recovery_options"]["reachable_sites"]] == ["SL-01"]

    def test_mission_facts_match_live_state(self, ctx, incident) -> None:
        payload = facts.mission_facts(ctx.sim, ctx.settings, incident)
        mission = ctx.sim.get_mission("M001")

        assert payload["mission"]["progress_percent"] == pytest.approx(mission.progress, abs=0.05)
        assert payload["mission"]["remaining_work_percent"] == pytest.approx(
            mission.remaining_work, abs=0.05
        )
        assert payload["mission"]["priority"] == mission.priority.value
        assert payload["mission"]["resume_point"] == mission.resume_point

    def test_resource_facts_carry_the_computed_figures(self, ctx, incident) -> None:
        candidates = scored_candidates(ctx, incident)
        payload = facts.resource_facts(ctx.sim, ctx.settings, incident, candidates)
        by_id = {c["drone_id"]: c for c in payload["candidates"]}

        for candidate in candidates:
            row = by_id[candidate.drone_id]
            assert row["battery_percent"] == pytest.approx(candidate.battery, abs=0.05)
            assert row["can_reach_work"] == candidate.can_reach
            assert row["disqualified_because"] == candidate.disqualified_because

    def test_the_prompt_actually_contains_the_state(self, ctx, incident) -> None:
        """Not just built — delivered."""
        provider = ScriptedProvider([perception_verdict()])
        PerceptionAgent(provider).analyse(
            facts.perception_facts(ctx.sim, ctx.settings, incident),
            raw_severity=incident.severity,
        )

        prompt = provider.last_prompt
        assert "28.0" in prompt  # the real battery level
        assert "main_dock_reachable" in prompt
        assert "SL-01" in prompt

    def test_the_system_prompt_forbids_inventing_telemetry(self, ctx, incident) -> None:
        provider = ScriptedProvider([perception_verdict()])
        PerceptionAgent(provider).analyse(
            facts.perception_facts(ctx.sim, ctx.settings, incident),
            raw_severity=incident.severity,
        )

        system = provider.calls[-1]["system"]
        assert "do not act" in system.lower()
        assert "invent telemetry" in system.lower()


class TestModelCannotInventState:
    def test_mission_figures_come_from_state_not_the_verdict(self, ctx, incident) -> None:
        """The decisive test for the mission agent's design.

        The verdict schema has no progress field at all, so a model cannot
        report 70% for a mission the database says is at 40%.
        """
        assert "progress" not in MissionVerdict.model_fields
        assert "remaining_work" not in MissionVerdict.model_fields
        assert "resume_point" not in MissionVerdict.model_fields

        result = MissionAgent(ScriptedProvider([mission_verdict()])).analyse(
            facts.mission_facts(ctx.sim, ctx.settings, incident)
        )

        assert result.progress == pytest.approx(ctx.sim.get_mission("M001").progress)

    def test_resource_figures_come_from_scoring_not_the_verdict(self, ctx, incident) -> None:
        for field in ("battery", "distance_km", "suitability", "candidates"):
            assert field not in ResourceVerdict.model_fields

    def test_candidate_objects_are_the_computed_ones(self, ctx, incident) -> None:
        candidates = scored_candidates(ctx, incident)
        result = ResourceAgent(ScriptedProvider([resource_verdict()])).analyse(
            facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
            candidates=candidates,
        )

        assert sorted(c.drone_id for c in result.candidates) == sorted(
            c.drone_id for c in candidates
        )
        for produced, original in zip(
            sorted(result.candidates, key=lambda c: c.drone_id),
            sorted(candidates, key=lambda c: c.drone_id),
        ):
            assert produced.battery == original.battery
            assert produced.suitability == original.suitability


# ---------------------------------------------------------------------------
# 4. Configuration
# ---------------------------------------------------------------------------


class TestConfiguration:
    def test_no_key_means_no_provider(self) -> None:
        settings = Settings(llm_api_key="", gemini_api_key="")
        assert try_build_provider(settings) is None

    def test_llm_api_key_falls_back_to_gemini_api_key(self) -> None:
        settings = Settings(llm_api_key="", gemini_api_key="from-gemini")
        assert settings.resolved_llm_api_key == "from-gemini"

    def test_llm_model_falls_back_to_gemini_model(self) -> None:
        settings = Settings(llm_model="", gemini_model="gemini-1.5-flash")
        assert settings.resolved_llm_model == "gemini-1.5-flash"

    def test_explicit_llm_settings_win(self) -> None:
        settings = Settings(
            llm_api_key="explicit", gemini_api_key="ignored",
            llm_model="explicit-model", gemini_model="ignored-model",
        )
        assert settings.resolved_llm_api_key == "explicit"
        assert settings.resolved_llm_model == "explicit-model"

    def test_unknown_provider_is_a_configuration_error(self) -> None:
        settings = Settings(llm_provider="wishful", llm_api_key="x")
        with pytest.raises(LLMConfigurationError, match="Unknown LLM_PROVIDER"):
            build_provider(settings)

    def test_missing_key_is_a_configuration_error(self) -> None:
        with pytest.raises(LLMConfigurationError, match="No API key"):
            GeminiProvider(api_key="", model="gemini-1.5-pro")

    def test_missing_model_is_a_configuration_error(self) -> None:
        with pytest.raises(LLMConfigurationError, match="No model"):
            GeminiProvider(api_key="x", model="")

    def test_a_broken_configuration_degrades_to_deterministic(self) -> None:
        """try_build_provider never raises; it returns None and logs."""
        settings = Settings(llm_provider="wishful", llm_api_key="x")
        assert try_build_provider(settings) is None

    def test_no_key_appears_in_source(self) -> None:
        """Cheap, and it would be embarrassing to get wrong."""
        from pathlib import Path

        for path in Path("app").rglob("*.py"):
            text = path.read_text()
            assert "AIza" not in text, f"possible hard-coded Google key in {path}"


class TestRetryClassification:
    @pytest.mark.parametrize(
        "message",
        ["429 rate limit exceeded", "Deadline Exceeded", "503 Service Unavailable",
         "connection reset by peer", "Resource exhausted"],
    )
    def test_transient_failures_are_retryable(self, message: str) -> None:
        assert is_retryable(RuntimeError(message))

    @pytest.mark.parametrize(
        "message",
        ["invalid api key", "permission denied", "model not found"],
    )
    def test_permanent_failures_are_not_retryable(self, message: str) -> None:
        assert not is_retryable(RuntimeError(message))


# ---------------------------------------------------------------------------
# 5-6. Malformed responses and failure handling
# ---------------------------------------------------------------------------


class TestMalformedResponses:
    def test_a_missing_required_field_raises(self, ctx, incident) -> None:
        provider = ScriptedProvider([{"severity": "CRITICAL"}])  # no incident_type

        with pytest.raises(LLMResponseError, match="validation"):
            PerceptionAgent(provider).analyse(
                facts.perception_facts(ctx.sim, ctx.settings, incident),
                raw_severity=incident.severity,
            )

    def test_an_out_of_range_confidence_raises(self, ctx, incident) -> None:
        provider = ScriptedProvider(
            [{
                "incident_type": "LOW_BATTERY", "severity": "CRITICAL",
                "confidence": 4.2, "evidence": ["x"], "reasoning": "y",
            }]
        )
        with pytest.raises(LLMResponseError, match="validation"):
            PerceptionAgent(provider).analyse(
                facts.perception_facts(ctx.sim, ctx.settings, incident),
                raw_severity=incident.severity,
            )

    def test_an_invalid_enum_value_raises(self, ctx, incident) -> None:
        provider = ScriptedProvider([{**mission_verdict().model_dump(), "outlook": "PROBABLY_FINE"}])

        with pytest.raises(LLMResponseError, match="validation"):
            MissionAgent(provider).analyse(facts.mission_facts(ctx.sim, ctx.settings, incident))

    def test_no_answer_at_all_raises(self, ctx, incident) -> None:
        provider = ScriptedProvider([])

        with pytest.raises(LLMResponseError, match="no answer queued"):
            PerceptionAgent(provider).analyse(
                facts.perception_facts(ctx.sim, ctx.settings, incident),
                raw_severity=incident.severity,
            )


class TestFailure:
    """A failed agent must not produce something that looks like real analysis."""

    def test_an_api_failure_propagates_out_of_the_agent(self, ctx, incident) -> None:
        provider = FailingProvider(LLMCallError("gemini unavailable", attempts=3))

        with pytest.raises(LLMCallError):
            PerceptionAgent(provider).analyse(
                facts.perception_facts(ctx.sim, ctx.settings, incident),
                raw_severity=incident.severity,
            )

    def test_a_failed_branch_leaves_its_key_none_and_escalates(self, stranded, incident) -> None:
        """End to end: the graph survives, and a human is asked."""
        provider = FailingProvider(LLMCallError("rate limited", attempts=3))
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["perception"] is None
        assert final["mission_analysis"] is None
        assert final["resource_analysis"] is None
        assert len(final["errors"]) == 3
        assert all("rate limited" in e for e in final["errors"])
        assert final["decision"].action is ActionType.ESCALATE_TO_HUMAN
        assert final["decision"].requires_human

    def test_one_failed_branch_still_escalates(self, stranded, incident) -> None:
        """Two good analyses out of three is not enough to act on."""
        provider = ScriptedProvider(
            {
                **SCRIPT,
                # malformed: no confidence, no reasoning
                "ResourceVerdict": {"recommended_drone": "D2"},
            }
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["perception"] is not None
        assert final["resource_analysis"] is None
        assert final["decision"].action is ActionType.ESCALATE_TO_HUMAN
        assert "resource_analysis" in final["decision"].reasoning

    def test_no_silent_fallback_by_default(self, stranded, incident) -> None:
        """The default must not quietly substitute the deterministic analysis."""
        assert stranded.settings.llm_fallback_to_deterministic is False
        provider = FailingProvider(LLMCallError("boom"))
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["perception"] is None

    def test_opt_in_fallback_is_stamped_so_it_cannot_be_mistaken(self, incident) -> None:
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

        provider = FailingProvider(LLMCallError("boom"))
        ctx, graph = build_workflow(world, llm=provider)
        final = run_incident(ctx, raised, graph=graph)

        assert final["perception"] is not None
        assert final["perception"].produced_by == "deterministic-fallback"
        assert final["errors"], "the failure must still be recorded"
        assert final["decision"].action is not ActionType.ESCALATE_TO_HUMAN


# ---------------------------------------------------------------------------
# 7. LangGraph integration
# ---------------------------------------------------------------------------


class TestGraphIntegration:
    def test_agents_run_inside_the_existing_graph(self, stranded, incident) -> None:
        provider = ScriptedProvider(SCRIPT)
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["errors"] == []
        assert final["perception"].produced_by.startswith("scripted:")
        assert final["mission_analysis"].produced_by.startswith("scripted:")
        assert final["resource_analysis"].produced_by.startswith("scripted:")

    def test_the_graph_topology_is_unchanged(self, stranded) -> None:
        _, deterministic = build_workflow(stranded)
        _, with_agents = build_workflow(stranded, llm=ScriptedProvider(SCRIPT))

        assert set(deterministic.get_graph().nodes) == set(with_agents.get_graph().nodes)
        assert {(e.source, e.target) for e in deterministic.get_graph().edges} == {
            (e.source, e.target) for e in with_agents.get_graph().edges
        }

    def test_every_node_still_runs_exactly_once(self, stranded, incident) -> None:
        provider = ScriptedProvider(SCRIPT)
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        ran = [t.node for t in final["trace"]]
        for name in (*ANALYSIS_NODES, DECISION_NODE):
            assert ran.count(name) == 1

    def test_the_analyses_are_agent_produced(self, stranded, incident) -> None:
        """What Phase 4 is actually responsible for.

        This test used to assert the decision was still deterministic. Phase 5
        moved that boundary deliberately, so the assertion moved with it: the
        decision now has its own agent, and Phase 5's tests cover it.
        """
        provider = ScriptedProvider(SCRIPT)
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        for key in ("perception", "mission_analysis", "resource_analysis"):
            assert final[key].produced_by.startswith("scripted:")
        assert final["decision"].action is ActionType.RETURN_TO_SAFE_LOCATION
        assert final["decision"].location_id == "SL-01"

    def test_one_call_is_made_per_agent(self, stranded, incident) -> None:
        provider = ScriptedProvider(SCRIPT)
        ctx, graph = build_workflow(stranded, llm=provider)

        run_incident(ctx, incident, graph=graph)

        # Sorted, not ordered: the three analysis nodes run in one superstep
        # and the order they execute in is not a contract. The decision agent
        # (Phase 5) is the fourth call, after all three have finished.
        assert sorted(c["schema"] for c in provider.calls) == [
            "DecisionVerdict",
            "MissionVerdict",
            "PerceptionVerdict",
            "ResourceVerdict",
        ]

    def test_the_agents_still_change_nothing_in_the_simulator(self, stranded, incident) -> None:
        """Advisory mode, because Phase 6 added execution behind the safety engine."""
        provider = ScriptedProvider(SCRIPT)
        ctx, graph = build_workflow(stranded, llm=provider, execute_actions=False)
        before = stranded.snapshot()

        run_incident(ctx, incident, graph=graph)

        assert stranded.snapshot() == before

    def test_deterministic_mode_is_unaffected(self, stranded, incident) -> None:
        """Phase 3 behaviour with no provider, byte for byte."""
        ctx, graph = build_workflow(stranded)

        final = run_incident(ctx, incident, graph=graph)

        assert final["perception"].produced_by == "deterministic"
        assert final["errors"] == []


# ---------------------------------------------------------------------------
# Optional: the real API. Skipped unless a key is configured.
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestLiveGemini:
    """Optional. Runs only with a real key, and is never part of a normal run.

        LLM_API_KEY=... pytest -m integration

    Deliberately asserts shape and plausibility rather than exact values: a
    test that demands a specific severity from a live model is a test that
    will fail for reasons that have nothing to do with this codebase.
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

    def test_perception_against_the_real_model(self, live_provider, ctx, incident) -> None:
        result = PerceptionAgent(live_provider).analyse(
            facts.perception_facts(ctx.sim, ctx.settings, incident),
            raw_severity=incident.severity,
        )

        assert result.incident_type in set(IncidentType)
        assert result.severity in set(IncidentSeverity)
        assert 0.0 <= result.confidence <= 1.0
        assert result.evidence
        assert result.produced_by.startswith("gemini:")

    def test_resource_against_the_real_model(self, live_provider, ctx, incident) -> None:
        candidates = scored_candidates(ctx, incident)
        result = ResourceAgent(live_provider).analyse(
            facts.resource_facts(ctx.sim, ctx.settings, incident, candidates),
            candidates=candidates,
        )

        viable = {c.drone_id for c in candidates if c.is_viable}
        assert result.recommended_drone is None or result.recommended_drone in viable
