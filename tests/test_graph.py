"""Phase 3: the LangGraph workflow.

Four things the brief asks to be proven, and they are the four things that
would break silently if someone rewired the graph later:

1. **State propagation** — what a node writes is what the next node reads.
2. **Parallel branches** — perception, mission and resource run independently,
   in one superstep.
3. **Decision receives all required outputs** — and says so when it did not.
4. **The graph completes** — reaches END with a decision and no errors.

Plus the decision outcomes themselves, because a graph that runs and decides
the wrong thing is not much of an achievement.

No database and no model calls: Phase 3 is deterministic and offline.
"""

from __future__ import annotations

import pytest

from app.graph.nodes import (
    WorkflowContext,
    build_nodes,
    make_mission_node,
    make_perception_node,
    make_resource_node,
    reachable_sites,
    score_candidate,
)
from app.graph.state import (
    ActionType,
    DecisionOutput,
    MissionOutlook,
    PerceptionOutput,
    initial_state,
)
from app.graph.workflow import (
    ANALYSIS_NODES,
    DECISION_NODE,
    build_workflow,
    compile_graph,
    run_incident,
)
from app.simulator.events import (
    communication_lost,
    drone_failure,
    gps_degraded,
    obstacle_detected,
    scan_for_incidents,
    unusual_activity,
)
from app.simulator.models import (
    Coordinates,
    DroneCapability,
    IncidentSeverity,
    IncidentType,
)
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase3


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ctx(sim: DroneSimulator) -> WorkflowContext:
    return WorkflowContext(sim=sim)


@pytest.fixture
def workflow(sim: DroneSimulator):
    return build_workflow(sim)


@pytest.fixture
def stranded(sim: DroneSimulator) -> DroneSimulator:
    """D1, 40% through the high-priority inspection, unable to reach the dock.

    The same fixture the Phase 1 recovery tests use: 28% battery is above the
    20% critical threshold and still not enough to get home.
    """
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    return sim


def battery_incident(sim: DroneSimulator):
    incidents = scan_for_incidents(sim)
    assert incidents, "expected the scan to raise a battery incident"
    return incidents[0]


# ---------------------------------------------------------------------------
# 1. Graph structure
# ---------------------------------------------------------------------------


class TestGraphStructure:
    def test_graph_has_the_four_nodes(self, workflow) -> None:
        _, graph = workflow
        nodes = set(graph.get_graph().nodes)

        assert set(ANALYSIS_NODES) | {DECISION_NODE} <= nodes

    def test_start_fans_out_to_all_three_analysis_nodes(self, workflow) -> None:
        _, graph = workflow
        edges = {(e.source, e.target) for e in graph.get_graph().edges}

        for name in ANALYSIS_NODES:
            assert ("__start__", name) in edges

    def test_all_three_fan_in_to_the_decision(self, workflow) -> None:
        _, graph = workflow
        edges = {(e.source, e.target) for e in graph.get_graph().edges}

        for name in ANALYSIS_NODES:
            assert (name, DECISION_NODE) in edges
        assert (DECISION_NODE, "safety_engine") in edges  # Phase 6: never straight to END

    def test_no_edges_between_the_analysis_nodes(self, workflow) -> None:
        """The branch must stay parallel; an edge between siblings serialises it."""
        _, graph = workflow
        edges = {(e.source, e.target) for e in graph.get_graph().edges}

        for source in ANALYSIS_NODES:
            for target in ANALYSIS_NODES:
                assert (source, target) not in edges


# ---------------------------------------------------------------------------
# 2. State propagation and completion
# ---------------------------------------------------------------------------


class TestGraphRun:
    def test_graph_completes_without_errors(self, stranded, workflow) -> None:
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)

        assert final["errors"] == []
        assert final["decision"] is not None

    def test_every_node_ran_exactly_once(self, stranded, workflow) -> None:
        """Fan-in must not run the decision once per incoming edge."""
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)

        ran = [t.node for t in final["trace"]]
        for name in (*ANALYSIS_NODES, DECISION_NODE):
            assert ran.count(name) == 1, f"{name} ran {ran.count(name)} times"

    def test_the_decision_runs_after_all_three_analyses(self, stranded, workflow) -> None:
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)

        order = [t.node for t in final["trace"]]
        for name in ANALYSIS_NODES:
            assert order.index(name) < order.index(DECISION_NODE)

    def test_each_branch_wrote_its_own_key(self, stranded, workflow) -> None:
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)

        assert final["perception"] is not None
        assert final["mission_analysis"] is not None
        assert final["resource_analysis"] is not None

    def test_state_propagates_into_the_decision(self, stranded, workflow) -> None:
        """The decision reflects all three inputs, not just one."""
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)

        decision = final["decision"]
        assert decision.mission_id == final["mission_analysis"].mission_id  # from mission
        assert decision.action is not ActionType.ESCALATE_TO_HUMAN        # from perception
        assert (
            decision.extra_arguments.get("proposed_replacement")
            == final["resource_analysis"].recommended_drone
        )  # from resource

    def test_incident_is_carried_through_unchanged(self, stranded, workflow) -> None:
        ctx, graph = workflow
        incident = battery_incident(stranded)
        final = run_incident(ctx, incident, graph=graph)

        assert final["incident"].id == incident.id
        assert final["incident_coordinates"] == incident.coordinates

    def test_the_graph_does_not_touch_the_simulator(self, stranded) -> None:
        """The analysis and decision layers act on nothing.

        Phase 6 added an execution tail behind the safety engine, so this is
        asserted in advisory mode: the full workflow runs — analyses, decides,
        rules on safety — and stops before any tool.
        """
        ctx, graph = build_workflow(stranded, execute_actions=False)
        incident = battery_incident(stranded)
        before = stranded.snapshot()

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"] is not None
        assert final.get("tool_result") is None
        assert stranded.snapshot() == before

    def test_trace_records_timing_for_every_node(self, stranded, workflow) -> None:
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)

        # Four in Phase 3; Phase 6 appends safety and, when approved, a tool.
        assert len(final["trace"]) >= 4
        assert all(t.ok for t in final["trace"])
        assert all(t.duration_ms >= 0 for t in final["trace"])
        assert all(t.summary for t in final["trace"])

    def test_the_same_incident_can_be_replayed_on_its_thread(self, stranded) -> None:
        # Advisory mode: replaying a run that executes would be deciding about
        # a world the first run already changed, which is a different question.
        ctx, graph = build_workflow(stranded, execute_actions=False)
        incident = battery_incident(stranded)

        first = run_incident(ctx, incident, graph=graph, thread_id="t-1")
        second = run_incident(ctx, incident, graph=graph, thread_id="t-1")

        assert first["decision"].action is second["decision"].action


# ---------------------------------------------------------------------------
# 3. The branch really is parallel
# ---------------------------------------------------------------------------


class TestParallelIndependence:
    """Each analysis node must work from the incident alone.

    Calling them directly with a state that contains *only* the incident is
    the strongest available proof that none of them secretly depends on a
    sibling's output — if one did, it would fail here.
    """

    @pytest.mark.parametrize(
        "factory,key",
        [
            (make_perception_node, "perception"),
            (make_mission_node, "mission_analysis"),
            (make_resource_node, "resource_analysis"),
        ],
    )
    def test_node_runs_with_only_the_incident_in_state(
        self, stranded, ctx: WorkflowContext, factory, key: str
    ) -> None:
        node = factory(ctx)
        bare = initial_state(battery_incident(stranded))

        update = node(bare)

        assert update[key] is not None
        assert update["trace"][0].ok

    def test_the_three_branches_produce_disjoint_keys(self, stranded, ctx) -> None:
        """No two branch nodes write the same key, so no reducer is needed."""
        incident = battery_incident(stranded)
        nodes = build_nodes(ctx)
        written: list[set[str]] = []

        for name in ANALYSIS_NODES:
            update = nodes[name](initial_state(incident))
            written.append(set(update) - {"trace", "errors"})

        assert written[0] & written[1] == set()
        assert written[0] & written[2] == set()
        assert written[1] & written[2] == set()


# ---------------------------------------------------------------------------
# 4. Decision receives all required outputs — and copes when it does not
# ---------------------------------------------------------------------------


class TestIncompleteAnalysis:
    def test_a_missing_branch_escalates_rather_than_guessing(self, stranded, ctx) -> None:
        nodes = build_nodes(ctx)
        incident = battery_incident(stranded)

        state = initial_state(incident)
        state.update(build_nodes(ctx)["perception_agent"](state))
        # mission_analysis and resource_analysis deliberately absent

        update = nodes[DECISION_NODE](state)
        decision = update["decision"]

        assert decision.action is ActionType.ESCALATE_TO_HUMAN
        assert decision.requires_human
        assert "mission_analysis" in decision.reasoning
        assert "resource_analysis" in decision.reasoning

    def test_a_failing_node_is_contained_and_escalates(self, stranded, ctx, monkeypatch) -> None:
        """A node that raises must not abort the run — it must reach a human."""
        import app.graph.nodes as nodes_module

        def explode(_ctx, _mission_id):
            raise RuntimeError("simulated repository outage")

        monkeypatch.setattr(nodes_module, "mission_for", explode)

        _, graph = build_workflow(stranded)
        final = run_incident(WorkflowContext(sim=stranded), battery_incident(stranded), graph=graph)

        assert final["mission_analysis"] is None
        assert any("simulated repository outage" in e for e in final["errors"])
        assert final["decision"].action is ActionType.ESCALATE_TO_HUMAN
        assert final["decision"].requires_human
        assert any(not t.ok for t in final["trace"])


# ---------------------------------------------------------------------------
# 5. Perception's judgement
# ---------------------------------------------------------------------------


class TestPerception:
    def test_unreachable_dock_escalates_severity_above_the_threshold(
        self, stranded, ctx
    ) -> None:
        """The revision that justifies having a perception agent at all.

        28% is above the 20% critical line, so the raw event is a WARNING.
        Perception escalates it because the drone cannot reach the dock.
        """
        incident = battery_incident(stranded)
        assert incident.severity is IncidentSeverity.WARNING

        update = make_perception_node(ctx)(initial_state(incident))
        perception: PerceptionOutput = update["perception"]

        assert perception.severity is IncidentSeverity.CRITICAL
        assert perception.severity_changed
        assert any("cannot reach the dock" in line for line in perception.evidence)

    def test_battery_over_the_dock_is_not_escalated(self, sim, ctx) -> None:
        """Same battery, different position, different verdict."""
        sim.get_drone("D1").battery = 28.0  # sitting on the dock
        incident = battery_incident(sim)

        perception = make_perception_node(ctx)(initial_state(incident))["perception"]

        assert perception.severity is IncidentSeverity.WARNING
        assert not perception.severity_changed

    def test_visual_cues_stay_low_confidence(self, sim, ctx) -> None:
        incident = unusual_activity(sim, "D1", image_path="data/frames/x.jpg")

        perception = make_perception_node(ctx)(initial_state(incident))["perception"]

        assert perception.confidence < 0.5

    def test_drone_failure_is_always_critical(self, sim, ctx) -> None:
        incident = drone_failure(sim, "D1")

        perception = make_perception_node(ctx)(initial_state(incident))["perception"]

        assert perception.severity is IncidentSeverity.CRITICAL
        assert perception.requires_immediate_action


# ---------------------------------------------------------------------------
# 6. Mission analysis
# ---------------------------------------------------------------------------


class TestMissionAnalysis:
    def test_reports_progress_and_remaining_work(self, stranded, ctx) -> None:
        analysis = make_mission_node(ctx)(initial_state(battery_incident(stranded)))[
            "mission_analysis"
        ]

        assert analysis.mission_id == "M001"
        assert analysis.progress == pytest.approx(40.0)
        assert analysis.remaining_work == pytest.approx(60.0)
        assert analysis.remaining_minutes == pytest.approx(36.0)

    def test_flags_that_work_would_be_lost(self, stranded, ctx) -> None:
        analysis = make_mission_node(ctx)(initial_state(battery_incident(stranded)))[
            "mission_analysis"
        ]
        assert analysis.checkpoint_needed
        assert analysis.resume_checkpoint is None

    def test_a_saved_checkpoint_clears_the_flag(self, stranded, ctx) -> None:
        stranded.save_checkpoint("M001", "ZONE_B_GRID_14")

        analysis = make_mission_node(ctx)(initial_state(battery_incident(stranded)))[
            "mission_analysis"
        ]

        assert analysis.resume_checkpoint == "ZONE_B_GRID_14"
        assert not analysis.checkpoint_needed

    def test_a_drone_with_no_mission_is_unaffected(self, sim, ctx) -> None:
        incident = gps_degraded(sim, "D3")

        analysis = make_mission_node(ctx)(initial_state(incident))["mission_analysis"]

        assert analysis.outlook is MissionOutlook.UNAFFECTED
        assert analysis.mission_id is None

    def test_critical_incident_on_a_high_priority_mission_needs_a_handover(
        self, stranded, ctx
    ) -> None:
        incident = drone_failure(stranded, "D1")

        analysis = make_mission_node(ctx)(initial_state(incident))["mission_analysis"]

        assert analysis.outlook is MissionOutlook.NEEDS_HANDOVER


# ---------------------------------------------------------------------------
# 7. Resource ranking
# ---------------------------------------------------------------------------


class TestResourceRanking:
    def test_capability_is_a_hard_gate(self, stranded, ctx) -> None:
        """D3 and D4 have no thermal camera; no battery level rescues them."""
        analysis = make_resource_node(ctx)(initial_state(battery_incident(stranded)))[
            "resource_analysis"
        ]
        by_id = {c.drone_id: c for c in analysis.candidates}

        assert by_id["D3"].disqualified_because.startswith("missing capabilities")
        assert by_id["D4"].disqualified_because.startswith("missing capabilities")
        assert by_id["D3"].suitability == 0.0

    def test_maintenance_flagged_drones_are_disqualified(self, stranded, ctx) -> None:
        stranded.flag_maintenance("D5", reason="test")

        analysis = make_resource_node(ctx)(initial_state(battery_incident(stranded)))[
            "resource_analysis"
        ]
        by_id = {c.drone_id: c for c in analysis.candidates}

        assert "not assignable" in by_id["D5"].disqualified_because
        assert analysis.recommended_drone == "D2"

    def test_proximity_can_beat_a_bigger_battery(self, stranded, ctx) -> None:
        """The explicit check that this is not 'highest battery wins'.

        D5 is given less charge than D2 but parked on the work site. It should
        win on endurance-after-transit and proximity.
        """
        target = stranded.get_mission("M001").target
        stranded.get_drone("D5").coordinates = target
        stranded.get_drone("D5").battery = 70.0
        stranded.get_drone("D2").battery = 92.0

        analysis = make_resource_node(ctx)(initial_state(battery_incident(stranded)))[
            "resource_analysis"
        ]
        by_id = {c.drone_id: c for c in analysis.candidates}

        assert analysis.recommended_drone == "D5"
        assert by_id["D5"].battery < by_id["D2"].battery
        assert by_id["D5"].suitability_factors["proximity"] > by_id["D2"].suitability_factors[
            "proximity"
        ]

    def test_a_drone_that_cannot_finish_and_recover_is_disqualified(
        self, stranded, ctx
    ) -> None:
        """Reaching the work is not enough; it has to get home afterwards."""
        for drone_id in ("D2", "D5"):
            stranded.get_drone(drone_id).battery = 30.0

        analysis = make_resource_node(ctx)(initial_state(battery_incident(stranded)))[
            "resource_analysis"
        ]

        assert analysis.recommended_drone is None
        assert analysis.viable_count == 0
        assert all(
            "not finish and recover" in c.disqualified_because or "cannot reach" in c.disqualified_because
            for c in analysis.candidates
            if c.has_required_capabilities
        )

    def test_the_incident_drone_is_never_its_own_replacement(self, stranded, ctx) -> None:
        analysis = make_resource_node(ctx)(initial_state(battery_incident(stranded)))[
            "resource_analysis"
        ]

        assert "D1" not in {c.drone_id for c in analysis.candidates}

    def test_every_drone_considered_is_explained(self, stranded, ctx) -> None:
        """A reviewer asking 'why not D5?' gets an answer from the record."""
        analysis = make_resource_node(ctx)(initial_state(battery_incident(stranded)))[
            "resource_analysis"
        ]

        assert analysis.considered_count == len(stranded.drones) - 1
        for candidate in analysis.candidates:
            assert candidate.is_viable or candidate.disqualified_because
            assert candidate.feasibility_reason

    def test_conflict_penalises_a_committed_drone(self, stranded, ctx) -> None:
        mission = stranded.get_mission("M001")
        free = score_candidate(ctx, stranded.get_drone("D2"), mission)

        stranded.assign_mission("M002", "D2")
        committed = score_candidate(ctx, stranded.get_drone("D2"), mission)

        assert committed.suitability_factors["conflict"] < free.suitability_factors["conflict"]
        assert committed.conflicting_mission == "M002"


# ---------------------------------------------------------------------------
# 8. Decision outcomes
# ---------------------------------------------------------------------------


class TestDecisionOutcomes:
    def test_reachable_dock_means_return_to_dock(self, sim, workflow) -> None:
        ctx, graph = workflow
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 20.0)
        sim.get_drone("D1").battery = 34.0  # low, but the dock is in reach

        final = run_incident(ctx, battery_incident(sim), graph=graph)
        decision = final["decision"]

        assert decision.action is ActionType.RETURN_TO_MAIN_DOCK
        assert decision.location_id == sim.main_dock.id

    def test_unreachable_dock_means_a_safe_pad(self, stranded, workflow) -> None:
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)
        decision = final["decision"]

        assert decision.action is ActionType.RETURN_TO_SAFE_LOCATION
        assert decision.location_id == "SL-01"

    def test_charging_pads_are_preferred_over_bare_ones(self, stranded, workflow) -> None:
        """A drone that can recover itself beats one that needs a ground crew."""
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)

        chosen = stranded.get_site(final["decision"].location_id)
        assert chosen.has_charging

    def test_nothing_reachable_escalates(self, stranded, workflow) -> None:
        ctx, graph = workflow
        stranded.get_drone("D1").battery = 4.0

        final = run_incident(ctx, battery_incident(stranded), graph=graph)
        decision = final["decision"]

        assert decision.action is ActionType.ESCALATE_TO_HUMAN
        assert decision.requires_human
        assert "no safe automatic action" in decision.reasoning.lower()

    def test_the_replacement_is_proposed_not_executed(self, stranded, workflow) -> None:
        """Precedence: the aircraft comes down first; the handover follows."""
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)
        decision = final["decision"]

        assert decision.action is ActionType.RETURN_TO_SAFE_LOCATION
        assert decision.extra_arguments["proposed_replacement"] == "D2"
        assert stranded.get_mission("M001").assigned_drone == "D1"  # nothing executed

    def test_no_replacement_still_recovers_the_aircraft(self, stranded, workflow) -> None:
        ctx, graph = workflow
        stranded.flag_maintenance("D2", reason="test")
        stranded.flag_maintenance("D5", reason="test")

        final = run_incident(ctx, battery_incident(stranded), graph=graph)
        decision = final["decision"]

        assert decision.action is ActionType.RETURN_TO_SAFE_LOCATION
        assert "proposed_replacement" not in decision.extra_arguments

    def test_link_loss_escalates_rather_than_dispatching(self, stranded, workflow) -> None:
        ctx, graph = workflow
        incident = communication_lost(stranded, "D1", silent_seconds=90)

        decision = run_incident(ctx, incident, graph=graph)["decision"]

        assert decision.action is ActionType.ESCALATE_TO_HUMAN
        assert "DISPATCH_DRONE" in decision.alternatives_considered

    def test_a_brief_dropout_needs_no_action(self, stranded, workflow) -> None:
        ctx, graph = workflow
        incident = communication_lost(stranded, "D1", silent_seconds=8)

        decision = run_incident(ctx, incident, graph=graph)["decision"]

        assert decision.action is ActionType.CONTINUE_MISSION

    def test_degraded_gps_pauses_the_survey(self, stranded, workflow) -> None:
        ctx, graph = workflow
        incident = gps_degraded(stranded, "D1", fix_quality=0.35)

        decision = run_incident(ctx, incident, graph=graph)["decision"]

        assert decision.action is ActionType.PAUSE_MISSION

    def test_a_distant_obstacle_does_not_stop_the_mission(self, stranded, workflow) -> None:
        ctx, graph = workflow
        incident = obstacle_detected(stranded, "D1", distance_m=25.0)

        decision = run_incident(ctx, incident, graph=graph)["decision"]

        assert decision.action is ActionType.CONTINUE_MISSION

    def test_a_close_obstacle_pauses(self, stranded, workflow) -> None:
        ctx, graph = workflow
        incident = obstacle_detected(stranded, "D1", distance_m=3.0)

        decision = run_incident(ctx, incident, graph=graph)["decision"]

        assert decision.action is ActionType.PAUSE_MISSION

    def test_low_confidence_unusual_activity_escalates(self, stranded, workflow) -> None:
        """A raw visual cue is not grounds for dispatching drones."""
        ctx, graph = workflow
        incident = unusual_activity(stranded, "D1", image_path="data/frames/x.jpg")

        decision = run_incident(ctx, incident, graph=graph)["decision"]

        assert decision.action is ActionType.ESCALATE_TO_HUMAN
        assert "SEND_SECURITY_ALERT" in decision.alternatives_considered

    def test_confidence_is_blended_from_the_three_analyses(self, stranded, workflow) -> None:
        ctx, graph = workflow
        final = run_incident(ctx, battery_incident(stranded), graph=graph)

        expected = (
            0.4 * final["perception"].confidence
            + 0.3 * final["mission_analysis"].confidence
            + 0.3 * final["resource_analysis"].confidence
        )
        assert final["decision"].confidence == pytest.approx(round(expected, 3))

    def test_low_confidence_forces_human_review(self, stranded, ctx, monkeypatch) -> None:
        nodes = build_nodes(ctx)
        state = initial_state(battery_incident(stranded))
        for name in ANALYSIS_NODES:
            state.update(nodes[name](state))
        state["perception"].confidence = 0.1
        state["mission_analysis"].confidence = 0.1
        state["resource_analysis"].confidence = 0.1

        decision = nodes[DECISION_NODE](state)["decision"]

        assert decision.requires_human
        assert "threshold" in decision.reasoning


# ---------------------------------------------------------------------------
# 9. State helpers
# ---------------------------------------------------------------------------


class TestStateContract:
    def test_initial_state_seeds_the_reducer_lists(self) -> None:
        from app.simulator.models import Incident

        incident = Incident(id="INC-9999", type=IncidentType.LOW_BATTERY, drone_id="D1")
        state = initial_state(incident)

        assert state["errors"] == []
        assert state["trace"] == []
        assert state["rag_context"] == []
        assert state["memory_context"] == []

    def test_tool_arguments_omit_unset_fields(self) -> None:
        decision = DecisionOutput(
            action=ActionType.RETURN_TO_SAFE_LOCATION,
            drone_id="D1",
            location_id="SL-01",
            reasoning="test",
        )
        assert decision.tool_arguments() == {"drone_id": "D1", "location_id": "SL-01"}

    def test_tool_arguments_include_extras(self) -> None:
        decision = DecisionOutput(
            action=ActionType.REASSIGN_MISSION,
            drone_id="D2",
            mission_id="M001",
            resume_point="ZONE_B_GRID_14",
            extra_arguments={"note": "handover"},
            reasoning="test",
        )
        arguments = decision.tool_arguments()

        assert arguments["resume_point"] == "ZONE_B_GRID_14"
        assert arguments["note"] == "handover"


# ---------------------------------------------------------------------------
# 10. Deterministic helpers that outlive Phase 4
# ---------------------------------------------------------------------------


class TestSiteSelection:
    def test_sites_are_ordered_dock_then_charging_then_bare(self, sim, ctx) -> None:
        drone = sim.get_drone("D1")  # full battery at the dock: everything is reachable
        ordered = [site.id for site, _ in reachable_sites(ctx, drone)]

        assert ordered[0] == sim.main_dock.id
        assert ordered.index("SL-01") < ordered.index("SL-02")  # SL-01 has charging

    def test_unusable_sites_are_never_offered(self, sim, ctx) -> None:
        drone = sim.get_drone("D1")
        offered = {site.id for site, _ in reachable_sites(ctx, drone)}

        assert "SL-03" not in offered  # OFFLINE
        assert "SL-04" not in offered  # RESTRICTED


class TestPersistedDecision:
    """The graph's proposal reaches PostgreSQL when a persister is attached."""

    pytestmark = pytest.mark.db

    def test_decision_row_is_written(self, persisted_sim, db_factory) -> None:
        from app.memory.session import UnitOfWork

        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        incident = battery_incident(sim)

        ctx, graph = build_workflow(sim, persister=persister)
        final = run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            rows = uow.decisions.for_incident(incident.id)

        assert len(rows) == 1
        assert rows[0].action == final["decision"].action.value
        assert rows[0].selected_drone == "D1"
        assert rows[0].arguments["location_id"] == "SL-01"
