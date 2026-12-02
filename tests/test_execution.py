"""Phase 6: safety routing, execution and human-in-the-loop, end to end.

The mandatory tests from section 23 of the brief live in
``TestNothingUnsafeExecutes``:

    REJECTED       -> no tool, no state change
    HUMAN_REQUIRED -> no execution before the human answers
    HUMAN_REJECTED -> no execution at all

and the complete successful scenario from section 24 is
``TestApprovedScenario::test_incident_to_executed_handover``.

Deterministic throughout except where a scripted provider is needed to steer
the decision; no live API is called anywhere.
"""

from __future__ import annotations

import pytest

from app.graph import (
    HUMAN_NODE,
    SAFETY_NODE,
    TOOL_NODE,
    awaiting_human,
    build_workflow,
    resume_with_human,
    run_incident,
)
from app.graph.state import ActionType, SafetyVerdict
from app.llm.fake import ScriptedProvider
from app.safety import APPROVALS
from app.simulator.events import scan_for_incidents
from app.simulator.models import DroneStatus, MissionStatus, SiteOperationalStatus
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase6

THREAD = "phase6-thread"


@pytest.fixture(autouse=True)
def clean_approvals():
    APPROVALS.revoke_all()
    yield
    APPROVALS.revoke_all()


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


def script(**decision_fields) -> ScriptedProvider:
    """The Phase 4 analyses plus a steerable decision."""
    from tests.test_agents import SCRIPT, decision_verdict

    return ScriptedProvider({**SCRIPT, "DecisionVerdict": decision_verdict(**decision_fields)})


# ---------------------------------------------------------------------------
# C. Routing
# ---------------------------------------------------------------------------


class TestRouting:
    def test_the_graph_has_the_phase_6_tail(self, stranded) -> None:
        _, graph = build_workflow(stranded)
        nodes = set(graph.get_graph().nodes)
        edges = {(e.source, e.target) for e in graph.get_graph().edges}

        assert {SAFETY_NODE, HUMAN_NODE, TOOL_NODE} <= nodes
        assert ("decision_agent", SAFETY_NODE) in edges
        # The decision has no edge to a tool. Every path goes through safety.
        assert ("decision_agent", TOOL_NODE) not in edges

    def test_approved_routes_to_the_tool(self, stranded, incident) -> None:
        ctx, graph = build_workflow(stranded)

        final = run_incident(ctx, incident, graph=graph)

        assert final["safety_result"].verdict is SafetyVerdict.APPROVED
        assert final["tool_result"].status == "SUCCEEDED"
        assert [t.node for t in final["trace"]][-1] == TOOL_NODE

    def test_rejected_does_not_reach_the_tool(self, stranded, incident) -> None:
        # Take away the only reachable pad: now nothing is reachable, and the
        # decision escalates rather than proposing a landing.
        stranded.get_drone("D1").battery = 4.0
        ctx, graph = build_workflow(stranded)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].action is ActionType.ESCALATE_TO_HUMAN
        assert final["safety_result"].verdict is SafetyVerdict.HUMAN_REQUIRED
        assert final.get("tool_result") is None

    def test_an_unsafe_proposal_is_rejected_and_stops(self, stranded, incident) -> None:
        """A decision that proposes the unreachable dock gets no further."""
        provider = script(action=ActionType.RETURN_TO_MAIN_DOCK, location_id=None)
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].action is ActionType.RETURN_TO_MAIN_DOCK
        assert final["safety_result"].verdict is SafetyVerdict.REJECTED
        assert "site_is_reachable" in final["safety_result"].failed_checks
        assert final.get("tool_result") is None
        assert [t.node for t in final["trace"]][-1] == SAFETY_NODE

    def test_advisory_mode_never_reaches_a_tool(self, stranded, incident) -> None:
        ctx, graph = build_workflow(stranded, execute_actions=False)
        before = stranded.snapshot()

        final = run_incident(ctx, incident, graph=graph)

        assert final["safety_result"].verdict is SafetyVerdict.APPROVED
        assert final.get("tool_result") is None
        assert stranded.snapshot() == before


# ---------------------------------------------------------------------------
# 23. The mandatory security tests
# ---------------------------------------------------------------------------


class TestNothingUnsafeExecutes:
    def test_rejected_means_no_tool_and_no_state_change(self, stranded, incident) -> None:
        """UNSAFE DECISION -> SAFETY ENGINE -> REJECTED -> no execution."""
        provider = script(action=ActionType.RETURN_TO_MAIN_DOCK, location_id=None)
        ctx, graph = build_workflow(stranded, llm=provider)
        before = stranded.snapshot()

        final = run_incident(ctx, incident, graph=graph)

        assert final["safety_result"].verdict is SafetyVerdict.REJECTED
        assert final.get("tool_result") is None
        assert stranded.snapshot() == before
        assert stranded.get_drone("D1").status is DroneStatus.ACTIVE
        assert stranded.get_drone("D1").battery == pytest.approx(28.0)

    def test_human_required_executes_nothing_before_approval(
        self, stranded, incident
    ) -> None:
        """HUMAN_REQUIRED -> the run suspends with nothing done."""
        provider = script(requires_human=True)
        ctx, graph = build_workflow(stranded, llm=provider)
        before = stranded.snapshot()

        final = run_incident(ctx, incident, graph=graph, thread_id=THREAD)

        assert final["safety_result"].verdict is SafetyVerdict.HUMAN_REQUIRED
        assert final.get("tool_result") is None
        assert awaiting_human(graph, THREAD)
        assert stranded.snapshot() == before
        assert APPROVALS.outstanding() == 0  # nothing was even authorised

    def test_human_rejection_executes_nothing(self, stranded, incident) -> None:
        """HUMAN_REJECTED -> the run ends, still having done nothing."""
        provider = script(requires_human=True)
        ctx, graph = build_workflow(stranded, llm=provider)
        before = stranded.snapshot()

        run_incident(ctx, incident, graph=graph, thread_id=THREAD)
        final = resume_with_human(
            graph, THREAD, approved=False, responder="sam", note="ground crew en route"
        )

        assert final["human_response"].approved is False
        assert final.get("tool_result") is None
        assert stranded.snapshot() == before
        assert APPROVALS.outstanding() == 0

    def test_a_resume_with_no_answer_is_treated_as_a_refusal(
        self, stranded, incident
    ) -> None:
        """Silence is not consent when the question is whether to move a drone."""
        provider = script(requires_human=True)
        ctx, graph = build_workflow(stranded, llm=provider)
        before = stranded.snapshot()

        run_incident(ctx, incident, graph=graph, thread_id=THREAD)
        final = graph.invoke(None, config={"configurable": {"thread_id": THREAD}})

        assert final["human_response"].approved is False
        assert final.get("tool_result") is None
        assert stranded.snapshot() == before


# ---------------------------------------------------------------------------
# C. Human in the loop
# ---------------------------------------------------------------------------


class TestHumanInTheLoop:
    def test_approval_resumes_and_executes(self, stranded, incident) -> None:
        provider = script(requires_human=True)
        ctx, graph = build_workflow(stranded, llm=provider)

        suspended = run_incident(ctx, incident, graph=graph, thread_id=THREAD)
        assert suspended.get("tool_result") is None

        final = resume_with_human(graph, THREAD, approved=True, responder="sam")

        assert final["human_response"].approved is True
        assert final["safety_result"].verdict is SafetyVerdict.APPROVED
        assert final["tool_result"].status == "SUCCEEDED"
        assert stranded.get_drone("D1").status is DroneStatus.LANDED

    def test_the_approval_records_who_authorised_it(self, stranded, incident) -> None:
        provider = script(requires_human=True)
        ctx, graph = build_workflow(stranded, llm=provider)

        run_incident(ctx, incident, graph=graph, thread_id=THREAD)
        final = resume_with_human(graph, THREAD, approved=True, responder="sam")

        assert "sam approved" in final["safety_result"].reason

    def test_approval_does_not_bypass_validation(self, stranded, incident) -> None:
        """Section 17. The world moved while the operator was deciding.

        The pad goes offline between the escalation and the answer. The human
        says yes; the drone stays where it is.
        """
        provider = script(requires_human=True)
        ctx, graph = build_workflow(stranded, llm=provider)

        run_incident(ctx, incident, graph=graph, thread_id=THREAD)
        stranded.get_site("SL-01").operational_status = SiteOperationalStatus.OFFLINE
        before = stranded.snapshot()

        final = resume_with_human(graph, THREAD, approved=True, responder="sam")

        assert final["safety_result"].verdict is SafetyVerdict.REJECTED
        assert "site_is_usable" in final["safety_result"].failed_checks
        assert final["tool_result"].status == "BLOCKED"
        assert stranded.snapshot() == before

    def test_a_run_that_needs_no_human_does_not_suspend(self, stranded, incident) -> None:
        ctx, graph = build_workflow(stranded)

        run_incident(ctx, incident, graph=graph, thread_id=THREAD)

        assert not awaiting_human(graph, THREAD)

    def test_a_security_alert_requires_a_human_by_policy(self, stranded) -> None:
        from app.simulator.events import unusual_activity

        visual = unusual_activity(stranded, "D1", image_path="data/frames/x.jpg")
        provider = script(
            action=ActionType.SEND_SECURITY_ALERT,
            drone_id="D1",
            location_id=None,
            proposed_replacement=None,
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, visual, graph=graph, thread_id=THREAD)

        assert final["safety_result"].verdict is SafetyVerdict.HUMAN_REQUIRED
        assert awaiting_human(graph, THREAD)

        resumed = resume_with_human(graph, THREAD, approved=True, responder="sam")

        assert resumed["tool_result"].status == "SUCCEEDED"
        assert resumed["tool_result"].tool_name == "send_security_alert"


# ---------------------------------------------------------------------------
# 24. The complete successful scenario
# ---------------------------------------------------------------------------


class TestApprovedScenario:
    def test_incident_to_executed_handover(self, stranded) -> None:
        """Incident -> agents -> decision -> safety APPROVED -> tool -> state changed.

        D1 is stopped at a checkpoint and cannot finish. D2 is available, has
        the thermal payload, enough charge, and no conflicting mission. The
        decision proposes the handover, the engine validates every constraint
        against live state, and the tool carries it out.
        """
        stranded.save_checkpoint("M001", "ZONE_B_GRID_14")
        stranded.interrupt_mission("M001")
        incident = scan_for_incidents(stranded)[0]

        provider = script(
            action=ActionType.REASSIGN_MISSION,
            drone_id="D2",
            location_id=None,
            proposed_replacement=None,
            reasoning="D1 cannot finish; D2 is viable and carries the thermal payload.",
        )
        ctx, graph = build_workflow(stranded, llm=provider)

        final = run_incident(ctx, incident, graph=graph)

        # The proposal
        assert final["decision"].action is ActionType.REASSIGN_MISSION
        assert final["decision"].drone_id == "D2"

        # The ruling
        safety = final["safety_result"]
        assert safety.verdict is SafetyVerdict.APPROVED
        assert safety.failed_checks == []
        assert {"drone_has_capabilities", "can_finish_and_recover", "no_resource_conflict"} <= {
            c.name for c in safety.checks
        }

        # The execution
        assert final["tool_result"].tool_name == "reassign_mission"
        assert final["tool_result"].status == "SUCCEEDED"

        # The world
        mission = stranded.get_mission("M001")
        assert mission.assigned_drone == "D2"
        assert mission.previous_drones == ["D1"]
        assert mission.status is MissionStatus.RECOVERING
        assert mission.resume_point == "ZONE_B_GRID_14"
        assert mission.progress == pytest.approx(40.0)  # not restarted
        assert stranded.get_drone("D2").current_mission == "M001"
        assert stranded.get_drone("D1").current_mission is None

    def test_the_approval_was_spent_exactly_once(self, stranded, incident) -> None:
        ctx, graph = build_workflow(stranded)

        run_incident(ctx, incident, graph=graph)

        assert APPROVALS.outstanding() == 0


# ---------------------------------------------------------------------------
# D. Persistence
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestPersistence:
    def test_the_verdict_and_the_action_are_recorded(self, persisted_sim, db_factory) -> None:
        from app.memory.session import UnitOfWork

        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        incident = scan_for_incidents(sim)[0]

        ctx, graph = build_workflow(sim, persister=persister)
        final = run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            decisions = uow.decisions.for_incident(incident.id)
            actions = uow.actions.for_decision(decisions[0].id)
            drone = uow.drones.get("D1")

        assert len(decisions) == 1
        assert decisions[0].safety_verdict == "APPROVED"
        assert decisions[0].safety_checks["checks"], "the individual checks are stored"

        assert len(actions) == 1
        assert actions[0].tool_name == "return_to_safe_location"
        assert actions[0].status == "SUCCEEDED"

        # The fleet change went through the existing write-through persistence.
        assert drone.status is DroneStatus.LANDED
        assert final["tool_result"].status == "SUCCEEDED"

    def test_a_rejected_proposal_records_the_verdict_and_no_action(
        self, persisted_sim, db_factory
    ) -> None:
        from app.memory.session import UnitOfWork

        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        incident = scan_for_incidents(sim)[0]

        provider = script(action=ActionType.RETURN_TO_MAIN_DOCK, location_id=None)
        ctx, graph = build_workflow(sim, persister=persister, llm=provider)
        run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            decisions = uow.decisions.for_incident(incident.id)
            actions = uow.actions.for_decision(decisions[0].id)

        assert decisions[0].safety_verdict == "REJECTED"
        assert actions == []
