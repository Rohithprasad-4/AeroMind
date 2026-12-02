"""Phase 9: persistent incident memory — writing it, retrieving it, and its limits.

Three claims are worth reading first:

``TestCurrentStateWins`` (section 19, mandatory) — memory says D3 was suitable,
the fleet says D3 is unavailable, and the decision context reflects the fleet.

``TestMemoryChangesNothing`` (section 20) — retrieval is read-only. It cannot
move a drone, reach a tool or touch the safety engine, and it never mentions a
mutator by name.

``TestOutcomeClassification`` — a proposal is not an execution and an execution
is not an outcome. A handover the safety engine rejected must never be stored
as a precedent for anything having worked.

The persistence classes are marked ``db`` and talk to a real PostgreSQL,
because a mocked database test proves the mock works. The classification and
graph-wiring classes need no database at all.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from app.config import Settings
from app.graph import build_workflow, run_incident
from app.graph.facts import decision_facts
from app.graph.state import (
    ActionType,
    DecisionOutput,
    HumanResponse,
    PastIncident,
    RecoveryResult,
    RecoveryStatus,
    RecurrencePattern,
    SafetyResult,
    SafetyVerdict,
    ToolResult,
    initial_state,
)
from app.llm.fake import ScriptedProvider
from app.memory.journal import MemoryRecord, Outcome, summarise_outcome
from app.memory.recall import (
    SAME_DRONE,
    SAME_TYPE,
    IncidentMemoryRecall,
    MemoryContext,
    to_past_incident,
)
from app.memory.session import UnitOfWork
from app.simulator.events import communication_lost, gps_degraded, scan_for_incidents
from app.simulator.models import DroneStatus, IncidentSeverity, IncidentType
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def analyses_provider() -> ScriptedProvider:
    from tests.test_agents import SCRIPT

    return ScriptedProvider(SCRIPT)


def a_memory(**overrides) -> dict:
    """The keyword arguments for one stored memory."""
    base = dict(
        incident_id="INC-0001",
        incident_type=IncidentType.COMMUNICATION_LOST,
        severity=IncidentSeverity.CRITICAL,
        drone_id="D1",
        mission_id="M001",
        incident_summary="D1 lost its command link mid-mission.",
        proposed_action="RETURN_TO_SAFE_LOCATION",
        executed_action="RETURN_TO_SAFE_LOCATION",
        decision_reason="Nearest usable pad with charging.",
        decision_confidence=0.88,
        safety_verdict="APPROVED",
        outcome=Outcome.EXECUTED,
        outcome_summary="D1 diverted to SL-01 and landed.",
    )
    base.update(overrides)
    return base


def a_decision(action: ActionType = ActionType.RETURN_TO_SAFE_LOCATION) -> DecisionOutput:
    return DecisionOutput(
        action=action,
        drone_id="D1",
        mission_id="M001",
        location_id="SL-01",
        confidence=0.88,
        reasoning="SL-01 is the only reachable pad.",
    )


def a_state(sim, incident, **overrides):
    state = initial_state(incident)
    state["decision"] = a_decision()
    state.update(overrides)
    return state


# ---------------------------------------------------------------------------
# A. What gets written  (section 3: proposed / executed / outcome)
# ---------------------------------------------------------------------------


class TestOutcomeClassification:
    """A proposal is not an execution, and an execution is not an outcome."""

    @pytest.fixture
    def incident(self, sim: DroneSimulator):
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        return communication_lost(sim, "D1")

    def test_a_successful_execution_records_what_ran(self, sim, incident) -> None:
        state = a_state(
            sim,
            incident,
            safety_result=SafetyResult(verdict=SafetyVerdict.APPROVED, reason="ok"),
            tool_result=ToolResult(
                tool_name="return_to_safe_location",
                status="SUCCEEDED",
                result={"message": "D1 landed at SL-01"},
            ),
        )

        record = summarise_outcome(state)

        assert record.outcome == Outcome.EXECUTED
        assert record.proposed_action == "RETURN_TO_SAFE_LOCATION"
        assert record.executed_action == "RETURN_TO_SAFE_LOCATION"
        assert "SL-01" in record.outcome_summary

    def test_a_rejected_proposal_records_no_executed_action(self, sim, incident) -> None:
        """The one thing memory must never do: make a refusal look like a success."""
        state = a_state(
            sim,
            incident,
            safety_result=SafetyResult(
                verdict=SafetyVerdict.REJECTED,
                reason="site_is_reachable — D1 -> MD-01 is short by 1.3%",
            ),
        )

        record = summarise_outcome(state)

        assert record.outcome == Outcome.REJECTED
        assert record.proposed_action == "RETURN_TO_SAFE_LOCATION"
        assert record.executed_action is None
        assert "short by" in record.outcome_summary

    def test_a_declined_escalation_is_not_an_execution(self, sim, incident) -> None:
        state = a_state(
            sim,
            incident,
            safety_result=SafetyResult(verdict=SafetyVerdict.HUMAN_REQUIRED, reason="low"),
            human_response=HumanResponse(
                approved=False, responder="sam", note="ground crew en route"
            ),
        )

        record = summarise_outcome(state)

        assert record.outcome == Outcome.DECLINED
        assert record.executed_action is None
        assert record.human_approved is False
        assert record.human_responder == "sam"

    def test_a_human_approved_execution_says_so(self, sim, incident) -> None:
        """Section 13: do not claim autonomous execution if a person approved it."""
        state = a_state(
            sim,
            incident,
            safety_result=SafetyResult(verdict=SafetyVerdict.APPROVED, reason="ok"),
            human_response=HumanResponse(approved=True, responder="sam"),
            tool_result=ToolResult(
                tool_name="return_to_safe_location", status="SUCCEEDED", result={}
            ),
        )

        record = summarise_outcome(state)

        assert record.human_approved is True
        assert record.human_responder == "sam"
        assert record.executed_action == "RETURN_TO_SAFE_LOCATION"

    def test_no_human_involved_leaves_the_field_unset(self, sim, incident) -> None:
        """None means nobody was asked; False means somebody said no."""
        state = a_state(
            sim,
            incident,
            safety_result=SafetyResult(verdict=SafetyVerdict.APPROVED, reason="ok"),
            tool_result=ToolResult(tool_name="x", status="SUCCEEDED", result={}),
        )

        assert summarise_outcome(state).human_approved is None

    def test_a_failed_tool_is_not_an_executed_action(self, sim, incident) -> None:
        state = a_state(
            sim,
            incident,
            safety_result=SafetyResult(verdict=SafetyVerdict.APPROVED, reason="ok"),
            tool_result=ToolResult(
                tool_name="return_to_safe_location",
                status="FAILED",
                error="SimulationError: the pad is occupied",
            ),
        )

        record = summarise_outcome(state)

        assert record.outcome == Outcome.EXECUTION_FAILED
        assert record.executed_action is None
        assert "occupied" in record.outcome_summary

    def test_a_completed_recovery_outranks_the_tool_result(self, sim, incident) -> None:
        state = a_state(
            sim,
            incident,
            safety_result=SafetyResult(verdict=SafetyVerdict.APPROVED, reason="ok"),
            tool_result=ToolResult(tool_name="resume_mission", status="SUCCEEDED", result={}),
            recovery_result=RecoveryResult(
                mission_id="M001",
                status=RecoveryStatus.COMPLETED,
                outcome="HANDOVER",
                failed_drone="D1",
                replacement_drone="D2",
                resume_point="M001-P40",
                reason="M001 moved from D1 to D2 and resumed at 40%.",
            ),
        )

        record = summarise_outcome(state)

        assert record.outcome == Outcome.RECOVERED
        assert record.replacement_drone == "D2"
        assert record.resume_point == "M001-P40"
        assert record.recovery_status == RecoveryStatus.COMPLETED.value

    def test_a_failed_recovery_is_stored_as_failed(self, sim, incident) -> None:
        state = a_state(
            sim,
            incident,
            recovery_result=RecoveryResult(
                mission_id="M001",
                status=RecoveryStatus.FAILED,
                outcome="RECOVERY_FAILED",
                failed_drone="D1",
                reason="No viable replacement for M001.",
            ),
        )

        record = summarise_outcome(state)

        assert record.outcome == Outcome.RECOVERY_FAILED
        assert "No viable replacement" in record.outcome_summary

    def test_a_run_still_waiting_on_a_human_is_not_concluded(self, sim, incident) -> None:
        """A question is not an answer, and must not be stored as one."""
        state = a_state(
            sim,
            incident,
            safety_result=SafetyResult(verdict=SafetyVerdict.HUMAN_REQUIRED, reason="low"),
        )

        record = summarise_outcome(state)

        assert record.outcome == Outcome.PENDING
        assert record.is_conclusive is False

    def test_an_escalation_is_recorded_as_one(self, sim, incident) -> None:
        state = a_state(sim, incident, decision=a_decision(ActionType.ESCALATE_TO_HUMAN))

        assert summarise_outcome(state).outcome == Outcome.ESCALATED

    def test_no_decision_means_nothing_to_remember(self, sim, incident) -> None:
        state = initial_state(incident)

        assert summarise_outcome(state) is None

    def test_the_record_holds_no_prompt_or_transcript(self, sim, incident) -> None:
        """Section 15: structured facts, and nothing else."""
        state = a_state(
            sim,
            incident,
            tool_result=ToolResult(tool_name="x", status="SUCCEEDED", result={}),
        )

        fields = set(MemoryRecord.model_fields)

        assert not {f for f in fields if "prompt" in f or "transcript" in f or "key" in f}
        assert summarise_outcome(state).decision_reason == a_decision().reasoning


# ---------------------------------------------------------------------------
# B. Persistence  (section 17)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestMemoryPersistence:
    @pytest.fixture
    def world(self, persisted_sim):
        """A saved fleet with an incident on record, so the foreign keys hold."""
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        return sim, persister

    def test_a_memory_is_created_and_read_back(self, world, db_factory) -> None:
        sim, _ = world
        incident = communication_lost(sim, "D1")

        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(**a_memory(incident_id=incident.id))

        with UnitOfWork(db_factory) as uow:
            stored = uow.memory.get(incident.id)

        assert stored is not None
        assert stored.drone_id == "D1"
        assert stored.incident_type is IncidentType.COMMUNICATION_LOST
        assert stored.proposed_action == "RETURN_TO_SAFE_LOCATION"
        assert stored.outcome == Outcome.EXECUTED

    def test_writing_the_same_incident_twice_updates_one_row(self, world, db_factory) -> None:
        """Section 4: idempotent. One incident, one memory."""
        sim, _ = world
        incident = communication_lost(sim, "D1")

        with UnitOfWork(db_factory) as uow:
            first = uow.memory.remember(**a_memory(incident_id=incident.id))
            first_id, created = first.id, first.created_at

        with UnitOfWork(db_factory) as uow:
            second = uow.memory.remember(
                **a_memory(incident_id=incident.id, outcome=Outcome.RECOVERED)
            )

        with UnitOfWork(db_factory) as uow:
            assert uow.memory.count() == 1
            stored = uow.memory.get(incident.id)

        assert second.id == first_id
        assert stored.outcome == Outcome.RECOVERED
        assert stored.created_at == created  # concluded again, not happened again

    def test_retrieval_by_incident_type(self, world, db_factory) -> None:
        sim, _ = world
        comms = communication_lost(sim, "D1")
        gps = gps_degraded(sim, "D2")

        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(**a_memory(incident_id=comms.id))
            uow.memory.remember(
                **a_memory(
                    incident_id=gps.id,
                    incident_type=IncidentType.GPS_DEGRADED,
                    drone_id="D2",
                    mission_id=None,
                )
            )

        with UnitOfWork(db_factory) as uow:
            found = uow.memory.recent(incident_type=IncidentType.COMMUNICATION_LOST)

        assert [r.incident_id for r in found] == [comms.id]

    def test_retrieval_by_drone(self, world, db_factory) -> None:
        sim, _ = world
        first = communication_lost(sim, "D1")
        second = communication_lost(sim, "D2")

        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(**a_memory(incident_id=first.id, drone_id="D1"))
            uow.memory.remember(
                **a_memory(incident_id=second.id, drone_id="D2", mission_id=None)
            )

        with UnitOfWork(db_factory) as uow:
            found = uow.memory.recent(drone_id="D2")

        assert [r.incident_id for r in found] == [second.id]

    def test_retrieval_by_mission(self, world, db_factory) -> None:
        sim, _ = world
        incident = communication_lost(sim, "D1")

        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(**a_memory(incident_id=incident.id, mission_id="M001"))

        with UnitOfWork(db_factory) as uow:
            assert len(uow.memory.recent(mission_id="M001")) == 1
            assert uow.memory.recent(mission_id="M002") == []

    def test_the_limit_is_respected_and_ordered_by_recency(self, world, db_factory) -> None:
        sim, _ = world
        ids = []
        for _ in range(5):
            sim.advance_clock(30)
            ids.append(communication_lost(sim, "D1").id)

        with UnitOfWork(db_factory) as uow:
            for index, incident_id in enumerate(ids):
                uow.memory.remember(
                    **a_memory(incident_id=incident_id, created_at=sim.now + timedelta(minutes=index))
                )

        with UnitOfWork(db_factory) as uow:
            found = uow.memory.recent(limit=2)

        assert len(found) == 2
        assert [r.incident_id for r in found] == list(reversed(ids))[:2]

    def test_an_empty_store_returns_nothing(self, world, db_factory) -> None:
        with UnitOfWork(db_factory) as uow:
            assert uow.memory.recent() == []
            assert uow.memory.get("INC-9999") is None
            assert uow.memory.count() == 0

    def test_an_incident_is_never_its_own_precedent(self, world, db_factory) -> None:
        sim, _ = world
        incident = communication_lost(sim, "D1")

        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(**a_memory(incident_id=incident.id))

        with UnitOfWork(db_factory) as uow:
            assert uow.memory.recent(exclude_incident=incident.id) == []

    def test_recurrence_is_counted_per_drone_and_type(self, world, db_factory) -> None:
        """Section 14: make the pattern retrievable. Nothing more."""
        sim, _ = world
        for _ in range(3):
            sim.advance_clock(60)
            incident = communication_lost(sim, "D1")
            with UnitOfWork(db_factory) as uow:
                uow.memory.remember(**a_memory(incident_id=incident.id))

        other = gps_degraded(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(
                **a_memory(
                    incident_id=other.id,
                    incident_type=IncidentType.GPS_DEGRADED,
                    mission_id=None,
                )
            )

        with UnitOfWork(db_factory) as uow:
            comms = uow.memory.count_occurrences("D1", IncidentType.COMMUNICATION_LOST)
            gps = uow.memory.count_occurrences("D1", IncidentType.GPS_DEGRADED)
            d2 = uow.memory.count_occurrences("D2", IncidentType.COMMUNICATION_LOST)

        assert (comms, gps, d2) == (3, 1, 0)

    def test_a_memory_holds_no_live_telemetry(self, world, db_factory) -> None:
        """Section: current battery, position and availability are never stored."""
        from app.memory.orm import IncidentMemoryRow

        columns = set(IncidentMemoryRow.__table__.columns.keys())

        assert not columns & {
            "battery",
            "coordinates",
            "latitude",
            "longitude",
            "drone_status",
            "mission_progress",
            "available",
        }


@pytest.mark.db
class TestRecoveryMemories:
    """Sections 9-11 of the test list, written through the real graph."""

    @pytest.fixture
    def stranded(self, persisted_sim):
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        return sim, persister

    def test_a_successful_run_is_remembered(self, stranded, db_factory, settings) -> None:
        sim, persister = stranded
        incident = scan_for_incidents(sim)[0]
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        ctx, graph = build_workflow(
            sim, persister=persister, llm=analyses_provider(), memory=recall
        )

        final = run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            stored = uow.memory.get(incident.id)

        assert final["tool_result"].status == "SUCCEEDED"
        assert stored is not None
        assert stored.outcome == Outcome.EXECUTED
        assert stored.executed_action == final["decision"].action.value
        assert stored.safety_verdict == "APPROVED"

    def test_a_rejected_run_is_remembered_as_rejected(
        self, stranded, db_factory, settings
    ) -> None:
        from tests.test_agents import SCRIPT, decision_verdict

        sim, persister = stranded
        incident = scan_for_incidents(sim)[0]
        provider = ScriptedProvider(
            {
                **SCRIPT,
                "DecisionVerdict": decision_verdict(
                    action=ActionType.RETURN_TO_MAIN_DOCK,
                    drone_id="D1",
                    location_id=None,
                    proposed_replacement=None,
                ),
            }
        )
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        ctx, graph = build_workflow(sim, persister=persister, llm=provider, memory=recall)

        final = run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            stored = uow.memory.get(incident.id)

        assert final["safety_result"].verdict is SafetyVerdict.REJECTED
        assert stored.outcome == Outcome.REJECTED
        assert stored.executed_action is None
        assert stored.proposed_action == ActionType.RETURN_TO_MAIN_DOCK.value

    def test_a_human_approved_run_records_the_approval(
        self, stranded, db_factory, settings
    ) -> None:
        from app.graph import awaiting_human, resume_with_human
        from tests.test_agents import SCRIPT, decision_verdict

        sim, persister = stranded
        incident = scan_for_incidents(sim)[0]
        provider = ScriptedProvider(
            {**SCRIPT, "DecisionVerdict": decision_verdict(requires_human=True)}
        )
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        ctx, graph = build_workflow(sim, persister=persister, llm=provider, memory=recall)

        run_incident(ctx, incident, graph=graph, thread_id="p9")
        assert awaiting_human(graph, "p9")

        with UnitOfWork(db_factory) as uow:
            # Nothing concluded, so nothing is on record yet.
            assert uow.memory.get(incident.id) is None

        resume_with_human(graph, "p9", approved=True, responder="sam", ctx=ctx)

        with UnitOfWork(db_factory) as uow:
            stored = uow.memory.get(incident.id)

        assert stored is not None
        assert stored.human_approved is True
        assert stored.human_responder == "sam"
        assert stored.outcome == Outcome.EXECUTED

    def test_a_declined_escalation_is_remembered_as_declined(
        self, stranded, db_factory, settings
    ) -> None:
        from app.graph import resume_with_human
        from tests.test_agents import SCRIPT, decision_verdict

        sim, persister = stranded
        incident = scan_for_incidents(sim)[0]
        provider = ScriptedProvider(
            {**SCRIPT, "DecisionVerdict": decision_verdict(requires_human=True)}
        )
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        ctx, graph = build_workflow(sim, persister=persister, llm=provider, memory=recall)

        run_incident(ctx, incident, graph=graph, thread_id="p9-no")
        resume_with_human(graph, "p9-no", approved=False, responder="sam", ctx=ctx)

        with UnitOfWork(db_factory) as uow:
            stored = uow.memory.get(incident.id)

        assert stored.outcome == Outcome.DECLINED
        assert stored.human_approved is False
        assert stored.executed_action is None

    def test_a_completed_recovery_is_remembered_with_its_replacement(
        self, persisted_sim, db_factory, settings
    ) -> None:
        from tests.test_agents import SCRIPT, decision_verdict, resource_verdict

        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 70.0)
        sim.get_drone("D1").battery = 28.0
        incident = scan_for_incidents(sim)[0]

        provider = ScriptedProvider(
            {
                **SCRIPT,
                "ResourceVerdict": resource_verdict(recommended_drone="D2", ranking=["D2"]),
                "DecisionVerdict": decision_verdict(
                    action=ActionType.REASSIGN_MISSION,
                    drone_id="D2",
                    location_id=None,
                    proposed_replacement=None,
                ),
            }
        )
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        ctx, graph = build_workflow(sim, persister=persister, llm=provider, memory=recall)

        final = run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            stored = uow.memory.get(incident.id)

        assert final["recovery_result"].status is RecoveryStatus.COMPLETED
        assert stored.outcome == Outcome.RECOVERED
        assert stored.replacement_drone == "D2"
        assert stored.resume_point == final["recovery_result"].resume_point
        assert stored.recovery_status == RecoveryStatus.COMPLETED.value


# ---------------------------------------------------------------------------
# C. Retrieval and relevance  (sections 5, 6, 18)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestRecall:
    @pytest.fixture
    def history(self, persisted_sim, db_factory):
        """Three past incidents on three drones, and a current D1 link loss.

        The shape section 18 asks for: D1 communication failure, D2 battery,
        D3 GPS. The D1 record is the one that should be prioritised.
        """
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")

        past = {}
        for drone_id, kind, raiser in (
            ("D1", IncidentType.COMMUNICATION_LOST, communication_lost),
            ("D2", IncidentType.LOW_BATTERY, None),
            ("D3", IncidentType.GPS_DEGRADED, gps_degraded),
        ):
            sim.advance_clock(30)
            if raiser is not None:
                incident = raiser(sim, drone_id)
            else:
                sim.get_drone("D2").battery = 15.0
                incident = scan_for_incidents(sim)[0]
            past[drone_id] = incident
            with UnitOfWork(db_factory) as uow:
                uow.memory.remember(
                    **a_memory(
                        incident_id=incident.id,
                        incident_type=kind,
                        severity=incident.severity,
                        drone_id=drone_id,
                        mission_id=None,
                        created_at=sim.now,
                    )
                )

        sim.advance_clock(60)
        sim.get_drone("D2").battery = 90.0
        current = communication_lost(sim, "D1")
        return sim, past, current

    def test_the_same_drone_and_type_is_prioritised(self, history, db_factory, settings) -> None:
        """Section 18: not an arbitrary slice of history."""
        sim, past, current = history
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        context = recall.for_incident(current)

        assert context.found
        assert context.results[0].incident_id == past["D1"].id
        assert context.results[0].match == SAME_DRONE

    def test_unrelated_incident_types_are_not_returned(
        self, history, db_factory, settings
    ) -> None:
        sim, past, current = history
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        context = recall.for_incident(current)

        returned = {r.incident_id for r in context.results}
        assert past["D2"].id not in returned
        assert past["D3"].id not in returned

    def test_another_drones_history_fills_the_remaining_budget(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """Section 5: if no D1 history exists, broader type history may be used."""
        sim, _ = persisted_sim
        sim.advance_clock(30)
        other = communication_lost(sim, "D2")
        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(
                **a_memory(incident_id=other.id, drone_id="D2", mission_id=None, created_at=sim.now)
            )

        sim.advance_clock(30)
        current = communication_lost(sim, "D1")
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        context = recall.for_incident(current)

        assert [r.incident_id for r in context.results] == [other.id]
        assert context.results[0].match == SAME_TYPE

    def test_the_result_count_is_bounded(self, persisted_sim, db_factory, settings) -> None:
        """Section 6: a small number of precedents, not the whole history."""
        sim, _ = persisted_sim
        for _ in range(8):
            sim.advance_clock(30)
            incident = communication_lost(sim, "D1")
            with UnitOfWork(db_factory) as uow:
                uow.memory.remember(
                    **a_memory(incident_id=incident.id, mission_id=None, created_at=sim.now)
                )

        sim.advance_clock(30)
        current = communication_lost(sim, "D1")
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        context = recall.for_incident(current)

        assert len(context.results) == settings.memory_top_k
        assert settings.memory_top_k <= 5

    def test_nothing_on_record_returns_an_empty_context_with_a_reason(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        current = communication_lost(sim, "D1")
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        context = recall.for_incident(current)

        assert context.found is False
        assert context.results == []
        assert "No comparable incident" in context.note
        assert context.available is True

    def test_records_older_than_the_lookback_are_not_returned(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        ancient = communication_lost(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(
                **a_memory(
                    incident_id=ancient.id,
                    mission_id=None,
                    created_at=sim.now - timedelta(days=400),
                )
            )

        sim.advance_clock(30)
        current = communication_lost(sim, "D1")
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        assert recall.for_incident(current).results == []

    def test_the_recurrence_pattern_is_reported(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        for _ in range(3):
            sim.advance_clock(30)
            incident = communication_lost(sim, "D1")
            with UnitOfWork(db_factory) as uow:
                uow.memory.remember(
                    **a_memory(incident_id=incident.id, mission_id=None, created_at=sim.now)
                )

        current = communication_lost(sim, "D1")
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        pattern = recall.for_incident(current).recurrence

        assert pattern.drone_id == "D1"
        assert pattern.occurrences == 3
        assert pattern.is_recurring is True

    def test_results_are_the_projects_own_model_not_orm_rows(
        self, history, db_factory, settings
    ) -> None:
        """Section 7: no ORM object is ever handed to the LLM."""
        sim, past, current = history
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        context = recall.for_incident(current)

        assert all(isinstance(r, PastIncident) for r in context.results)
        assert all(not hasattr(r, "_sa_instance_state") for r in context.results)

    def test_retrieval_is_deterministic(self, history, db_factory, settings) -> None:
        sim, past, current = history
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        first = recall.for_incident(current)
        second = recall.for_incident(current)

        assert first.incident_ids == second.incident_ids


class TestRecallFailure:
    """A database that is down must not stop an aircraft being recovered."""

    def test_an_unreachable_database_returns_an_empty_context(self, sim, settings) -> None:
        from sqlalchemy.orm import sessionmaker

        from app.memory.session import build_engine

        broken = sessionmaker(
            bind=build_engine(url="postgresql+psycopg://nobody@127.0.0.1:1/absent"),
            expire_on_commit=False,
            future=True,
        )
        recall = IncidentMemoryRecall(factory=broken, settings=settings)

        context = recall.for_incident(communication_lost(sim, "D1"))

        assert context.results == []
        assert context.available is False
        assert "unavailable" in context.note


# ---------------------------------------------------------------------------
# D. The graph, and what the decision agent receives  (sections 8, 9, 21)
# ---------------------------------------------------------------------------


class TestGraphIntegration:
    @pytest.fixture
    def stranded(self, sim: DroneSimulator) -> DroneSimulator:
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        return sim

    def test_no_recall_means_no_memory_node(self, stranded) -> None:
        """Phase 8's graph exactly, node for node."""
        _, graph = build_workflow(stranded)

        assert "memory_recall" not in set(graph.get_graph().nodes)

    def test_recall_adds_it_to_the_parallel_branch(self, stranded, settings) -> None:
        recall = IncidentMemoryRecall(settings=settings)
        _, graph = build_workflow(stranded, memory=recall)
        edges = {(e.source, e.target) for e in graph.get_graph().edges}

        assert "memory_recall" in set(graph.get_graph().nodes)
        assert ("__start__", "memory_recall") in edges
        assert ("memory_recall", "decision_agent") in edges

    def test_memory_does_not_reach_a_tool(self, stranded, settings) -> None:
        """Section 20: retrieval has no path to execution."""
        recall = IncidentMemoryRecall(settings=settings)
        _, graph = build_workflow(stranded, memory=recall)
        edges = {(e.source, e.target) for e in graph.get_graph().edges}

        assert ("memory_recall", "tool_executor") not in edges
        assert ("memory_recall", "safety_engine") not in edges
        assert ("memory_recall", "recovery") not in edges

    def test_memory_and_knowledge_are_separate_nodes(self, stranded, settings) -> None:
        """Section 12: two kinds of context, kept apart."""
        from app.rag.retriever import offline_retriever

        recall = IncidentMemoryRecall(settings=settings)
        _, graph = build_workflow(
            stranded, memory=recall, knowledge=offline_retriever(settings)
        )
        nodes = set(graph.get_graph().nodes)

        assert {"memory_recall", "knowledge_base"} <= nodes


@pytest.mark.db
class TestDecisionAgentReceivesMemory:
    @pytest.fixture
    def with_history(self, persisted_sim, db_factory, settings):
        """One past D1 link loss on record, and a fresh one to reason about."""
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0

        past = communication_lost(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(**a_memory(incident_id=past.id, created_at=sim.now))

        sim.advance_clock(120)
        current = communication_lost(sim, "D1")
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        return sim, persister, recall, past, current

    def test_the_precedent_reaches_the_prompt(self, with_history) -> None:
        """Section 21: memory retrieved, supplied, and the decision still valid."""
        sim, persister, recall, past, current = with_history
        provider = analyses_provider()
        ctx, graph = build_workflow(
            sim, persister=persister, llm=provider, memory=recall, execute_actions=False
        )

        final = run_incident(ctx, current, graph=graph)

        prompt = provider.calls[-1]["user"]
        assert "previous_incidents" in prompt
        assert past.id in prompt
        assert final["decision"] is not None
        assert final["errors"] == []

    def test_the_live_figures_are_still_authoritative_in_the_prompt(
        self, with_history
    ) -> None:
        sim, persister, recall, past, current = with_history
        provider = analyses_provider()
        ctx, graph = build_workflow(
            sim, persister=persister, llm=provider, memory=recall, execute_actions=False
        )

        run_incident(ctx, current, graph=graph)

        prompt = provider.calls[-1]["user"]
        assert "28.0" in prompt            # the real battery
        assert "main_dock_reachable" in prompt

    def test_no_history_still_produces_a_decision(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """Section 21: the agent functions normally with nothing on record."""
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        incident = scan_for_incidents(sim)[0]

        provider = analyses_provider()
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        ctx, graph = build_workflow(
            sim, persister=persister, llm=provider, memory=recall, execute_actions=False
        )

        final = run_incident(ctx, incident, graph=graph)

        assert final["memory_context"] == []
        assert "previous_incidents" not in provider.calls[-1]["user"]
        assert final["decision"] is not None
        assert final["decision"].action is not ActionType.ESCALATE_TO_HUMAN

    def test_the_system_prompt_forbids_repeating_the_past_blindly(
        self, with_history
    ) -> None:
        sim, persister, recall, past, current = with_history
        provider = analyses_provider()
        ctx, graph = build_workflow(
            sim, persister=persister, llm=provider, memory=recall, execute_actions=False
        )

        run_incident(ctx, current, graph=graph)

        system = provider.calls[-1]["system"]
        assert "Current state wins, always" in system
        assert "never a reason to repeat it" in system


class TestFactsSeparation:
    """Section 12: three kinds of information, three keys."""

    @pytest.fixture
    def parts(self, sim: DroneSimulator):
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        return sim, scan_for_incidents(sim)[0]

    def _payload(self, sim, incident, **kwargs):
        from tests.test_rag import _mission_analysis, _perception, _resource_analysis

        return decision_facts(
            sim,
            sim.settings,
            incident,
            _perception(),
            _mission_analysis(),
            _resource_analysis(),
            **kwargs,
        )

    def test_history_lands_under_its_own_key(self, parts) -> None:
        sim, incident = parts
        memory = MemoryContext(
            results=[
                PastIncident(
                    incident_id="INC-0001",
                    incident_type=IncidentType.COMMUNICATION_LOST,
                    severity=IncidentSeverity.CRITICAL,
                    drone_id="D1",
                    proposed_action="RETURN_TO_SAFE_LOCATION",
                    outcome="EXECUTED",
                    match=SAME_DRONE,
                )
            ]
        )

        payload = self._payload(sim, incident, memory=memory)

        assert "previous_incidents" in payload
        assert payload["previous_incidents"]["precedents"][0]["incident_id"] == "INC-0001"
        assert "affected_drone_state" in payload         # live state, still there
        assert "operational_knowledge" not in payload    # a different phase's key

    def test_the_block_is_absent_when_nothing_is_known(self, parts) -> None:
        sim, incident = parts

        payload = self._payload(sim, incident, memory=MemoryContext())

        assert "previous_incidents" not in payload

    def test_the_block_is_labelled_as_context_not_state(self, parts) -> None:
        sim, incident = parts
        memory = MemoryContext(
            recurrence=RecurrencePattern(
                drone_id="D1",
                incident_type=IncidentType.COMMUNICATION_LOST,
                occurrences=3,
                window_days=14,
                is_recurring=True,
            )
        )

        payload = self._payload(sim, incident, memory=memory)

        note = payload["previous_incidents"]["note"]
        assert "not current state" in note
        assert payload["previous_incidents"]["recurrence"]["occurrences"] == 3

    def test_the_three_action_fields_stay_apart(self, parts) -> None:
        sim, incident = parts
        memory = MemoryContext(
            results=[
                PastIncident(
                    incident_id="INC-0002",
                    incident_type=IncidentType.COMMUNICATION_LOST,
                    severity=IncidentSeverity.CRITICAL,
                    proposed_action="RETURN_TO_MAIN_DOCK",
                    executed_action=None,
                    outcome="REJECTED",
                )
            ]
        )

        entry = self._payload(sim, incident, memory=memory)["previous_incidents"]["precedents"][0]

        assert entry["proposed_action"] == "RETURN_TO_MAIN_DOCK"
        assert entry["executed_action"] is None
        assert entry["outcome"] == "REJECTED"


# ---------------------------------------------------------------------------
# E. The two guarantees  (sections 10, 11, 19, 20)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestCurrentStateWins:
    """Section 19, mandatory. Memory is context; the fleet is the truth."""

    def test_an_unavailable_drone_stays_unavailable(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0

        # History: D3 was the replacement last time, and it worked.
        past = communication_lost(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(
                **a_memory(
                    incident_id=past.id,
                    proposed_action="REASSIGN_MISSION",
                    executed_action="REASSIGN_MISSION",
                    replacement_drone="D3",
                    outcome=Outcome.RECOVERED,
                    outcome_summary="M001 handed to D3, which finished it.",
                    created_at=sim.now,
                )
            )

        # Now: D3 is grounded.
        sim.set_drone_status("D3", DroneStatus.MAINTENANCE_REQUIRED)
        sim.advance_clock(60)
        current = communication_lost(sim, "D1")

        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        provider = analyses_provider()
        ctx, graph = build_workflow(
            sim, persister=persister, llm=provider, memory=recall, execute_actions=False
        )
        final = run_incident(ctx, current, graph=graph)

        # The precedent is there, and it names D3.
        assert any(r.replacement_drone == "D3" for r in final["memory_context"])

        # And the live analysis says D3 is not available.
        d3 = next(c for c in final["resource_analysis"].candidates if c.drone_id == "D3")
        assert d3.is_available is False
        assert d3.is_viable is False
        assert "D3" not in {
            c.drone_id for c in final["resource_analysis"].candidates if c.is_viable
        }

    def test_the_prompt_carries_both_the_precedent_and_the_contradiction(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """The model is shown history and current state, and can tell them apart."""
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0

        past = communication_lost(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(
                **a_memory(incident_id=past.id, replacement_drone="D3", created_at=sim.now)
            )

        sim.set_drone_status("D3", DroneStatus.MAINTENANCE_REQUIRED)
        sim.advance_clock(60)
        current = communication_lost(sim, "D1")

        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        provider = analyses_provider()
        ctx, graph = build_workflow(
            sim, persister=persister, llm=provider, memory=recall, execute_actions=False
        )
        run_incident(ctx, current, graph=graph)

        prompt = provider.calls[-1]["user"]
        assert "previous_incidents" in prompt
        assert "MAINTENANCE_REQUIRED" in prompt or "disqualified_because" in prompt

    def test_memory_does_not_change_the_candidate_ranking(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """The scoring is deterministic and never reads history."""
        from app.graph.nodes import WorkflowContext, scored_candidates

        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        incident = communication_lost(sim, "D1")

        before = [(c.drone_id, c.suitability) for c in scored_candidates(WorkflowContext(sim=sim), incident)]

        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(
                **a_memory(incident_id=incident.id, replacement_drone="D4", created_at=sim.now)
            )

        after = [(c.drone_id, c.suitability) for c in scored_candidates(WorkflowContext(sim=sim), incident)]

        assert before == after


@pytest.mark.db
class TestMemoryChangesNothing:
    """Section 20: retrieval is read-only, structurally."""

    def test_retrieving_does_not_touch_the_world(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        past = communication_lost(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(**a_memory(incident_id=past.id, created_at=sim.now))

        sim.advance_clock(60)
        current = communication_lost(sim, "D1")
        before = sim.snapshot()

        context = IncidentMemoryRecall(factory=db_factory, settings=settings).for_incident(current)

        assert context.found
        assert sim.snapshot() == before

    def test_the_recall_component_holds_no_simulator(self, settings) -> None:
        recall = IncidentMemoryRecall(settings=settings)

        assert set(vars(recall)) == {"factory", "settings"}

    def test_the_recall_module_names_no_mutator(self) -> None:
        """It cannot move a drone, because it never mentions one."""
        mutators = (
            "assign_mission",
            "start_mission",
            "advance_mission",
            "interrupt_mission",
            "handover_mission",
            "resume_mission",
            "drain_battery",
            "move_drone",
            "set_drone_status",
            "execute_action",
        )
        source = (Path(__file__).resolve().parents[1] / "app/memory/recall.py").read_text()

        for name in mutators:
            assert name not in source, f"recall.py references {name}"

    def test_the_memory_write_happens_after_the_safety_engine_ruled(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """Memory records what the safety engine allowed; it never precedes it."""
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        incident = scan_for_incidents(sim)[0]

        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)
        ctx, graph = build_workflow(
            sim, persister=persister, llm=analyses_provider(), memory=recall
        )
        final = run_incident(ctx, incident, graph=graph)

        with UnitOfWork(db_factory) as uow:
            stored = uow.memory.get(incident.id)

        assert stored.safety_verdict == final["safety_result"].verdict.value


# ---------------------------------------------------------------------------
# F. The complete scenario from section 22
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestEndToEnd:
    def test_the_section_22_scenario(self, persisted_sim, db_factory, settings) -> None:
        """D1 loses its link, recovers, and the next time it happens that is known.

            first incident  -> decision -> execution -> memory stored
            second incident -> memory retrieved -> supplied to the agent

        Deliberately does *not* assert the two decisions match. The point is
        that the history was retrieved and supplied correctly, not that the
        system repeats itself — repeating the past regardless of current state
        is the failure mode, not the goal.
        """
        sim, persister = persisted_sim
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        sim.get_drone("D1").battery = 28.0
        recall = IncidentMemoryRecall(factory=db_factory, settings=settings)

        # --- first incident
        first = communication_lost(sim, "D1")
        ctx, graph = build_workflow(
            sim, persister=persister, llm=analyses_provider(), memory=recall
        )
        run_one = run_incident(ctx, first, graph=graph)

        assert run_one["memory_context"] == []          # nothing to learn from yet
        assert run_one["tool_result"].status == "SUCCEEDED"

        with UnitOfWork(db_factory) as uow:
            stored = uow.memory.get(first.id)
        assert stored is not None
        assert stored.outcome == Outcome.EXECUTED

        # --- the same thing happens again
        sim.advance_clock(180)
        sim.charge_battery("D1", 60, site_id="SL-01")
        second = communication_lost(sim, "D1")

        provider = analyses_provider()
        ctx2, graph2 = build_workflow(
            sim, persister=persister, llm=provider, memory=recall, execute_actions=False
        )
        run_two = run_incident(ctx2, second, graph=graph2)

        # The precedent was found, and it is the right one.
        assert [r.incident_id for r in run_two["memory_context"]] == [first.id]
        assert run_two["memory_context"][0].match == SAME_DRONE
        assert run_two["memory_context"][0].proposed_action == run_one["decision"].action.value

        # It was supplied to the agent, alongside current state.
        prompt = provider.calls[-1]["user"]
        assert "previous_incidents" in prompt
        assert first.id in prompt

        # And the recurrence is visible.
        assert run_two["memory_recurrence"].occurrences == 1

        # A decision was still reached on its own terms.
        assert run_two["decision"] is not None
        assert run_two["errors"] == []
