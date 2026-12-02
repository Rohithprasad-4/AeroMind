"""Phase 6: the deterministic safety engine.

No model, no database, no network. The engine reads simulator state and rules
on a proposal, and these tests check the ruling and the reasoning behind it —
a rejection with the wrong reason is barely better than no rejection.

The case worth reading first is
``TestBatteryFeasibility::test_the_engine_computes_rather_than_trusting``: the
decision claims a trip is fine, the engine looks the drone up, and the claim
loses.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.graph.state import ActionType, DecisionOutput, HumanResponse, SafetyVerdict
from app.safety import APPROVALS, SafetyEngine
from app.safety.actions import tool_arguments
from app.simulator.events import scan_for_incidents
from app.simulator.models import (
    DroneStatus,
    IncidentSeverity,
    MissionStatus,
    SiteOperationalStatus,
    SiteSafetyStatus,
)
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase6


@pytest.fixture(autouse=True)
def clean_approvals():
    """Approvals are process-wide and single-use; do not leak between tests."""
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
def interrupted(stranded: DroneSimulator) -> DroneSimulator:
    """The same world, with M001 checkpointed and stopped — ready to hand over."""
    stranded.save_checkpoint("M001", "ZONE_B_GRID_14")
    stranded.interrupt_mission("M001")
    return stranded


@pytest.fixture
def incident(stranded: DroneSimulator):
    raised = scan_for_incidents(stranded)
    assert raised
    return raised[0]


@pytest.fixture
def engine(stranded: DroneSimulator) -> SafetyEngine:
    return SafetyEngine(stranded)


def decide(action: ActionType, **fields) -> DecisionOutput:
    fields.setdefault("confidence", 0.9)
    fields.setdefault("reasoning", "test")
    return DecisionOutput(action=action, **fields)


def check(result, name):
    return next(c for c in result.checks if c.name == name)


# ---------------------------------------------------------------------------
# A. Battery feasibility — the heart of it
# ---------------------------------------------------------------------------


class TestBatteryFeasibility:
    def test_the_engine_computes_rather_than_trusting(self, engine, incident) -> None:
        """The decision asserts the dock is fine. The engine disagrees, with numbers.

        Nothing the decision says about battery reaches the verdict: the engine
        looks D1 up, costs the trip, and applies the reserve.
        """
        proposal = decide(
            ActionType.RETURN_TO_MAIN_DOCK,
            drone_id="D1",
            reasoning="D1 has plenty of charge to reach the dock.",
            confidence=0.99,
        )

        result = engine.evaluate(proposal, incident=incident)

        assert result.verdict is SafetyVerdict.REJECTED
        assert "site_is_reachable" in result.failed_checks
        estimate = check(result, "site_is_reachable").estimate
        assert estimate is not None
        assert estimate.battery_available == pytest.approx(28.0)
        assert not estimate.feasible

    def test_a_reachable_site_is_approved_with_its_arithmetic(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"),
            incident=incident,
        )

        assert result.verdict is SafetyVerdict.APPROVED
        estimate = check(result, "site_is_reachable").estimate
        assert estimate.feasible
        assert estimate.battery_on_arrival >= estimate.reserve_required

    def test_the_reserve_is_what_decides_a_marginal_trip(self, stranded, incident) -> None:
        """Same world, same trip; only the configured reserve changes."""
        proposal = decide(ActionType.RETURN_TO_MAIN_DOCK, drone_id="D1")

        strict = SafetyEngine(stranded, Settings(**{**stranded.settings.model_dump(),
                                                    "battery_safety_reserve": 15.0}))
        lax = SafetyEngine(stranded, Settings(**{**stranded.settings.model_dump(),
                                                 "battery_safety_reserve": 2.0}))

        assert strict.evaluate(proposal, incident=incident).verdict is SafetyVerdict.REJECTED
        assert lax.evaluate(proposal, incident=incident).verdict is SafetyVerdict.APPROVED

    def test_a_thin_margin_warns_without_blocking(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"),
            incident=incident,
        )

        assert result.approved
        assert any("above the" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# A. Valid actions, invalid references
# ---------------------------------------------------------------------------


class TestReferenceValidation:
    def test_an_unknown_drone_is_rejected(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_MAIN_DOCK, drone_id="D99"), incident=incident
        )
        assert result.verdict is SafetyVerdict.REJECTED
        assert "drone_exists" in result.failed_checks

    def test_an_unknown_site_is_rejected(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-99"),
            incident=incident,
        )
        assert "site_exists" in result.failed_checks

    def test_a_safe_landing_with_no_site_named_is_rejected(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1"), incident=incident
        )
        assert "location_id_present" in result.failed_checks

    def test_an_unknown_mission_is_rejected(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.PAUSE_MISSION, mission_id="M999"), incident=incident
        )
        assert "mission_exists" in result.failed_checks


class TestSiteAvailability:
    def test_an_offline_site_is_rejected(self, engine, incident) -> None:
        """SL-03 is OFFLINE in the seed world."""
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-03"),
            incident=incident,
        )
        assert "site_is_usable" in result.failed_checks

    def test_a_restricted_site_is_rejected(self, engine, incident) -> None:
        """SL-04 is safety RESTRICTED."""
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-04"),
            incident=incident,
        )
        assert "site_is_usable" in result.failed_checks

    def test_a_site_that_goes_offline_stops_being_approved(self, engine, stranded, incident) -> None:
        """State, not the proposal, decides — and state can change."""
        proposal = decide(
            ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"
        )
        assert engine.evaluate(proposal, incident=incident).approved

        stranded.get_site("SL-01").operational_status = SiteOperationalStatus.OFFLINE

        assert engine.evaluate(proposal, incident=incident).verdict is SafetyVerdict.REJECTED


class TestDroneAvailability:
    def test_a_maintenance_flagged_drone_cannot_be_used(self, engine, stranded, interrupted) -> None:
        stranded.flag_maintenance("D2", reason="test")

        result = engine.evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D2")
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "drone_is_assignable" in result.failed_checks

    def test_a_drone_already_committed_is_a_resource_conflict(
        self, stranded, interrupted
    ) -> None:
        stranded.assign_mission("M002", "D5")

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D5")
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "no_resource_conflict" in result.failed_checks or (
            "drone_is_assignable" in result.failed_checks
        )

    def test_a_flat_drone_is_not_operational(self, engine, stranded, incident) -> None:
        stranded.get_drone("D1").battery = 0.0

        result = engine.evaluate(
            decide(ActionType.RETURN_TO_MAIN_DOCK, drone_id="D1"), incident=incident
        )

        assert "drone_is_operational" in result.failed_checks


class TestCapability:
    def test_a_replacement_without_the_payload_is_rejected(self, stranded, interrupted) -> None:
        """D3 has lidar and a spotlight but no thermal camera."""
        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D3")
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "drone_has_capabilities" in result.failed_checks
        assert "THERMAL_CAMERA" in check(result, "drone_has_capabilities").detail

    def test_a_replacement_below_the_battery_floor_is_rejected(
        self, stranded, interrupted
    ) -> None:
        """D4 is at 38%, under the configured 40% floor for new work."""
        stranded.get_drone("D4").capabilities = list(
            stranded.get_mission("M001").required_capabilities
        )

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D4")
        )

        assert "replacement_battery_floor" in result.failed_checks

    def test_a_replacement_that_cannot_finish_and_recover_is_rejected(
        self, stranded, interrupted
    ) -> None:
        stranded.get_drone("D2").battery = 45.0  # over the floor, not enough for the job

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D2")
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "can_finish_and_recover" in result.failed_checks

    def test_a_suitable_replacement_is_approved(self, stranded, interrupted) -> None:
        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D2")
        )

        assert result.verdict is SafetyVerdict.APPROVED
        assert result.failed_checks == []


class TestMissionState:
    def test_reassigning_a_running_mission_is_rejected(self, stranded) -> None:
        """M001 is ACTIVE. Stopping it first is Phase 7's orchestration."""
        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D2")
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "mission_is_reassignable" in result.failed_checks

    def test_handover_without_a_checkpoint_is_rejected(self, stranded) -> None:
        stranded.interrupt_mission("M001")  # stopped, but nothing saved

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D2")
        )

        assert "mission_has_checkpoint" in result.failed_checks

    def test_resuming_without_a_checkpoint_is_rejected(self, stranded) -> None:
        stranded.interrupt_mission("M001")

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.RESUME_MISSION, mission_id="M001", drone_id="D1")
        )

        assert "mission_has_checkpoint" in result.failed_checks

    def test_resuming_from_the_wrong_checkpoint_is_rejected(self, interrupted) -> None:
        result = SafetyEngine(interrupted).evaluate(
            decide(
                ActionType.RESUME_MISSION,
                mission_id="M001",
                drone_id="D1",
                resume_point="ZONE_A_GRID_01",
            )
        )

        assert "resume_point_matches" in result.failed_checks

    def test_pausing_a_mission_that_is_not_running_is_rejected(self, stranded) -> None:
        stranded.interrupt_mission("M001")

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.PAUSE_MISSION, mission_id="M001")
        )

        assert "mission_is_being_worked" in result.failed_checks

    def test_pausing_a_running_mission_is_approved(self, stranded) -> None:
        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.PAUSE_MISSION, mission_id="M001")
        )
        assert result.verdict is SafetyVerdict.APPROVED


class TestContinueMission:
    def test_continuing_through_a_critical_incident_is_rejected(
        self, stranded, incident
    ) -> None:
        from app.graph.nodes import deterministic_perception
        from app.graph.nodes import WorkflowContext

        perception = deterministic_perception(WorkflowContext(sim=stranded), incident)[
            "perception"
        ]
        assert perception.severity is IncidentSeverity.CRITICAL

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.CONTINUE_MISSION, drone_id="D1", mission_id="M001"),
            incident=incident,
            perception=perception,
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "no_critical_blocker" in result.failed_checks

    def test_continuing_through_a_warning_is_approved(self, stranded, incident) -> None:
        assert incident.severity is IncidentSeverity.WARNING

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.CONTINUE_MISSION, drone_id="D1", mission_id="M001"),
            incident=incident,
        )

        assert result.verdict is SafetyVerdict.APPROVED


# ---------------------------------------------------------------------------
# A. HUMAN_REQUIRED
# ---------------------------------------------------------------------------


class TestHumanRequired:
    def test_low_confidence_on_a_significant_action_asks_a_human(
        self, engine, incident
    ) -> None:
        result = engine.evaluate(
            decide(
                ActionType.RETURN_TO_SAFE_LOCATION,
                drone_id="D1",
                location_id="SL-01",
                confidence=0.2,
            ),
            incident=incident,
        )

        assert result.verdict is SafetyVerdict.HUMAN_REQUIRED
        assert result.failed_checks == []  # nothing is unsafe; it is uncertain
        assert "threshold" in result.reason

    def test_low_confidence_on_a_trivial_action_does_not(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(
                ActionType.CONTINUE_MISSION,
                drone_id="D1",
                mission_id="M001",
                confidence=0.2,
            ),
            incident=incident,
        )
        assert result.verdict is SafetyVerdict.APPROVED

    def test_the_decision_layer_can_ask_for_a_human_itself(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(
                ActionType.RETURN_TO_SAFE_LOCATION,
                drone_id="D1",
                location_id="SL-01",
                requires_human=True,
            ),
            incident=incident,
        )
        assert result.verdict is SafetyVerdict.HUMAN_REQUIRED

    def test_escalate_to_human_is_a_human_requirement(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.ESCALATE_TO_HUMAN, drone_id="D1"), incident=incident
        )
        assert result.verdict is SafetyVerdict.HUMAN_REQUIRED

    def test_a_security_alert_needs_authorisation_by_policy(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.SEND_SECURITY_ALERT, drone_id="D1"), incident=incident
        )

        assert result.verdict is SafetyVerdict.HUMAN_REQUIRED
        assert "outside the fleet" in result.reason

    def test_that_policy_is_configuration_not_code(self, stranded, incident) -> None:
        settings = Settings(
            **{
                **stranded.settings.model_dump(),
                "safety_require_human_for_security_alert": False,
            }
        )
        result = SafetyEngine(stranded, settings).evaluate(
            decide(ActionType.SEND_SECURITY_ALERT, drone_id="D1"), incident=incident
        )
        assert result.verdict is SafetyVerdict.APPROVED

    def test_missing_information_blocks_a_dispatch(self, stranded) -> None:
        """No incident and no coordinates: there is nowhere to send anyone."""
        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.DISPATCH_DRONE, drone_id="D2")
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "destination_is_reachable" in result.failed_checks


class TestHumanAnswer:
    def test_an_approval_produces_an_approved_verdict(self, engine, incident) -> None:
        proposal = decide(
            ActionType.RETURN_TO_SAFE_LOCATION,
            drone_id="D1",
            location_id="SL-01",
            requires_human=True,
        )

        result = engine.evaluate(
            proposal, incident=incident, human=HumanResponse(approved=True, responder="sam")
        )

        assert result.verdict is SafetyVerdict.APPROVED
        assert "sam approved" in result.reason

    def test_a_refusal_produces_a_rejection(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"),
            incident=incident,
            human=HumanResponse(approved=False, responder="sam", note="wait for the crew"),
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "wait for the crew" in result.reason

    def test_approval_does_not_suspend_validation(self, engine, stranded, incident) -> None:
        """Section 17: a yes authorises an action, it does not disable the checks."""
        proposal = decide(
            ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"
        )
        stranded.get_site("SL-01").safety_status = SiteSafetyStatus.UNSAFE

        result = engine.evaluate(
            proposal, incident=incident, human=HumanResponse(approved=True, responder="sam")
        )

        assert result.verdict is SafetyVerdict.REJECTED
        assert "site_is_usable" in result.failed_checks


# ---------------------------------------------------------------------------
# Explainability and approvals
# ---------------------------------------------------------------------------


class TestExplainability:
    def test_a_rejection_names_every_failing_check(self, engine, incident) -> None:
        result = engine.evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D99", location_id="SL-99"),
            incident=incident,
        )

        assert result.failed_checks
        assert result.failure_details
        assert result.reason != "unsafe"
        assert all(":" in detail for detail in result.failure_details)

    def test_every_check_that_ran_is_recorded(self, stranded, interrupted) -> None:
        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D2")
        )

        names = {c.name for c in result.checks}
        assert {
            "mission_exists",
            "mission_is_reassignable",
            "mission_has_checkpoint",
            "drone_exists",
            "drone_is_assignable",
            "drone_has_capabilities",
            "replacement_battery_floor",
            "can_finish_and_recover",
            "no_resource_conflict",
        } <= names

    def test_warnings_do_not_block(self, stranded, incident) -> None:
        """SL-02 has no charging: worth saying, not worth refusing."""
        stranded.get_drone("D1").battery = 60.0

        result = SafetyEngine(stranded).evaluate(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-02"),
            incident=incident,
        )

        assert result.verdict is SafetyVerdict.APPROVED
        assert any("no charging" in w for w in result.warnings)


class TestApprovalTokens:
    def test_an_approved_verdict_mints_one_token(self, engine, incident) -> None:
        before = APPROVALS.outstanding()

        auth = engine.authorise(
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"),
            incident=incident,
        )

        assert auth.may_execute
        assert APPROVALS.outstanding() == before + 1
        assert auth.approval.action is ActionType.RETURN_TO_SAFE_LOCATION

    def test_a_rejection_mints_nothing(self, engine, incident) -> None:
        before = APPROVALS.outstanding()

        auth = engine.authorise(
            decide(ActionType.RETURN_TO_MAIN_DOCK, drone_id="D1"), incident=incident
        )

        assert not auth.may_execute
        assert auth.approval is None
        assert APPROVALS.outstanding() == before

    def test_a_human_requirement_mints_nothing(self, engine, incident) -> None:
        auth = engine.authorise(
            decide(ActionType.SEND_SECURITY_ALERT, drone_id="D1"), incident=incident
        )
        assert auth.approval is None

    def test_actions_that_execute_nothing_mint_nothing(self, engine, incident) -> None:
        auth = engine.authorise(decide(ActionType.NO_ACTION, drone_id="D1"), incident=incident)
        assert auth.result.approved
        assert auth.approval is None

    def test_the_token_binds_to_the_tool_arguments(self, engine, incident) -> None:
        from app.safety.approval import fingerprint

        proposal = decide(
            ActionType.RETURN_TO_SAFE_LOCATION,
            drone_id="D1",
            mission_id="M001",
            location_id="SL-01",
        )
        auth = engine.authorise(proposal, incident=incident)

        # Bound to what the tool receives, not to the decision's wider payload.
        assert auth.approval.arguments_fingerprint == fingerprint(tool_arguments(proposal))
        assert tool_arguments(proposal) == {"drone_id": "D1", "location_id": "SL-01"}

    def test_a_human_approved_token_records_who_granted_it(self, engine, incident) -> None:
        auth = engine.authorise(
            decide(
                ActionType.RETURN_TO_SAFE_LOCATION,
                drone_id="D1",
                location_id="SL-01",
                requires_human=True,
            ),
            incident=incident,
            human=HumanResponse(approved=True, responder="sam"),
        )

        assert auth.may_execute
        assert auth.approval.granted_by == "safety-engine+human:sam"


class TestNoModelInvolved:
    def test_the_safety_package_never_calls_an_llm(self) -> None:
        """Structural: section 10 of the brief, asserted rather than promised."""
        from pathlib import Path

        for path in Path("app/safety").rglob("*.py"):
            text = path.read_text()
            for forbidden in ("app.llm", "LLMProvider", "provider.structured", "gemini"):
                assert forbidden not in text, f"{forbidden} appears in {path}"

    def test_evaluating_changes_nothing(self, engine, stranded, incident) -> None:
        before = stranded.snapshot()

        for action in ActionType:
            engine.evaluate(
                decide(action, drone_id="D1", mission_id="M001", location_id="SL-01"),
                incident=incident,
            )

        assert stranded.snapshot() == before
