"""Phase 6: the controlled tool layer.

Two properties, and the second one is the point of the phase:

* read tools return real state and change nothing;
* mutating tools cannot run without a valid, unspent safety approval — not by
  convention, but because the call raises before it reaches the simulator.

``TestCannotBypassSafety`` enumerates the four ways someone might try.
"""

from __future__ import annotations

import pytest

from app.graph.state import ActionType, DecisionOutput, HumanResponse
from app.safety import APPROVALS, ApprovalError, SafetyEngine
from app.simulator.models import DroneStatus, MissionStatus, SiteOperationalStatus
from app.simulator.simulator import DroneSimulator
from app.tools import (
    TOOLS,
    ToolContext,
    ToolError,
    dispatch_drone,
    get_available_drones,
    get_drone_state,
    get_mission_state,
    pause_mission,
    reassign_mission,
    resume_mission,
    return_to_main_dock,
    return_to_safe_location,
    send_security_alert,
)

pytestmark = pytest.mark.phase6


@pytest.fixture(autouse=True)
def clean_approvals():
    APPROVALS.revoke_all()
    yield
    APPROVALS.revoke_all()


@pytest.fixture
def stranded(sim: DroneSimulator) -> DroneSimulator:
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    return sim


@pytest.fixture
def ctx(stranded: DroneSimulator) -> ToolContext:
    return ToolContext(sim=stranded)


@pytest.fixture
def engine(stranded: DroneSimulator) -> SafetyEngine:
    return SafetyEngine(stranded)


def decide(action: ActionType, **fields) -> DecisionOutput:
    fields.setdefault("confidence", 0.9)
    fields.setdefault("reasoning", "test")
    return DecisionOutput(action=action, **fields)


def approval_for(engine: SafetyEngine, decision: DecisionOutput, **kwargs):
    auth = engine.authorise(decision, **kwargs)
    assert auth.may_execute, f"expected approval, got {auth.result.verdict} ({auth.result.reason})"
    return auth.approval


# ---------------------------------------------------------------------------
# B. Read-only tools
# ---------------------------------------------------------------------------


class TestReadTools:
    def test_drone_state_matches_the_simulator(self, ctx, stranded) -> None:
        state = get_drone_state(ctx, "D1")
        drone = stranded.get_drone("D1")

        assert state["drone_id"] == "D1"
        assert state["battery"] == pytest.approx(drone.battery, abs=0.05)
        assert state["status"] == drone.status.value
        assert set(state["capabilities"]) == {c.value for c in drone.capabilities}

    def test_mission_state_matches_the_simulator(self, ctx, stranded) -> None:
        state = get_mission_state(ctx, "M001")
        mission = stranded.get_mission("M001")

        assert state["mission_id"] == "M001"
        assert state["progress"] == pytest.approx(mission.progress, abs=0.05)
        assert state["remaining_work"] == pytest.approx(mission.remaining_work, abs=0.05)
        assert state["priority"] == mission.priority.value

    def test_available_drones_excludes_the_unavailable(self, ctx, stranded) -> None:
        stranded.flag_maintenance("D5", reason="test")

        ids = {d["drone_id"] for d in get_available_drones(ctx)}

        assert "D5" not in ids      # flagged for maintenance
        assert "D1" not in ids      # flying
        assert "D2" in ids

    def test_available_drones_can_filter_by_capability(self, ctx) -> None:
        ids = {d["drone_id"] for d in get_available_drones(ctx, ["NIGHT_FLIGHT"])}
        assert ids == {"D2"}

    def test_read_tools_change_nothing(self, ctx, stranded) -> None:
        before = stranded.snapshot()

        get_drone_state(ctx, "D1")
        get_mission_state(ctx, "M001")
        get_available_drones(ctx)

        assert stranded.snapshot() == before

    def test_read_tools_need_no_approval(self, ctx) -> None:
        """They take no approval argument at all, which is the clearest form."""
        assert get_drone_state(ctx, "D1")["drone_id"] == "D1"

    def test_the_read_and_mutating_split_is_declared(self) -> None:
        read = {"get_drone_state", "get_mission_state", "get_available_drones"}
        for name, tool in TOOLS.items():
            expected = name not in read
            assert getattr(tool, "aeromind_mutating", None) is expected, name

    @pytest.mark.parametrize(
        "tool,argument", [(get_drone_state, "D99"), (get_mission_state, "M999")]
    )
    def test_unknown_identifiers_are_rejected(self, ctx, tool, argument) -> None:
        with pytest.raises(ToolError, match="no such"):
            tool(ctx, argument)


# ---------------------------------------------------------------------------
# B. Mutating tools, with approval
# ---------------------------------------------------------------------------


class TestMutatingTools:
    def test_return_to_safe_location_lands_the_drone(self, ctx, engine, stranded) -> None:
        proposal = decide(
            ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"
        )
        result = return_to_safe_location(
            ctx, "D1", "SL-01", approval=approval_for(engine, proposal)
        )

        assert result.status == "SUCCEEDED"
        assert result.result["success"] is True
        assert stranded.get_drone("D1").status is DroneStatus.LANDED
        assert stranded.get_drone("D1").coordinates == stranded.get_site("SL-01").coordinates
        assert result.result["updated_state"]["status"] == "LANDED"

    def test_return_to_main_dock_brings_the_drone_home(self, ctx, engine, stranded) -> None:
        stranded.get_drone("D1").battery = 90.0
        proposal = decide(ActionType.RETURN_TO_MAIN_DOCK, drone_id="D1")

        result = return_to_main_dock(ctx, "D1", approval=approval_for(engine, proposal))

        assert result.status == "SUCCEEDED"
        assert stranded.get_drone("D1").coordinates == stranded.main_dock.coordinates

    def test_pause_mission_interrupts_it(self, ctx, engine, stranded) -> None:
        proposal = decide(ActionType.PAUSE_MISSION, mission_id="M001")

        result = pause_mission(ctx, "M001", approval=approval_for(engine, proposal))

        assert result.status == "SUCCEEDED"
        assert stranded.get_mission("M001").status is MissionStatus.INTERRUPTED

    def test_reassign_mission_hands_it_over(self, ctx, engine, stranded) -> None:
        stranded.save_checkpoint("M001", "ZONE_B_GRID_14")
        stranded.interrupt_mission("M001")
        proposal = decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D2")

        result = reassign_mission(ctx, "M001", "D2", approval=approval_for(engine, proposal))

        assert result.status == "SUCCEEDED"
        mission = stranded.get_mission("M001")
        assert mission.assigned_drone == "D2"
        assert mission.previous_drones == ["D1"]
        assert mission.resume_point == "ZONE_B_GRID_14"

    def test_resume_mission_restarts_from_the_checkpoint(self, ctx, engine, stranded) -> None:
        # Resuming means finishing the job, so D1 needs the charge for it. At
        # 28% the engine rejects this, correctly — that case is covered in
        # tests/test_safety.py.
        stranded.get_drone("D1").battery = 90.0
        stranded.save_checkpoint("M001", "ZONE_B_GRID_14")
        stranded.interrupt_mission("M001")
        proposal = decide(
            ActionType.RESUME_MISSION,
            mission_id="M001",
            drone_id="D1",
            resume_point="ZONE_B_GRID_14",
        )

        result = resume_mission(
            ctx, "M001", "ZONE_B_GRID_14", approval=approval_for(engine, proposal)
        )

        assert result.status == "SUCCEEDED"
        assert stranded.get_mission("M001").progress == pytest.approx(40.0)

    def test_dispatch_drone_sends_it(self, ctx, engine, stranded) -> None:
        target = stranded.get_mission("M001").target
        proposal = decide(
            ActionType.DISPATCH_DRONE,
            drone_id="D2",
            extra_arguments={"latitude": target.latitude, "longitude": target.longitude},
        )

        result = dispatch_drone(
            ctx,
            "D2",
            target.latitude,
            target.longitude,
            approval=approval_for(engine, proposal),
        )

        assert result.status == "SUCCEEDED"
        assert stranded.get_drone("D2").status is DroneStatus.ACTIVE
        assert stranded.get_drone("D2").coordinates == target

    def test_send_security_alert_moves_no_aircraft(self, ctx, engine, stranded) -> None:
        from app.simulator.events import unusual_activity

        incident = unusual_activity(stranded, "D1", image_path="data/frames/x.jpg")
        proposal = decide(
            ActionType.SEND_SECURITY_ALERT, extra_arguments={"incident_id": incident.id}
        )
        # Policy requires a human for a security alert, so supply one.
        approval = approval_for(
            engine,
            proposal,
            incident=incident,
            human=HumanResponse(approved=True, responder="sam"),
        )
        positions = {d.id: d.coordinates for d in stranded.drones.values()}

        result = send_security_alert(ctx, incident.id, approval=approval)

        assert result.status == "SUCCEEDED"
        assert result.result["updated_state"]["alert"]["incident_id"] == incident.id
        assert {d.id: d.coordinates for d in stranded.drones.values()} == positions

    def test_a_simulator_refusal_is_reported_not_raised(self, ctx, engine, stranded) -> None:
        """The simulator holds the transition table and can still say no."""
        stranded.save_checkpoint("M001", "ZONE_B_GRID_14")
        stranded.interrupt_mission("M001")
        proposal = decide(ActionType.REASSIGN_MISSION, mission_id="M001", drone_id="D2")
        approval = approval_for(engine, proposal)

        # Make D2 unusable after the approval was minted.
        stranded.flag_maintenance("D2", reason="test")
        result = reassign_mission(ctx, "M001", "D2", approval=approval)

        assert result.status == "FAILED"
        assert "not assignable" in result.error
        assert stranded.get_mission("M001").assigned_drone == "D1"


class TestInvalidArguments:
    def test_an_unknown_drone_is_rejected_before_anything_happens(
        self, ctx, engine, stranded
    ) -> None:
        proposal = decide(ActionType.RETURN_TO_MAIN_DOCK, drone_id="D99")
        # The engine would reject this too; mint by hand to test the tool alone.
        approval = APPROVALS.issue(ActionType.RETURN_TO_MAIN_DOCK, {"drone_id": "D99"})
        before = stranded.snapshot()

        with pytest.raises(ToolError, match="no such drone"):
            return_to_main_dock(ctx, "D99", approval=approval)

        assert stranded.snapshot() == before

    def test_an_unusable_site_is_rejected_by_the_tool_too(self, ctx, stranded) -> None:
        """Defence in depth: the engine checked, and the tool checks again."""
        approval = APPROVALS.issue(
            ActionType.RETURN_TO_SAFE_LOCATION, {"drone_id": "D1", "location_id": "SL-01"}
        )
        stranded.get_site("SL-01").operational_status = SiteOperationalStatus.OFFLINE

        with pytest.raises(ToolError, match="not usable"):
            return_to_safe_location(ctx, "D1", "SL-01", approval=approval)

    def test_a_dispatch_without_coordinates_is_rejected(self, ctx) -> None:
        approval = APPROVALS.issue(ActionType.DISPATCH_DRONE, {"drone_id": "D2"})

        with pytest.raises(ToolError, match="latitude and a longitude"):
            dispatch_drone(ctx, "D2", None, None, approval=approval)

    def test_an_alert_without_an_incident_is_rejected(self, ctx) -> None:
        approval = APPROVALS.issue(ActionType.SEND_SECURITY_ALERT, {})

        with pytest.raises(ToolError, match="needs an incident id"):
            send_security_alert(ctx, None, approval=approval)


# ---------------------------------------------------------------------------
# B. The boundary
# ---------------------------------------------------------------------------


class TestCannotBypassSafety:
    """Four ways to try, four refusals. Section 12 of the Phase 6 brief."""

    def test_no_approval_at_all(self, ctx, stranded) -> None:
        before = stranded.snapshot()

        with pytest.raises(ApprovalError, match="no safety approval"):
            return_to_safe_location(ctx, "D1", "SL-01")

        assert stranded.snapshot() == before

    def test_an_approval_for_a_different_action(self, ctx, engine, stranded) -> None:
        approval = approval_for(
            engine, decide(ActionType.PAUSE_MISSION, mission_id="M001")
        )
        before = stranded.snapshot()

        with pytest.raises(ApprovalError, match="authorises PAUSE_MISSION"):
            return_to_safe_location(ctx, "D1", "SL-01", approval=approval)

        assert stranded.snapshot() == before

    def test_an_approval_for_different_arguments(self, ctx, engine, stranded) -> None:
        """Approve a diversion to SL-01, then try to fly to SL-02 with it."""
        approval = approval_for(
            engine,
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"),
        )
        before = stranded.snapshot()

        with pytest.raises(ApprovalError, match="different arguments"):
            return_to_safe_location(ctx, "D1", "SL-02", approval=approval)

        assert stranded.snapshot() == before

    def test_an_approval_used_twice(self, ctx, engine, stranded) -> None:
        approval = approval_for(
            engine,
            decide(ActionType.RETURN_TO_SAFE_LOCATION, drone_id="D1", location_id="SL-01"),
        )
        return_to_safe_location(ctx, "D1", "SL-01", approval=approval)
        after_first = stranded.snapshot()

        with pytest.raises(ApprovalError, match="already been used"):
            return_to_safe_location(ctx, "D1", "SL-01", approval=approval)

        assert stranded.snapshot() == after_first

    @pytest.mark.parametrize(
        "name",
        [
            "return_to_main_dock",
            "return_to_safe_location",
            "dispatch_drone",
            "pause_mission",
            "reassign_mission",
            "resume_mission",
            "send_security_alert",
        ],
    )
    def test_every_mutating_tool_demands_authorisation(self, ctx, name) -> None:
        """No mutating tool is exempt, including the ones that move nothing."""
        tool = TOOLS[name]
        arguments = {
            "return_to_main_dock": ("D1",),
            "return_to_safe_location": ("D1", "SL-01"),
            "dispatch_drone": ("D2", 17.45, 78.38),
            "pause_mission": ("M001",),
            "reassign_mission": ("M001", "D2"),
            "resume_mission": ("M001",),
            "send_security_alert": ("INC-0001",),
        }[name]

        with pytest.raises(ApprovalError):
            tool(ctx, *arguments)

    def test_a_rejected_proposal_yields_no_token_to_misuse(self, engine, stranded) -> None:
        auth = engine.authorise(decide(ActionType.RETURN_TO_MAIN_DOCK, drone_id="D1"))

        assert auth.result.verdict.value == "REJECTED"
        assert auth.approval is None
        assert APPROVALS.outstanding() == 0
