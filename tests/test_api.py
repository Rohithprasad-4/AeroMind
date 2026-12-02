"""Phase 14: the HTTP layer, and the boundary it must not cross.

Most of this file is ordinary API testing — status codes, schemas, 404s. Four
classes are not, and they are the ones worth reading:

``TestSafetyBoundaryRejection`` (section 25) — an API request whose proposal
the safety engine genuinely refuses. No tool runs, and the world is unchanged
afterwards. The refusal is real: a hard check fails against live state, not a
patched verdict.

``TestSafetyBoundaryApproval`` (section 26) — the same path when the verdict is
APPROVED, proving the layers are actually connected and that the first test is
not passing because nothing was wired up. Nothing is mocked in either.

``TestNoToolEndpoint`` (section 16) — the API exposes no way to run a tool. The
OpenAPI schema is searched for one, because "we did not add that route" is a
claim worth checking against the generated document rather than memory.

``TestCorrelation`` (sections 17-18) — one identifier from the HTTP request
through the graph, the agents, the safety engine and the tool. Checked by
reading the log records the request produced, not by trusting the header.

Nothing here needs a model, a key, LangSmith or the network. PostgreSQL is
optional and the tests that want it say so.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.deps import REQUEST_ID_HEADER
from app.api.main import create_app
from app.api.runtime import build_runtime
from app.config import Settings
from app.observability import CorrelationFilter, reenable_application_loggers
from app.observability.logs import _fields_of

pytestmark = pytest.mark.phase14


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_client(
    settings: Settings,
    *,
    setup=None,
    with_database: bool = False,
    with_knowledge: bool = False,
    **app_kwargs: Any,
) -> TestClient:
    """A client over a freshly built world.

    Per test rather than shared: ``POST /incidents`` changes the fleet, and a
    suite whose outcome depends on the order its tests ran is a suite that
    will eventually lie. The database and the knowledge index are off by
    default because most of these tests are about HTTP, and building the index
    for each of them would be most of the runtime.
    """
    runtime = build_runtime(
        settings, with_database=with_database, with_knowledge=with_knowledge
    )
    if setup is not None:
        setup(runtime.sim)
    return TestClient(create_app(settings, runtime=runtime, configure_logging=False))


def flying(sim, mission="M001", drone="D1", progress: float = 40.0):
    sim.assign_mission(mission, drone)
    sim.start_mission(mission)
    if progress:
        sim.advance_mission(mission, progress)
    return sim


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with make_client(settings) as c:
        yield c


@pytest.fixture
def flying_client(settings: Settings) -> Iterator[TestClient]:
    """D1 is 40% through M001 — a world where something can go wrong."""
    with make_client(settings, setup=flying) as c:
        yield c


class RecordingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.addFilter(CorrelationFilter())
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def fields(self) -> list[dict[str, Any]]:
        return [_fields_of(r) for r in self.records]


@pytest.fixture
def captured() -> Iterator[RecordingHandler]:
    handler = RecordingHandler()
    root = logging.getLogger()
    previous = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    reenable_application_loggers()
    try:
        yield handler
    finally:
        root.removeHandler(handler)
        root.setLevel(previous)


# ---------------------------------------------------------------------------
# 1. Health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_is_ok(self, client: TestClient) -> None:
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok", "service": "aeromind"}

    def test_health_touches_nothing(self, settings: Settings) -> None:
        """Section 3: it must not depend on a model — or on anything else.

        Built with every optional subsystem off, so a green /health while the
        database is down is a property rather than a coincidence.
        """
        with make_client(settings, with_database=False, with_knowledge=False) as c:
            assert c.get("/health").status_code == 200

    def test_readiness_reports_each_subsystem(self, client: TestClient) -> None:
        body = client.get("/ready").json()

        assert body["ready"] is True
        assert body["drones"] == 5
        assert body["missions"] == 3
        names = {c["name"] for c in body["capabilities"]}
        assert {"database", "knowledge", "memory", "maintenance", "vision", "llm"} <= names

    def test_readiness_does_not_depend_on_langsmith(self, client: TestClient) -> None:
        """Section 30. Tracing is optional; readiness must not make it required."""
        body = client.get("/ready").json()

        assert body["ready"] is True
        assert "langsmith" not in {c["name"] for c in body["capabilities"]}

    def test_readiness_is_true_with_no_database(self, settings: Settings) -> None:
        with make_client(settings, with_database=False) as c:
            body = c.get("/ready").json()

        assert body["ready"] is True
        assert any(
            c["name"] == "database" and c["available"] is False
            for c in body["capabilities"]
        )


# ---------------------------------------------------------------------------
# 2-4. Drones
# ---------------------------------------------------------------------------


class TestDrones:
    def test_lists_the_fleet(self, client: TestClient) -> None:
        body = client.get("/drones").json()

        assert body["count"] == 5
        assert [d["drone_id"] for d in body["drones"]] == ["D1", "D2", "D3", "D4", "D5"]

    def test_a_drone_carries_the_fields_the_brief_asks_for(self, client: TestClient) -> None:
        drone = client.get("/drones/D1").json()

        for field in (
            "drone_id", "status", "battery", "location", "capabilities",
            "is_assignable", "maintenance_required",
        ):
            assert field in drone, f"missing {field}"
        assert drone["drone_id"] == "D1"
        assert 0 <= drone["battery"] <= 100
        assert "RGB_CAMERA" in drone["capabilities"]

    def test_a_missing_drone_is_404(self, client: TestClient) -> None:
        response = client.get("/drones/NOPE")

        assert response.status_code == 404
        assert response.json()["error"] == "drone_not_found"

    def test_assignable_only_filters(self, settings: Settings) -> None:
        def ground_one(sim):
            sim.flag_maintenance("D3", reason="evaluation fixture")

        with make_client(settings, setup=ground_one) as c:
            everyone = c.get("/drones").json()["count"]
            assignable = c.get("/drones", params={"assignable_only": True}).json()

        assert assignable["count"] == everyone - 1
        assert "D3" not in [d["drone_id"] for d in assignable["drones"]]

    def test_a_grounded_drone_says_so(self, settings: Settings) -> None:
        def ground_one(sim):
            sim.flag_maintenance("D3", reason="three communication failures")

        with make_client(settings, setup=ground_one) as c:
            drone = c.get("/drones/D3").json()

        assert drone["maintenance_required"] is True
        assert drone["is_assignable"] is False

    def test_no_internal_fields_leak(self, client: TestClient) -> None:
        """Section 4 and 13: the API contract is not the domain model."""
        drone = client.get("/drones/D1").json()

        for internal in ("health", "id", "coordinates", "_sa_instance_state"):
            assert internal not in drone


# ---------------------------------------------------------------------------
# 5-7. Missions
# ---------------------------------------------------------------------------


class TestMissions:
    def test_lists_missions(self, client: TestClient) -> None:
        body = client.get("/missions").json()

        assert body["count"] == 3
        assert [m["mission_id"] for m in body["missions"]] == ["M001", "M002", "M003"]

    def test_a_mission_carries_the_fields_the_brief_asks_for(
        self, flying_client: TestClient
    ) -> None:
        mission = flying_client.get("/missions/M001").json()

        for field in (
            "mission_id", "status", "assigned_drone", "progress",
            "latest_checkpoint", "priority", "deadline", "resume_point",
        ):
            assert field in mission, f"missing {field}"
        assert mission["assigned_drone"] == "D1"
        assert mission["progress"] == pytest.approx(40.0)

    def test_a_missing_mission_is_404(self, client: TestClient) -> None:
        response = client.get("/missions/NOPE")

        assert response.status_code == 404
        assert response.json()["error"] == "mission_not_found"

    def test_a_checkpoint_is_exposed_when_one_exists(self, settings: Settings) -> None:
        def with_checkpoint(sim):
            flying(sim, progress=70.0)
            sim.save_checkpoint("M001", "Zone_B_Grid_14", note="api test")

        with make_client(settings, setup=with_checkpoint) as c:
            mission = c.get("/missions/M001").json()

        assert mission["latest_checkpoint"]["label"] == "Zone_B_Grid_14"
        assert mission["checkpoint_count"] == 1


class TestTimeline:
    def test_a_timeline_contains_only_real_events(self, settings: Settings) -> None:
        """Section 10: no fabricated events, and every one names its source."""
        def with_history(sim):
            flying(sim, progress=60.0)
            sim.save_checkpoint("M001", "Zone_A_Grid_07")

        with make_client(settings, setup=with_history) as c:
            body = c.get("/missions/M001/timeline").json()

        kinds = {e["kind"] for e in body["events"]}
        assert "mission_created" in kinds
        assert "drone_assigned" in kinds
        assert "checkpoint" in kinds
        assert all(e["source"] for e in body["events"])
        assert body["sources"] == ["simulator"]

    def test_an_incident_appears_on_the_timeline(self, flying_client: TestClient) -> None:
        flying_client.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        )

        body = flying_client.get("/missions/M001/timeline").json()

        assert any(e["kind"] == "incident" for e in body["events"])

    def test_events_are_chronological(self, settings: Settings) -> None:
        def with_history(sim):
            flying(sim, progress=30.0)
            sim.save_checkpoint("M001", "A")
            sim.advance_clock(60)
            sim.advance_mission("M001", 30.0)
            sim.save_checkpoint("M001", "B")

        with make_client(settings, setup=with_history) as c:
            events = c.get("/missions/M001/timeline").json()["events"]

        timed = [e["at"] for e in events if e["at"] is not None]
        assert timed == sorted(timed)

    def test_an_unplaceable_event_is_listed_without_a_time(
        self, flying_client: TestClient
    ) -> None:
        """A handover is real; the simulator does not record when. None, not a guess."""
        events = flying_client.get("/missions/M001/timeline").json()["events"]
        assigned = [e for e in events if e["kind"] == "drone_assigned"]

        assert assigned and assigned[0]["at"] is None

    def test_a_missing_mission_is_404(self, client: TestClient) -> None:
        assert client.get("/missions/NOPE/timeline").status_code == 404


# ---------------------------------------------------------------------------
# 8-11. Incidents
# ---------------------------------------------------------------------------


class TestIncidentValidation:
    def test_an_unknown_incident_type_is_400(self, flying_client: TestClient) -> None:
        response = flying_client.post(
            "/incidents", json={"incident_type": "ALIEN_ABDUCTION", "drone_id": "D1"}
        )

        assert response.status_code == 400
        assert response.json()["error"] == "invalid_incident_type"
        assert "LOW_BATTERY" in response.json()["detail"]

    def test_an_unknown_severity_is_400(self, flying_client: TestClient) -> None:
        response = flying_client.post(
            "/incidents",
            json={"incident_type": "GPS_DEGRADED", "drone_id": "D1", "severity": "VERY_BAD"},
        )

        assert response.status_code == 400
        assert response.json()["error"] == "invalid_severity"

    def test_an_unknown_drone_is_404(self, client: TestClient) -> None:
        response = client.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "ZZ"}
        )

        assert response.status_code == 404

    def test_a_missing_field_is_422(self, client: TestClient) -> None:
        """FastAPI's own validation, rendered in this API's error shape."""
        response = client.post("/incidents", json={"incident_type": "GPS_DEGRADED"})

        assert response.status_code == 422
        body = response.json()
        assert body["error"] == "validation_error"
        assert "drone_id" in body["detail"]

    def test_an_incident_needing_a_frame_says_which(self, flying_client: TestClient) -> None:
        response = flying_client.post(
            "/incidents", json={"incident_type": "UNUSUAL_ACTIVITY", "drone_id": "D1"}
        )

        assert response.status_code == 400
        assert response.json()["error"] == "incomplete_incident"


class TestIncidentRun:
    def test_an_incident_reaches_the_real_workflow(self, flying_client: TestClient) -> None:
        """Section 6: no second incident-processing implementation."""
        body = flying_client.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        ).json()

        nodes = [n["node"] for n in body["nodes"]]
        assert "perception_agent" in nodes
        assert "mission_agent" in nodes
        assert "resource_agent" in nodes
        assert "decision_agent" in nodes
        assert "safety_engine" in nodes

    def test_the_response_carries_the_section_7_fields(
        self, flying_client: TestClient
    ) -> None:
        body = flying_client.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        ).json()

        assert body["incident_id"].startswith("INC-")
        assert body["run_id"].startswith("RUN-")
        for section in ("perception", "mission_analysis", "resource_analysis", "decision", "safety"):
            assert body[section] is not None, f"missing {section}"
        assert body["decision"]["action"]
        assert body["safety"]["verdict"] in ("APPROVED", "REJECTED", "HUMAN_REQUIRED")

    def test_the_response_is_a_projection_not_the_graph_state(
        self, flying_client: TestClient
    ) -> None:
        """Section 7: no huge internal LangGraph state objects."""
        body = flying_client.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        ).json()

        for internal in ("trace", "recovery_plan", "decision_record_id", "incident_coordinates"):
            assert internal not in body

    def test_the_severity_comes_from_the_simulators_own_thresholds(
        self, flying_client: TestClient
    ) -> None:
        """The typed constructor sets the telemetry perception reads.

        A generic injection would leave the drone's health untouched, and
        perception — doing its job — would downgrade an incident the world does
        not actually have.
        """
        brief = flying_client.post(
            "/incidents",
            json={
                "incident_type": "COMMUNICATION_LOST",
                "drone_id": "D1",
                "details": {"silent_seconds": 10},
            },
        ).json()

        assert brief["severity"] == "WARNING"
        assert brief["decision"]["action"] == "CONTINUE_MISSION"

    def test_a_lost_link_escalates(self, flying_client: TestClient) -> None:
        body = flying_client.post(
            "/incidents",
            json={"incident_type": "COMMUNICATION_LOST", "drone_id": "D1",
                  "details": {"silent_seconds": 45}},
        ).json()

        assert body["severity"] == "CRITICAL"
        assert body["decision"]["action"] == "ESCALATE_TO_HUMAN"
        assert body["awaiting_human"] is True
        assert body["tool"] is None

    def test_advisory_mode_decides_without_executing(
        self, flying_client: TestClient
    ) -> None:
        body = flying_client.post(
            "/incidents",
            json={"incident_type": "GPS_DEGRADED", "drone_id": "D1", "execute_actions": False},
        ).json()

        assert body["decision"] is not None
        assert body["safety"] is not None
        assert body["tool"] is None

    def test_the_workflow_actually_changed_the_world(self, settings: Settings) -> None:
        """An API call that reaches a tool moves the simulator, not a copy."""
        with make_client(settings, setup=lambda sim: flying(sim, progress=30.0)) as c:
            before = c.get("/missions/M001").json()["status"]
            c.post(
                "/incidents",
                json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"},
            )
            after = c.get("/missions/M001").json()["status"]

        assert before == "ACTIVE"
        assert after != before   # PAUSE_MISSION was approved and carried out


class TestIncidentLookup:
    def test_an_incident_can_be_read_back(self, flying_client: TestClient) -> None:
        created = flying_client.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        ).json()

        body = flying_client.get(f"/incidents/{created['incident_id']}").json()

        assert body["incident_id"] == created["incident_id"]
        assert body["incident_type"] == "GPS_DEGRADED"
        assert body["drone_id"] == "D1"

    def test_a_missing_incident_is_404(self, client: TestClient) -> None:
        response = client.get("/incidents/INC-9999")

        assert response.status_code == 404
        assert response.json()["error"] == "incident_not_found"

    def test_memory_fields_are_absent_without_a_database(
        self, flying_client: TestClient
    ) -> None:
        """Section 8: expose what exists; do not invent database records."""
        created = flying_client.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        ).json()

        body = flying_client.get(f"/incidents/{created['incident_id']}").json()

        assert body["remembered"] is False
        assert body["outcome"] is None
        assert body["executed_action"] is None


# ---------------------------------------------------------------------------
# 12-13, 25-26. Recovery and the safety boundary
# ---------------------------------------------------------------------------


class TestRecoveryValidation:
    def test_a_missing_mission_is_404(self, client: TestClient) -> None:
        response = client.post("/missions/NOPE/recover", json={})

        assert response.status_code == 404

    def test_a_mission_with_no_drone_is_409(self, client: TestClient) -> None:
        """It exists; it cannot be recovered. Refused, not missing, not broken."""
        response = client.post("/missions/M002/recover", json={})

        assert response.status_code == 409
        assert response.json()["error"] == "mission_not_assigned"

    def test_the_client_cannot_name_the_replacement(self, flying_client: TestClient) -> None:
        """Choosing one belongs to the planner and the safety engine.

        An unknown field is ignored rather than honoured, so a client that
        tries cannot influence resource selection.
        """
        body = flying_client.post(
            "/missions/M001/recover",
            json={"incident_type": "DRONE_FAILURE", "replacement_drone": "D4"},
        ).json()

        assert body["decision"]["action"] != "REASSIGN_MISSION" or (
            body["decision"]["drone_id"] != "D4"
        )
        candidates = body["resource_analysis"]["candidates"]
        d4 = next((c for c in candidates if c["drone_id"] == "D4"), None)
        # D4 lacks the thermal payload M001 needs; asking for it changes nothing.
        assert d4 is None or not d4["is_viable"]


class TestSafetyBoundaryRejection:
    """Section 25. The test the whole phase is judged on.

    The refusal is genuine: M001 is assigned but never started, so the
    ``mission_is_being_worked`` check fails against live state when the
    proposal reaches the safety engine. Nothing is patched, and no verdict is
    forced — the world simply does not permit the action.
    """

    @pytest.fixture
    def assigned_not_started(self, settings: Settings) -> Iterator[TestClient]:
        with make_client(settings, setup=lambda sim: sim.assign_mission("M001", "D1")) as c:
            yield c

    def test_the_safety_engine_refuses(self, assigned_not_started: TestClient) -> None:
        body = assigned_not_started.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        ).json()

        assert body["safety"]["verdict"] == "REJECTED"
        assert "mission_is_being_worked" in body["safety"]["failed_checks"]
        assert body["safety"]["reason"]

    def test_no_tool_executed(self, assigned_not_started: TestClient) -> None:
        body = assigned_not_started.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        ).json()

        assert body["tool"] is None

    def test_the_world_did_not_change(self, assigned_not_started: TestClient) -> None:
        before = assigned_not_started.get("/missions/M001").json()
        before_drone = assigned_not_started.get("/drones/D1").json()

        assigned_not_started.post(
            "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
        )

        after = assigned_not_started.get("/missions/M001").json()
        after_drone = assigned_not_started.get("/drones/D1").json()
        assert after["status"] == before["status"]
        assert after["progress"] == before["progress"]
        assert after_drone["status"] == before_drone["status"]

    def test_the_same_refusal_through_the_recovery_endpoint(
        self, assigned_not_started: TestClient
    ) -> None:
        """Section 25 names recovery specifically. Same boundary, same result."""
        before = assigned_not_started.get("/missions/M001").json()

        body = assigned_not_started.post(
            "/missions/M001/recover", json={"incident_type": "GPS_DEGRADED"}
        ).json()

        assert body["safety"]["verdict"] in ("REJECTED", "HUMAN_REQUIRED")
        assert body["tool"] is None
        after = assigned_not_started.get("/missions/M001").json()
        assert after["status"] == before["status"]
        assert after["assigned_drone"] == before["assigned_drone"]

    def test_an_escalation_also_executes_nothing(self, flying_client: TestClient) -> None:
        """The other half of the boundary: HUMAN_REQUIRED is not APPROVED."""
        body = flying_client.post(
            "/missions/M001/recover",
            json={"incident_type": "COMMUNICATION_LOST", "details": {"silent_seconds": 45}},
        ).json()

        assert body["safety"]["verdict"] == "HUMAN_REQUIRED"
        assert body["tool"] is None
        assert body["awaiting_human"] is True


class TestSafetyBoundaryApproval:
    """Section 26. The layers really are connected.

    Without this, the rejection test above would pass just as well on an API
    that never reached the safety engine at all.
    """

    def test_an_approved_action_runs_a_real_tool_and_moves_the_world(
        self, settings: Settings
    ) -> None:
        with make_client(settings, setup=lambda sim: flying(sim, progress=40.0)) as c:
            before = c.get("/drones/D1").json()

            body = c.post(
                "/incidents",
                json={"incident_type": "GPS_DEGRADED", "drone_id": "D1",
                      "details": {"fix_quality": 0.1}},
            ).json()

            after = c.get("/drones/D1").json()

        assert body["safety"]["verdict"] == "APPROVED"
        assert body["tool"] is not None
        assert body["tool"]["status"] == "SUCCEEDED"
        assert after["status"] != before["status"]

    def test_the_tool_that_ran_is_the_one_the_decision_named(
        self, settings: Settings
    ) -> None:
        with make_client(settings, setup=lambda sim: flying(sim, progress=40.0)) as c:
            body = c.post(
                "/incidents",
                json={"incident_type": "GPS_DEGRADED", "drone_id": "D1",
                      "details": {"fix_quality": 0.1}},
            ).json()

        assert body["decision"]["action"] == "RETURN_TO_MAIN_DOCK"
        assert body["tool"]["tool_name"] == "return_to_main_dock"

    def test_every_safety_check_is_reported(self, settings: Settings) -> None:
        with make_client(settings, setup=lambda sim: flying(sim, progress=40.0)) as c:
            body = c.post(
                "/incidents", json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"}
            ).json()

        assert len(body["safety"]["checks"]) >= 1
        assert all("name" in c and "passed" in c for c in body["safety"]["checks"])


class TestNoToolEndpoint:
    """Section 16. No generic remote tool execution, checked against the schema."""

    def test_no_route_executes_a_tool(self, client: TestClient) -> None:
        paths = client.get("/openapi.json").json()["paths"]

        for path in paths:
            assert "tool" not in path.lower(), f"{path} looks like tool execution"
            assert "execute" not in path.lower()

    def test_the_only_mutating_routes_are_domain_operations(
        self, client: TestClient
    ) -> None:
        paths = client.get("/openapi.json").json()["paths"]
        posts = sorted(p for p, ops in paths.items() if "post" in ops)

        assert posts == ["/evaluation/run", "/incidents", "/missions/{mission_id}/recover"]

    def test_there_is_no_simulator_mutation_endpoint(self, client: TestClient) -> None:
        """No way to move a drone, assign a mission or set a battery directly."""
        paths = client.get("/openapi.json").json()["paths"]

        for forbidden in ("/drones/{drone_id}/move", "/drones/{drone_id}/battery",
                          "/missions/{mission_id}/assign", "/simulator"):
            assert forbidden not in paths


# ---------------------------------------------------------------------------
# 14-15. Evaluation
# ---------------------------------------------------------------------------


class TestEvaluation:
    def test_the_catalogue_is_listed(self, client: TestClient) -> None:
        body = client.get("/evaluation/scenarios").json()

        assert body["count"] >= 35
        assert "battery" in body["categories"]
        assert all(s["scenario_id"] and s["category"] for s in body["scenarios"])

    @pytest.mark.slow
    def test_a_filtered_run_returns_measured_results(self, client: TestClient) -> None:
        response = client.post("/evaluation/run", json={"categories": ["gps"]})

        assert response.status_code == 200
        body = response.json()
        assert body["evaluation_run_id"].startswith("EVAL-")
        assert body["mode"] == "offline"
        assert body["total_scenarios"] == len(body["results"])
        assert body["passed"] + body["failed"] == body["evaluated"]

    @pytest.mark.slow
    def test_running_by_scenario_id(self, client: TestClient) -> None:
        body = client.post(
            "/evaluation/run", json={"scenario_ids": ["battery_01_low"]}
        ).json()

        assert body["total_scenarios"] == 1
        assert body["results"][0]["scenario_id"] == "battery_01_low"

    def test_an_unknown_scenario_is_400(self, client: TestClient) -> None:
        response = client.post("/evaluation/run", json={"scenario_ids": ["not_a_scenario"]})

        assert response.status_code == 400
        assert response.json()["error"] == "unknown_scenario"

    def test_an_unknown_category_is_400(self, client: TestClient) -> None:
        response = client.post("/evaluation/run", json={"categories": ["nonsense"]})

        assert response.status_code == 400
        assert response.json()["error"] == "unknown_category"

    def test_results_are_404_before_a_run(self, client: TestClient) -> None:
        response = client.get("/evaluation/results")

        assert response.status_code == 404
        assert response.json()["error"] == "no_evaluation_run"

    @pytest.mark.slow
    def test_results_return_the_last_run(self, client: TestClient) -> None:
        run = client.post("/evaluation/run", json={"categories": ["gps"]}).json()

        stored = client.get("/evaluation/results").json()

        assert stored["evaluation_run_id"] == run["evaluation_run_id"]

    @pytest.mark.slow
    def test_no_benchmark_number_is_hard_coded(self, client: TestClient) -> None:
        """Section 12. Every figure comes from the run that just happened."""
        body = client.post("/evaluation/run", json={"categories": ["gps"]}).json()

        for metric, rate in body["accuracy"].items():
            correct, asserted = body["counts"][metric]
            assert rate == pytest.approx(correct / asserted)

    @pytest.mark.slow
    def test_an_evaluation_run_does_not_disturb_the_api_world(
        self, settings: Settings
    ) -> None:
        """The suite builds its own worlds; the fleet is untouched."""
        with make_client(settings, setup=lambda sim: flying(sim, progress=40.0)) as c:
            before = c.get("/drones").json()
            c.post("/evaluation/run", json={"categories": ["gps"]})
            after = c.get("/drones").json()

        assert before == after

    @pytest.mark.slow
    def test_evaluation_needs_no_credentials(self, client: TestClient) -> None:
        """Section 11: no LangSmith, no LLM API for the deterministic mode."""
        from app.observability import tracing_enabled

        assert tracing_enabled() is False
        assert client.post("/evaluation/run", json={"categories": ["gps"]}).status_code == 200


# ---------------------------------------------------------------------------
# 16. CORS
# ---------------------------------------------------------------------------


class TestCors:
    def test_cors_is_off_by_default(self, settings: Settings) -> None:
        """Section 19: never unrestricted by default."""
        assert settings.cors_allowed_origins == ""
        assert settings.cors_origins == []

        with make_client(settings) as c:
            response = c.get("/health", headers={"Origin": "http://evil.example"})

        assert "access-control-allow-origin" not in {k.lower() for k in response.headers}

    def test_a_configured_origin_is_allowed(self, settings: Settings) -> None:
        configured = settings.model_copy(
            update={"cors_allowed_origins": "http://localhost:8501"}
        )

        with make_client(configured) as c:
            response = c.get("/health", headers={"Origin": "http://localhost:8501"})

        assert response.headers["access-control-allow-origin"] == "http://localhost:8501"

    def test_an_unconfigured_origin_is_not_allowed(self, settings: Settings) -> None:
        configured = settings.model_copy(
            update={"cors_allowed_origins": "http://localhost:8501"}
        )

        with make_client(configured) as c:
            response = c.get("/health", headers={"Origin": "http://evil.example"})

        assert response.headers.get("access-control-allow-origin") != "http://evil.example"

    def test_several_origins_parse(self, settings: Settings) -> None:
        configured = settings.model_copy(
            update={"cors_allowed_origins": "http://a.test, http://b.test ,"}
        )

        assert configured.cors_origins == ["http://a.test", "http://b.test"]

    def test_credentials_are_off_by_default(self, settings: Settings) -> None:
        assert settings.cors_allow_credentials is False


# ---------------------------------------------------------------------------
# 17-18. Correlation and errors
# ---------------------------------------------------------------------------


class TestCorrelation:
    """Sections 17-18. One identifier, HTTP request to tool."""

    def test_a_request_id_is_returned(self, client: TestClient) -> None:
        response = client.get("/drones")

        assert response.headers[REQUEST_ID_HEADER].startswith("RUN-")

    def test_a_client_supplied_id_is_reused(self, client: TestClient) -> None:
        response = client.get("/drones", headers={REQUEST_ID_HEADER: "REQ-abc-123"})

        assert response.headers[REQUEST_ID_HEADER] == "REQ-abc-123"

    def test_the_id_reaches_the_workflow(
        self, flying_client: TestClient, captured: RecordingHandler
    ) -> None:
        """The chain the brief draws, checked in the logs rather than assumed."""
        response = flying_client.post(
            "/incidents",
            json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"},
            headers={REQUEST_ID_HEADER: "REQ-trace-me"},
        )

        assert response.json()["run_id"] == "REQ-trace-me"

        nodes = [
            f for f in captured.fields()
            if f.get("event") == "node.completed" and f.get("run_id") == "REQ-trace-me"
        ]
        assert nodes, "no node logged under the request's id"
        assert {f["node"] for f in nodes} >= {
            "perception_agent", "decision_agent", "safety_engine"
        }

    def test_the_safety_engine_is_correlated_too(
        self, flying_client: TestClient, captured: RecordingHandler
    ) -> None:
        flying_client.post(
            "/incidents",
            json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"},
            headers={REQUEST_ID_HEADER: "REQ-safety"},
        )

        safety = [
            _fields_of(r) for r in captured.records if r.name.startswith("app.safety")
        ]
        assert safety
        assert all(f.get("run_id") == "REQ-safety" for f in safety)

    def test_each_request_gets_its_own_id(self, client: TestClient) -> None:
        first = client.get("/drones").headers[REQUEST_ID_HEADER]
        second = client.get("/drones").headers[REQUEST_ID_HEADER]

        assert first != second

    def test_the_id_appears_on_an_error_response(self, client: TestClient) -> None:
        response = client.get("/drones/NOPE", headers={REQUEST_ID_HEADER: "REQ-404"})

        assert response.json()["request_id"] == "REQ-404"
        assert response.headers[REQUEST_ID_HEADER] == "REQ-404"

    def test_langsmith_stays_optional(self, client: TestClient) -> None:
        """Section 16 of Phase 13, still true through the API."""
        from app.observability import tracing_enabled

        assert tracing_enabled() is False
        assert client.get("/health").status_code == 200


class TestErrorShape:
    def test_every_error_has_the_same_shape(self, client: TestClient) -> None:
        for response in (
            client.get("/drones/NOPE"),
            client.get("/missions/NOPE"),
            client.post("/incidents", json={"incident_type": "NONSENSE", "drone_id": "D1"}),
            client.post("/evaluation/run", json={"categories": ["nonsense"]}),
        ):
            body = response.json()
            assert set(body) == {"error", "detail", "request_id"}
            assert body["error"] and body["detail"]

    def test_no_traceback_or_internal_path_reaches_a_client(
        self, client: TestClient
    ) -> None:
        """Section 29."""
        body = client.get("/drones/NOPE").json()
        rendered = str(body)

        for leak in ("Traceback", "/home/", "site-packages", ".py\"", "psycopg"):
            assert leak not in rendered

    def test_an_unexpected_failure_is_a_thin_500(self, settings: Settings) -> None:
        """A bug says nothing useful to a client and everything to the log."""
        runtime = build_runtime(settings, with_database=False, with_knowledge=False)

        def explode(*args, **kwargs):
            raise RuntimeError("database credentials are hunter2 and the path is /srv/secret")

        runtime.sim.get_drone = explode
        app = create_app(settings, runtime=runtime, configure_logging=False)

        with TestClient(app, raise_server_exceptions=False) as c:
            response = c.get("/drones/D1")

        assert response.status_code == 500
        body = response.json()
        assert body["error"] == "internal_error"
        assert "hunter2" not in body["detail"]
        assert "/srv/secret" not in body["detail"]
        assert body["request_id"]

    def test_a_domain_refusal_is_409_not_500(self, client: TestClient) -> None:
        """A simulator that declines is the system working, not a server fault."""
        response = client.post("/missions/M002/recover", json={})

        assert response.status_code == 409


# ---------------------------------------------------------------------------
# 23. Documentation
# ---------------------------------------------------------------------------


class TestDocumentation:
    def test_openapi_is_generated(self, client: TestClient) -> None:
        schema = client.get("/openapi.json").json()

        assert schema["info"]["title"] == "AeroMind"
        assert schema["openapi"].startswith("3.")

    def test_swagger_is_served(self, client: TestClient) -> None:
        assert client.get("/docs").status_code == 200

    def test_every_route_documents_itself(self, client: TestClient) -> None:
        schema = client.get("/openapi.json").json()

        for path, operations in schema["paths"].items():
            for method, operation in operations.items():
                assert operation.get("summary"), f"{method.upper()} {path} has no summary"
                assert operation.get("description"), f"{method.upper()} {path} has no description"

    def test_every_route_declares_a_response_model(self, client: TestClient) -> None:
        schema = client.get("/openapi.json").json()

        for path, operations in schema["paths"].items():
            for method, operation in operations.items():
                ok = operation["responses"].get("200") or operation["responses"].get("201")
                assert ok and "content" in ok, f"{method.upper()} {path} has no response model"

    def test_error_responses_are_documented(self, client: TestClient) -> None:
        schema = client.get("/openapi.json").json()
        drone = schema["paths"]["/drones/{drone_id}"]["get"]

        assert "404" in drone["responses"]

    def test_the_documented_endpoints_are_the_ones_that_exist(
        self, client: TestClient
    ) -> None:
        """Section 31: do not claim an endpoint exists unless it works."""
        paths = set(client.get("/openapi.json").json()["paths"])

        assert paths == {
            "/health",
            "/ready",
            "/drones",
            "/drones/{drone_id}",
            "/missions",
            "/missions/{mission_id}",
            "/missions/{mission_id}/timeline",
            "/missions/{mission_id}/recover",
            "/incidents",
            "/incidents/{incident_id}",
            "/evaluation/scenarios",
            "/evaluation/run",
            "/evaluation/results",
        }


# ---------------------------------------------------------------------------
# 27. Thin routes
# ---------------------------------------------------------------------------


class TestThinRoutes:
    """Section 27, checked against the code rather than promised.

    Parsed with ``ast`` rather than grepped, and that is not fussiness: the
    first version of these tests searched the source text and failed on the
    word "suitability" in a docstring and "execute_actions" in an endpoint
    description. A test that cannot tell prose from code is not checking what
    it says it checks.
    """

    @staticmethod
    def _route_modules():
        import ast
        from pathlib import Path

        routes = Path(__file__).resolve().parents[1] / "app/api/routes"
        for path in sorted(routes.glob("*.py")):
            yield path.name, ast.parse(path.read_text(encoding="utf-8"))

    @staticmethod
    def _called_names(tree) -> set[str]:
        import ast

        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                target = node.func
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, ast.Attribute):
                    names.add(target.attr)
        return names

    def test_no_route_calls_a_domain_mutator(self) -> None:
        forbidden = {
            "assign_mission", "start_mission", "advance_mission", "interrupt_mission",
            "handover_mission", "resume_mission", "complete_mission", "flag_maintenance",
            "clear_maintenance", "drain_battery", "move_drone", "charge_battery",
            "execute_action", "evaluate", "run_incident", "inject_incident",
        }
        for name, tree in self._route_modules():
            called = self._called_names(tree)
            leaked = called & forbidden
            assert not leaked, f"{name} calls domain logic directly: {sorted(leaked)}"

    def test_no_route_compares_domain_numbers(self) -> None:
        """No `if battery > x` in a handler — that decision has an owner."""
        import ast

        for name, tree in self._route_modules():
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    rendered = ast.dump(node)
                    for field in ("battery", "progress", "distance", "suitability"):
                        assert field not in rendered, (
                            f"{name} compares {field} in a route"
                        )

    def test_every_handler_is_short(self) -> None:
        """A thin route is one or two statements. Six is a generous ceiling."""
        import ast

        for name, tree in self._route_modules():
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    body = [s for s in node.body if not isinstance(s, ast.Expr)]
                    assert len(body) <= 6, (
                        f"{name}:{node.name} has {len(body)} statements; "
                        "that is a service, not a route"
                    )

    def test_routes_delegate_to_services(self) -> None:
        for name, tree in self._route_modules():
            if name in ("__init__.py", "health.py"):
                continue   # health answers from the runtime; it delegates nowhere
            source = str(tree and name)
            assert "services." in _source_of(name), f"{name} does not delegate"

    def test_nothing_in_the_api_invokes_a_tool(self) -> None:
        """There is no path from a request to a tool that skips the graph.

        Checked as *calls*, not as imports: ``errors.py`` imports ``ToolError``
        so it can map that exception to a 409, which is the opposite of
        executing something. What would be wrong is calling into the tool
        layer, and nothing does.
        """
        import ast
        from pathlib import Path

        api = Path(__file__).resolve().parents[1] / "app/api"
        forbidden = {"execute_action", "run_tool", "invoke_tool", "dispatch"}

        for path in sorted(api.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            leaked = self._called_names(tree) & forbidden
            assert not leaked, f"{path.name} invokes a tool: {sorted(leaked)}"

    def test_the_api_imports_the_tool_layer_only_for_its_exception(self) -> None:
        import ast
        from pathlib import Path

        api = Path(__file__).resolve().parents[1] / "app/api"
        imported: dict[str, set[str]] = {}

        for path in sorted(api.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("app.tools"):
                    imported.setdefault(path.name, set()).update(a.name for a in node.names)

        assert imported == {"errors.py": {"ToolError"}}, (
            f"the API reaches into the tool layer: {imported}"
        )


def _source_of(name: str) -> str:
    from pathlib import Path

    return (
        Path(__file__).resolve().parents[1] / "app/api/routes" / name
    ).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Database-backed
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestWithDatabase:
    def test_readiness_reports_the_database(self, settings: Settings) -> None:
        with make_client(settings, with_database=True) as c:
            body = c.get("/ready").json()

        database = next(c for c in body["capabilities"] if c["name"] == "database")
        if not database["available"]:
            pytest.skip("PostgreSQL is not reachable")
        assert database["available"] is True

    def test_a_concluded_incident_is_remembered(self, settings: Settings) -> None:
        with make_client(
            settings, setup=lambda sim: flying(sim, progress=40.0), with_database=True
        ) as c:
            if not c.get("/ready").json()["capabilities"][0]["available"]:
                pytest.skip("PostgreSQL is not reachable")

            created = c.post(
                "/incidents",
                json={"incident_type": "GPS_DEGRADED", "drone_id": "D1"},
            ).json()
            body = c.get(f"/incidents/{created['incident_id']}").json()

        assert body["remembered"] is True
        assert body["proposed_action"]
        assert body["safety_verdict"]
