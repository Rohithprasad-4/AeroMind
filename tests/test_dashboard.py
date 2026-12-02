"""Phase 15: the dashboard, tested where it can actually be wrong.

A Streamlit script is mostly layout, and layout tests are brittle and prove
little. What *can* be wrong is the client's handling of a failing API and the
transformations that feed the charts — so those are tested hard, against real
HTTP semantics via ``httpx.MockTransport`` rather than against a patched
function.

Three classes carry the architectural claims:

``TestBoundary`` — the dashboard imports no database, no agent and no graph.
Checked by parsing every module with ``ast``, because "we did not do that" is
worth verifying rather than remembering.

``TestNoInventedData`` — the transforms never fill a gap with a plausible
value. A drone with no coordinates is left off the map; a metric nothing
asserted is reported unmeasured, not perfect; a skipped scenario is never
counted as a pass.

``TestAgainstTheRealApi`` — the client driven against the actual FastAPI app
through ``TestClient``, so the contracts the transforms assume are the
contracts the API really serves. Fixtures that drift from reality are the
main way a test suite like this goes quietly wrong.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from dashboard import charts, transform
from dashboard.api_client import (
    DEFAULT_API_URL,
    ENV_API_URL,
    AeroMindClient,
    ApiMalformedResponse,
    ApiStatusError,
    ApiTimeout,
    ApiUnavailable,
    resolve_base_url,
)

pytestmark = pytest.mark.phase15

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def client_returning(payload: Any, *, status: int = 200) -> AeroMindClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=payload)

    return AeroMindClient("http://api.test", transport=httpx.MockTransport(handler))


def client_raising(exc: Exception) -> AeroMindClient:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return AeroMindClient("http://api.test", transport=httpx.MockTransport(handler))


def recording_client(payload: Any):
    """A client that also records the request it made."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        seen["body"] = json.loads(request.content) if request.content else None
        return httpx.Response(200, json=payload)

    return AeroMindClient("http://api.test", transport=httpx.MockTransport(handler)), seen


DRONES = [
    {
        "drone_id": "D1", "name": "Scout One", "status": "ACTIVE", "battery": 72.5,
        "location": {"latitude": 17.47, "longitude": 78.4, "altitude_m": 0.0},
        "capabilities": ["RGB_CAMERA", "THERMAL_CAMERA"], "is_assignable": False,
        "current_mission": "M001", "home_site_id": "MD-01", "last_seen": None,
        "maintenance_required": False, "maintenance_reason": None,
    },
    {
        "drone_id": "D2", "name": "Scout Two", "status": "AVAILABLE", "battery": 92.0,
        "location": {"latitude": 17.46, "longitude": 78.39, "altitude_m": 0.0},
        "capabilities": ["RGB_CAMERA"], "is_assignable": True,
        "current_mission": None, "home_site_id": "MD-01", "last_seen": None,
        "maintenance_required": False, "maintenance_reason": None,
    },
    {
        "drone_id": "D3", "name": "Scout Three", "status": "MAINTENANCE_REQUIRED",
        "battery": 41.0,
        "location": {"latitude": 17.45, "longitude": 78.41, "altitude_m": 0.0},
        "capabilities": ["LIDAR"], "is_assignable": False, "current_mission": None,
        "home_site_id": "MD-01", "last_seen": None,
        "maintenance_required": True,
        "maintenance_reason": "maintenance inspect recommended: three link losses",
    },
]

MISSIONS = [
    {
        "mission_id": "M001", "name": "Perimeter", "status": "ACTIVE", "priority": "HIGH",
        "assigned_drone": "D1", "progress": 40.0, "remaining_work": 60.0,
        "remaining_minutes": 24.0, "required_capabilities": ["RGB_CAMERA"],
        "deadline": None, "is_overdue": False, "resume_point": None,
        "latest_checkpoint": {"label": "Zone_A", "progress": 40.0, "saved_at": None, "note": ""},
        "checkpoint_count": 1, "previous_drones": [], "created_at": None, "completed_at": None,
    },
    {
        "mission_id": "M002", "name": "Survey", "status": "PENDING", "priority": "NORMAL",
        "assigned_drone": None, "progress": 0.0, "remaining_work": 100.0,
        "remaining_minutes": 60.0, "required_capabilities": ["THERMAL_CAMERA"],
        "deadline": None, "is_overdue": False, "resume_point": None,
        "latest_checkpoint": None, "checkpoint_count": 0, "previous_drones": [],
        "created_at": None, "completed_at": None,
    },
]


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------


class TestConfiguration:
    def test_the_default_is_local(self, monkeypatch) -> None:
        monkeypatch.delenv(ENV_API_URL, raising=False)

        assert resolve_base_url() == DEFAULT_API_URL
        assert AeroMindClient().base_url == "http://localhost:8000"

    def test_the_environment_overrides_the_default(self, monkeypatch) -> None:
        monkeypatch.setenv(ENV_API_URL, "http://aeromind.internal:9000")

        assert AeroMindClient().base_url == "http://aeromind.internal:9000"

    def test_an_explicit_url_overrides_the_environment(self, monkeypatch) -> None:
        monkeypatch.setenv(ENV_API_URL, "http://from-env:9000")

        assert AeroMindClient("http://explicit:7000").base_url == "http://explicit:7000"

    def test_a_trailing_slash_is_dropped(self) -> None:
        assert AeroMindClient("http://api.test/").base_url == "http://api.test"

    def test_no_production_host_is_hard_coded(self) -> None:
        """Section 3. The only default is localhost."""
        for path in DASHBOARD.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            for host in (".com", ".io", ".net", "amazonaws", "azure", "googleapis"):
                for line in source.splitlines():
                    if host in line and "http" in line:
                        assert "localhost" in line or "open-street-map" in line, (
                            f"{path.name} names an external host: {line.strip()}"
                        )


# ---------------------------------------------------------------------------
# 2-5. The endpoints
# ---------------------------------------------------------------------------


class TestEndpoints:
    def test_drones_are_retrieved(self) -> None:
        client, seen = recording_client({"count": 3, "drones": DRONES})

        body = client.get_drones()

        assert seen["method"] == "GET"
        assert seen["path"] == "/drones"
        assert body["count"] == 3

    def test_the_assignable_filter_is_passed_through(self) -> None:
        client, seen = recording_client({"count": 1, "drones": []})

        client.get_drones(assignable_only=True)

        assert seen["params"] == {"assignable_only": "true"}

    def test_one_drone_is_retrieved(self) -> None:
        client, seen = recording_client(DRONES[0])

        client.get_drone("D1")

        assert seen["path"] == "/drones/D1"

    def test_missions_are_retrieved(self) -> None:
        client, seen = recording_client({"count": 2, "missions": MISSIONS})

        body = client.get_missions()

        assert seen["path"] == "/missions"
        assert body["count"] == 2

    def test_a_timeline_is_retrieved(self) -> None:
        client, seen = recording_client({"mission_id": "M001", "count": 0, "events": [], "sources": []})

        client.get_timeline("M001")

        assert seen["path"] == "/missions/M001/timeline"

    def test_an_incident_is_submitted_with_the_right_body(self) -> None:
        client, seen = recording_client({"incident_id": "INC-0001"})

        client.submit_incident(
            incident_type="GPS_DEGRADED", drone_id="D1", details={"fix_quality": 0.1}
        )

        assert seen["method"] == "POST"
        assert seen["path"] == "/incidents"
        assert seen["body"] == {
            "incident_type": "GPS_DEGRADED",
            "drone_id": "D1",
            "details": {"fix_quality": 0.1},
            "execute_actions": True,
        }

    def test_severity_is_omitted_when_not_given(self) -> None:
        """Absent means "let the simulator's thresholds decide"."""
        client, seen = recording_client({})

        client.submit_incident(incident_type="LOW_BATTERY", drone_id="D1")

        assert "severity" not in seen["body"]

    def test_severity_is_sent_when_given(self) -> None:
        client, seen = recording_client({})

        client.submit_incident(
            incident_type="LOW_BATTERY", drone_id="D1", severity="CRITICAL"
        )

        assert seen["body"]["severity"] == "CRITICAL"

    def test_recovery_is_requested_without_naming_a_replacement(self) -> None:
        """The API accepts no replacement, and the client offers no way to send one."""
        client, seen = recording_client({})

        client.recover_mission("M001", incident_type="DRONE_FAILURE")

        assert seen["path"] == "/missions/M001/recover"
        assert "replacement_drone" not in seen["body"]
        assert "drone_id" not in seen["body"]

    def test_an_evaluation_is_requested(self) -> None:
        client, seen = recording_client({"evaluation_run_id": "EVAL-1"})

        client.run_evaluation(categories=["gps"])

        assert seen["path"] == "/evaluation/run"
        assert seen["body"] == {"categories": ["gps"]}

    def test_an_unfiltered_evaluation_sends_an_empty_body(self) -> None:
        client, seen = recording_client({})

        client.run_evaluation()

        assert seen["body"] == {}

    def test_evaluation_results_are_retrieved(self) -> None:
        client, seen = recording_client({"evaluation_run_id": "EVAL-1"})

        client.get_evaluation_results()

        assert seen["path"] == "/evaluation/results"


# ---------------------------------------------------------------------------
# 6-9. Failure
# ---------------------------------------------------------------------------


class TestFailureHandling:
    def test_an_unreachable_api_is_reported_not_raised_raw(self) -> None:
        client = client_raising(httpx.ConnectError("connection refused"))

        with pytest.raises(ApiUnavailable) as caught:
            client.get_drones()

        assert "http://api.test" in caught.value.message
        assert caught.value.detail

    def test_a_timeout_is_its_own_failure(self) -> None:
        client = client_raising(httpx.ReadTimeout("too slow"))

        with pytest.raises(ApiTimeout):
            client.get_drones()

    def test_the_api_error_shape_is_parsed(self) -> None:
        client = client_returning(
            {"error": "drone_not_found", "detail": "No such drone: ZZ", "request_id": "RUN-1"},
            status=404,
        )

        with pytest.raises(ApiStatusError) as caught:
            client.get_drone("ZZ")

        assert caught.value.status_code == 404
        assert caught.value.error == "drone_not_found"
        assert caught.value.detail == "No such drone: ZZ"
        assert caught.value.not_found is True

    def test_a_conflict_is_distinguishable(self) -> None:
        client = client_returning(
            {"error": "mission_not_assigned", "detail": "nothing to recover"}, status=409
        )

        with pytest.raises(ApiStatusError) as caught:
            client.recover_mission("M002")

        assert caught.value.conflict is True
        assert caught.value.not_found is False

    def test_a_validation_failure_is_distinguishable(self) -> None:
        client = client_returning(
            {"error": "validation_error", "detail": "drone_id: field required"}, status=422
        )

        with pytest.raises(ApiStatusError) as caught:
            client.submit_incident(incident_type="X", drone_id="")

        assert caught.value.invalid is True

    def test_a_non_json_error_still_becomes_a_message(self) -> None:
        """A proxy's HTML 502 must not crash the dashboard."""

        def handler(request):
            return httpx.Response(502, text="<html>Bad Gateway</html>")

        client = AeroMindClient("http://api.test", transport=httpx.MockTransport(handler))

        with pytest.raises(ApiStatusError) as caught:
            client.get_drones()

        assert caught.value.status_code == 502
        assert "Bad Gateway" in caught.value.detail

    def test_a_non_json_success_is_malformed(self) -> None:
        def handler(request):
            return httpx.Response(200, text="not json at all")

        client = AeroMindClient("http://api.test", transport=httpx.MockTransport(handler))

        with pytest.raises(ApiMalformedResponse):
            client.get_drones()

    def test_an_empty_body_is_malformed(self) -> None:
        def handler(request):
            return httpx.Response(200, content=b"")

        client = AeroMindClient("http://api.test", transport=httpx.MockTransport(handler))

        with pytest.raises(ApiMalformedResponse):
            client.get_drones()

    def test_is_up_never_raises(self) -> None:
        """The sidebar status light must work when nothing else does."""
        assert client_raising(httpx.ConnectError("no")).is_up() is False
        assert client_returning({"status": "ok"}).is_up() is True


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------


class TestFleetTransforms:
    def test_the_counts_match_the_fleet(self) -> None:
        counts = transform.fleet_counts(DRONES)

        assert counts == {"total": 3, "available": 1, "flying": 1, "maintenance": 1}

    def test_flying_means_in_the_air(self) -> None:
        """ASSIGNED is not flying; an operator means airborne."""
        drones = [
            {"status": "ASSIGNED"}, {"status": "ACTIVE"},
            {"status": "RETURNING"}, {"status": "WARNING"},
        ]

        assert transform.fleet_counts(drones)["flying"] == 3

    def test_the_fleet_table_has_a_row_per_drone(self) -> None:
        table = transform.fleet_table(DRONES)

        assert len(table) == 3
        assert list(table["Drone"]) == ["D1", "D2", "D3"]

    def test_an_empty_fleet_gives_an_empty_table_with_columns(self) -> None:
        table = transform.fleet_table([])

        assert table.empty
        assert "Drone" in table.columns

    def test_a_missing_mission_is_shown_as_missing(self) -> None:
        table = transform.fleet_table(DRONES)

        assert table.loc[table["Drone"] == "D2", "Mission"].iloc[0] == transform.DASH

    def test_maintenance_rows_carry_the_apis_reason(self) -> None:
        rows = transform.maintenance_rows(DRONES)

        assert len(rows) == 1
        assert rows[0]["drone_id"] == "D3"
        assert "three link losses" in rows[0]["reason"]
        assert rows[0]["has_open_recommendation"] is True

    def test_a_grounded_drone_without_a_reason_is_still_reported(self) -> None:
        """Flagged in the simulator but no readable recommendation — say so."""
        rows = transform.maintenance_rows(
            [{"drone_id": "D4", "status": "MAINTENANCE_REQUIRED",
              "maintenance_required": True, "maintenance_reason": None}]
        )

        assert rows[0]["has_open_recommendation"] is False
        assert rows[0]["reason"]


class TestMissionTransforms:
    def test_the_mission_table_has_a_row_per_mission(self) -> None:
        table = transform.mission_table(MISSIONS)

        assert list(table["Mission"]) == ["M001", "M002"]

    def test_a_mission_with_no_checkpoint_shows_a_dash(self) -> None:
        table = transform.mission_table(MISSIONS)

        assert table.loc[table["Mission"] == "M002", "Checkpoint"].iloc[0] == transform.DASH

    def test_timeline_events_are_split_by_whether_they_can_be_plotted(self) -> None:
        frame = transform.timeline_frame(
            [
                {"at": "2026-01-01T08:00:00+00:00", "kind": "mission_created",
                 "summary": "created", "source": "simulator"},
                {"at": None, "kind": "drone_assigned", "summary": "assigned",
                 "source": "simulator"},
            ]
        )

        assert list(frame["plottable"]) == [True, False]
        # pandas holds the absent time as NaT in a datetime column; what matters
        # is that nothing was invented to fill it.
        assert pd.isna(frame["at"].iloc[1])

    def test_an_unparseable_timestamp_is_not_plottable(self) -> None:
        frame = transform.timeline_frame(
            [{"at": "not a date", "kind": "x", "summary": "y", "source": "z"}]
        )

        assert bool(frame["plottable"].iloc[0]) is False


class TestIncidentTransforms:
    RUN = {
        "incident_id": "INC-0001", "run_id": "RUN-abc", "incident_type": "GPS_DEGRADED",
        "severity": "WARNING", "drone_id": "D1", "mission_id": "M001",
        "status": "completed", "awaiting_human": False,
        "perception": {
            "incident_type": "GPS_DEGRADED", "severity": "WARNING",
            "severity_changed": False, "confidence": 0.9,
            "requires_immediate_action": False, "evidence": ["fix quality 0.35"],
            "visual_summary": None, "produced_by": "deterministic",
        },
        "decision": {"action": "PAUSE_MISSION", "confidence": 0.9, "reasoning": "hold",
                     "produced_by": "deterministic", "alternatives_considered": [],
                     "drone_id": "D1", "mission_id": "M001", "location_id": None,
                     "resume_point": None, "requires_human": False},
        "safety": {"verdict": "APPROVED", "reason": "ok", "warnings": [],
                   "failed_checks": [],
                   "checks": [{"name": "mission_exists", "passed": True, "detail": "yes"}]},
        "tool": {"tool_name": "pause_mission", "status": "SUCCEEDED",
                 "arguments": {"mission_id": "M001"}, "error": None},
        "recovery": None,
        "resource_analysis": {
            "considered": 2, "viable": 1, "recommended_drone": "D2",
            "candidates": [
                {"drone_id": "D2", "battery": 92.0, "distance_km": 1.2,
                 "suitability": 0.8, "is_viable": True, "disqualified_because": None},
                {"drone_id": "D3", "battery": 41.0, "distance_km": 2.0,
                 "suitability": 0.0, "is_viable": False,
                 "disqualified_because": "missing capabilities"},
            ],
        },
        "knowledge": [{"doc_id": "gps_failure_sop", "title": "GPS", "source": "gps.md",
                       "section": "loss", "score": 0.4}],
        "precedents": [],
        "errors": [], "nodes": [{"node": "perception_agent", "duration_ms": 0.4, "ok": True}],
        "total_node_ms": 0.4,
    }

    def test_the_headline_reads_the_apis_values(self) -> None:
        headline = transform.incident_headline(self.RUN)

        assert headline["action"] == "PAUSE_MISSION"
        assert headline["verdict"] == "APPROVED"
        assert headline["tool"] == "pause_mission"
        assert headline["recovery_status"] == transform.DASH

    def test_a_run_with_no_tool_shows_a_dash_not_a_guess(self) -> None:
        headline = transform.incident_headline({**self.RUN, "tool": None})

        assert headline["tool"] == transform.DASH
        assert headline["tool_status"] == transform.DASH

    def test_disqualified_candidates_are_kept_with_their_reason(self) -> None:
        table = transform.candidate_table(self.RUN["resource_analysis"])

        assert len(table) == 2
        refused = table[table["Drone"] == "D3"].iloc[0]
        assert bool(refused["Viable"]) is False
        assert refused["Disqualified because"] == "missing capabilities"

    def test_safety_checks_include_the_passes(self) -> None:
        table = transform.safety_check_table(self.RUN["safety"])

        assert list(table["Result"]) == ["PASS"]

    def test_knowledge_is_referenced_never_quoted(self) -> None:
        rows = transform.knowledge_rows(self.RUN)

        assert rows[0]["doc_id"] == "gps_failure_sop"
        assert "text" not in rows[0]
        assert "content" not in rows[0]


class TestVisualAnalysis:
    """Section 17. A skipped VLM is not a failed VLM."""

    def test_no_visual_summary_says_not_performed(self) -> None:
        result = transform.visual_analysis({"perception": {"visual_summary": None}})

        assert result["performed"] is False
        assert result["status"] == "not performed"
        assert result["message"] == "No visual analysis performed for this incident."
        assert "fail" not in result["message"].lower()
        assert "error" not in result["message"].lower()

    def test_a_visual_summary_is_shown(self) -> None:
        result = transform.visual_analysis(
            {"perception": {"visual_summary": "A shape near the fence."}}
        )

        assert result["performed"] is True
        assert result["status"] == "analysed"
        assert result["message"] == "A shape near the fence."

    def test_a_run_with_no_perception_at_all_does_not_crash(self) -> None:
        assert transform.visual_analysis({})["performed"] is False


class TestEvaluationTransforms:
    EVALUATION = {
        "evaluation_run_id": "EVAL-1", "mode": "offline", "total_scenarios": 5,
        "evaluated": 4, "passed": 3, "failed": 1, "skipped": 1,
        "safety_violations": 0, "safety_violation_rate": 0.0,
        "accuracy": {"decision_correct": 0.75, "safety_correct": 1.0},
        "counts": {"decision_correct": [3, 4], "safety_correct": [2, 2]},
        "average_latency_ms": 12.5, "average_recovery_time_ms": None,
        "failed_scenarios": ["battery_03"], "skipped_scenarios": ["memory_01"],
        "started_at": None, "finished_at": None,
        "results": [
            {"scenario_id": "battery_01", "name": "a", "category": "battery",
             "passed": True, "skipped": False, "skip_reason": "",
             "safety_violation": False, "run_id": "RUN-1", "expected_action": "X",
             "observed_action": "X", "failure_reason": "", "latency_ms": 10.0},
            {"scenario_id": "battery_03", "name": "b", "category": "battery",
             "passed": False, "skipped": False, "skip_reason": "",
             "safety_violation": False, "run_id": "RUN-2", "expected_action": "X",
             "observed_action": "Y", "failure_reason": "action mismatch",
             "latency_ms": 11.0},
            {"scenario_id": "gps_01", "name": "c", "category": "gps", "passed": True,
             "skipped": False, "skip_reason": "", "safety_violation": False,
             "run_id": "RUN-3", "expected_action": None, "observed_action": None,
             "failure_reason": "", "latency_ms": 9.0},
            {"scenario_id": "memory_01", "name": "d", "category": "memory",
             "passed": False, "skipped": True, "skip_reason": "needs PostgreSQL",
             "safety_violation": False, "run_id": "", "expected_action": None,
             "observed_action": None, "failure_reason": "", "latency_ms": None},
            {"scenario_id": "safety_01", "name": "e", "category": "safety",
             "passed": True, "skipped": False, "skip_reason": "",
             "safety_violation": False, "run_id": "RUN-4", "expected_action": None,
             "observed_action": None, "failure_reason": "", "latency_ms": 12.0},
        ],
    }

    def test_the_headline_uses_the_apis_numbers(self) -> None:
        headline = transform.evaluation_headline(self.EVALUATION)

        assert headline["passed"] == 3
        assert headline["failed"] == 1
        assert headline["skipped"] == 1
        assert headline["pass_rate"] == pytest.approx(0.75)

    def test_an_empty_run_has_no_pass_rate_rather_than_zero(self) -> None:
        """0% would read as total failure; None reads as nothing measured."""
        headline = transform.evaluation_headline({"evaluated": 0, "passed": 0})

        assert headline["pass_rate"] is None

    def test_metrics_carry_the_counts_behind_the_rate(self) -> None:
        frame = transform.metric_frame(self.EVALUATION)

        decision = frame[frame["metric"] == "decision_correct"].iloc[0]
        assert decision["rate"] == pytest.approx(0.75)
        assert decision["correct"] == 3
        assert decision["asserted"] == 4

    def test_a_metric_nothing_asserted_is_listed_as_unmeasured(self) -> None:
        """Section 15/16: never report an unexercised metric as perfect."""
        unmeasured = transform.unmeasured_metrics(self.EVALUATION)

        assert "Recovery success" in unmeasured
        assert "Decision correctness" not in unmeasured

    def test_a_skipped_scenario_is_neither_passed_nor_failed(self) -> None:
        table = transform.scenario_table(self.EVALUATION)

        skipped = table[table["Scenario"] == "memory_01"].iloc[0]
        assert skipped["Result"] == "SKIPPED"
        assert skipped["Why"] == "needs PostgreSQL"

    def test_categories_are_counted_separately(self) -> None:
        frame = transform.category_frame(self.EVALUATION)

        battery = frame[frame["category"] == "battery"].iloc[0]
        assert battery["passed"] == 1
        assert battery["failed"] == 1
        memory = frame[frame["category"] == "memory"].iloc[0]
        assert memory["skipped"] == 1

    def test_no_violations_gives_an_empty_list(self) -> None:
        assert transform.safety_violations(self.EVALUATION) == []

    def test_a_violation_is_named_not_just_counted(self) -> None:
        """Section 16: never hide a safety failure behind a percentage."""
        evaluation = {
            **self.EVALUATION,
            "safety_violations": 1,
            "results": [
                {**self.EVALUATION["results"][1], "safety_violation": True,
                 "failure_reason": "SAFETY VIOLATION: tool executed"}
            ],
        }

        violations = transform.safety_violations(evaluation)

        assert len(violations) == 1
        assert violations[0]["scenario_id"] == "battery_03"
        assert "SAFETY VIOLATION" in violations[0]["reason"]


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


class TestCharts:
    def test_every_chart_builds_from_real_shapes(self) -> None:
        assert charts.battery_chart(transform.battery_frame(DRONES)).data
        assert charts.mission_progress_chart(
            transform.mission_progress_frame(MISSIONS)
        ).data
        assert charts.metric_chart(
            transform.metric_frame(TestEvaluationTransforms.EVALUATION)
        ).data
        assert charts.category_chart(
            transform.category_frame(TestEvaluationTransforms.EVALUATION)
        ).data

    def test_an_empty_chart_says_so_instead_of_drawing_nothing(self) -> None:
        figure = charts.battery_chart(transform.battery_frame([]))

        assert figure.layout.annotations
        assert "No drones" in figure.layout.annotations[0].text

    def test_the_battery_chart_marks_the_reserve(self) -> None:
        figure = charts.battery_chart(transform.battery_frame(DRONES))

        assert any("reserve" in str(shape) for shape in figure.layout.shapes) or any(
            "reserve" in str(a.text) for a in figure.layout.annotations
        )

    def test_the_map_is_none_without_coordinates(self) -> None:
        """Section 25: no map rather than an invented one."""
        without = [{"drone_id": "D1", "location": {}, "status": "ACTIVE"}]

        assert charts.fleet_map(transform.location_frame(without)) is None

    def test_the_map_is_built_when_coordinates_exist(self) -> None:
        figure = charts.fleet_map(transform.location_frame(DRONES))

        assert figure is not None
        assert figure.data

    def test_the_timeline_plots_only_timestamped_events(self) -> None:
        frame = transform.timeline_frame(
            [
                {"at": "2026-01-01T08:00:00+00:00", "kind": "a", "summary": "s",
                 "source": "simulator"},
                {"at": None, "kind": "b", "summary": "t", "source": "simulator"},
            ]
        )

        figure = charts.timeline_chart(frame)
        plotted = sum(len(trace.x) for trace in figure.data)
        assert plotted == 1

    def test_a_timeline_with_no_times_says_so(self) -> None:
        frame = transform.timeline_frame(
            [{"at": None, "kind": "a", "summary": "s", "source": "simulator"}]
        )

        figure = charts.timeline_chart(frame)

        assert figure.layout.annotations
        assert "No timestamped" in figure.layout.annotations[0].text

    def test_skipped_scenarios_have_their_own_colour(self) -> None:
        headline = transform.evaluation_headline(TestEvaluationTransforms.EVALUATION)
        figure = charts.outcome_chart(headline)

        names = {trace.name for trace in figure.data}
        assert names == {"Passed", "Failed", "Skipped"}


# ---------------------------------------------------------------------------
# 10-11. The boundary
# ---------------------------------------------------------------------------


class TestBoundary:
    """Sections 26 and 27, checked by parsing rather than by promising."""

    @staticmethod
    def _imports(path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module)
        return modules

    def test_the_dashboard_never_imports_the_database(self) -> None:
        for path in DASHBOARD.rglob("*.py"):
            for module in self._imports(path):
                assert not module.startswith("sqlalchemy"), f"{path.name}: {module}"
                assert not module.startswith("psycopg"), f"{path.name}: {module}"
                assert not module.startswith("app.memory"), f"{path.name}: {module}"
                assert "alembic" not in module, f"{path.name}: {module}"

    def test_the_dashboard_never_imports_an_agent(self) -> None:
        for path in DASHBOARD.rglob("*.py"):
            for module in self._imports(path):
                assert not module.startswith("app.agents"), f"{path.name}: {module}"

    def test_the_dashboard_never_imports_the_graph_or_the_simulator(self) -> None:
        for path in DASHBOARD.rglob("*.py"):
            for module in self._imports(path):
                for forbidden in (
                    "app.graph", "app.simulator", "app.safety", "app.tools",
                    "app.rag", "app.vision", "app.maintenance", "app.recovery",
                    "langgraph", "langchain",
                ):
                    assert not module.startswith(forbidden), f"{path.name}: {module}"

    def test_the_dashboard_imports_nothing_from_the_application_at_all(self) -> None:
        """The strongest form: the only shared vocabulary is HTTP and JSON."""
        for path in DASHBOARD.rglob("*.py"):
            for module in self._imports(path):
                assert not module.startswith("app."), f"{path.name} imports {module}"
                assert module != "app", f"{path.name} imports the application"

    def test_only_the_api_client_speaks_http(self) -> None:
        """Every view goes through the client; none opens its own connection."""
        for path in DASHBOARD.rglob("*.py"):
            if path.name == "api_client.py":
                continue
            modules = self._imports(path)
            assert "httpx" not in modules, f"{path.name} makes its own requests"
            assert "requests" not in modules, f"{path.name} makes its own requests"
            assert "urllib.request" not in modules


class TestNoInventedData:
    """The dashboard shows what the API said, and marks what it did not."""

    def test_a_drone_without_coordinates_is_left_off_the_map(self) -> None:
        frame = transform.location_frame(
            [
                {"drone_id": "D1", "location": {"latitude": 1.0, "longitude": 2.0},
                 "status": "ACTIVE", "battery": 50},
                {"drone_id": "D2", "location": {}, "status": "ACTIVE", "battery": 50},
                {"drone_id": "D3", "location": {"latitude": None, "longitude": 2.0},
                 "status": "ACTIVE", "battery": 50},
            ]
        )

        assert list(frame["drone_id"]) == ["D1"]

    def test_a_missing_value_becomes_a_dash_not_a_zero(self) -> None:
        table = transform.mission_table(
            [{"mission_id": "M9", "status": "PENDING", "priority": "LOW",
              "assigned_drone": None, "progress": 0.0, "latest_checkpoint": None,
              "is_overdue": False}]
        )

        assert table["Drone"].iloc[0] == transform.DASH
        assert table["Checkpoint"].iloc[0] == transform.DASH

    def test_no_benchmark_number_is_written_into_the_dashboard(self) -> None:
        """Section 15: nothing hard-coded that looks like a measurement."""
        for path in DASHBOARD.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            for invented in ("100% safe", "98%", "95% accurate", "99.9"):
                assert invented not in source, f"{path.name} hard-codes {invented}"

    def test_the_dashboard_offers_no_approval_control(self) -> None:
        """Section 13: no fake button that would bypass the HITL mechanism."""
        for path in DASHBOARD.rglob("*.py"):
            source = path.read_text(encoding="utf-8").lower()
            for control in ('button("approve', "button('approve", 'button("reject'):
                assert control not in source, f"{path.name} offers a fake approval"

    def test_the_client_has_no_approval_method(self) -> None:
        assert not hasattr(AeroMindClient, "approve")
        assert not hasattr(AeroMindClient, "resume")
        assert not hasattr(AeroMindClient, "approve_incident")


# ---------------------------------------------------------------------------
# The documented command
# ---------------------------------------------------------------------------


class TestTheDocumentedCommandWorks:
    """``streamlit run dashboard/app.py`` — section 30, as a regression test.

    Streamlit's ``_fix_sys_path`` puts the *script's* directory on ``sys.path``
    — ``dashboard/``, not the repository root — and a console script does not
    add the working directory. So the app's absolute imports resolve only
    because :mod:`dashboard.app` puts the root on the path itself. Without that
    the documented command dies with ``ModuleNotFoundError`` before rendering
    anything, which is invisible to every other test here: they import the
    package normally, from a root that is already importable.
    """

    def test_the_app_imports_with_only_its_own_directory_on_the_path(self) -> None:
        import subprocess
        import sys as _sys

        root = DASHBOARD.parent
        # Reproduce what `streamlit run` leaves behind: the script's directory
        # on the path, the repository root absent, and the working directory
        # somewhere else entirely.
        probe = (
            "import runpy, sys; "
            f"sys.path = [{str(DASHBOARD)!r}] + "
            f"[p for p in sys.path if p not in ('', {str(root)!r})]; "
            f"runpy.run_path({str(DASHBOARD / 'app.py')!r}, run_name='probe'); "
            "print('imported')"
        )
        result = subprocess.run(
            [_sys.executable, "-c", probe],
            capture_output=True, text=True, cwd="/", timeout=180,
        )

        assert "imported" in result.stdout, (
            "`streamlit run dashboard/app.py` would fail before rendering:\n"
            + result.stderr[-2000:]
        )


# ---------------------------------------------------------------------------
# Against the real API
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestAgainstTheRealApi:
    """The contracts the transforms assume are the ones the API serves.

    Driven through FastAPI's ``TestClient`` rather than a running server, but
    against the real application — so a field renamed in Phase 14 breaks these
    rather than silently breaking the dashboard.
    """

    @pytest.fixture
    def live(self, settings):
        from fastapi.testclient import TestClient

        from app.api.main import create_app
        from app.api.runtime import build_runtime

        runtime = build_runtime(settings, with_database=False, with_knowledge=False)
        runtime.sim.assign_mission("M001", "D1")
        runtime.sim.start_mission("M001")
        runtime.sim.advance_mission("M001", 40.0)

        app = create_app(settings, runtime=runtime, configure_logging=False)
        with TestClient(app) as http:
            yield AeroMindClient(
                "http://testserver",
                transport=httpx.MockTransport(
                    lambda request: http.request(
                        request.method,
                        str(request.url),
                        content=request.content,
                        headers=dict(request.headers),
                    )
                ),
            )

    def test_the_fleet_transforms_accept_the_real_response(self, live) -> None:
        drones = live.get_drones()["drones"]

        assert transform.fleet_counts(drones)["total"] == 5
        assert len(transform.fleet_table(drones)) == 5
        assert not transform.location_frame(drones).empty
        assert charts.fleet_map(transform.location_frame(drones)) is not None

    def test_the_mission_transforms_accept_the_real_response(self, live) -> None:
        missions = live.get_missions()["missions"]

        assert len(transform.mission_table(missions)) == 3
        assert charts.mission_progress_chart(
            transform.mission_progress_frame(missions)
        ).data

    def test_the_timeline_transform_accepts_the_real_response(self, live) -> None:
        events = live.get_timeline("M001")["events"]

        frame = transform.timeline_frame(events)
        assert not frame.empty
        assert "plottable" in frame.columns

    def test_an_incident_run_projects_end_to_end(self, live) -> None:
        run = live.submit_incident(
            incident_type="GPS_DEGRADED", drone_id="D1", details={"fix_quality": 0.35}
        )

        headline = transform.incident_headline(run)
        assert headline["action"]
        assert headline["verdict"] in ("APPROVED", "REJECTED", "HUMAN_REQUIRED")
        assert not transform.safety_check_table(run["safety"]).empty
        assert transform.visual_analysis(run)["performed"] is False

    def test_a_missing_drone_raises_the_status_error(self, live) -> None:
        with pytest.raises(ApiStatusError) as caught:
            live.get_drone("NOPE")

        assert caught.value.not_found

    def test_no_evaluation_yet_is_a_404(self, live) -> None:
        with pytest.raises(ApiStatusError) as caught:
            live.get_evaluation_results()

        assert caught.value.not_found

    def test_an_evaluation_run_projects_end_to_end(self, live) -> None:
        evaluation = live.run_evaluation(categories=["gps"])

        headline = transform.evaluation_headline(evaluation)
        assert headline["evaluated"] >= 1
        assert headline["run_id"].startswith("EVAL-")
        assert not transform.metric_frame(evaluation).empty
        assert charts.outcome_chart(headline).data
        # Whatever the result, the rates on screen are the ones measured.
        frame = transform.metric_frame(evaluation)
        for _, row in frame.iterrows():
            assert row["rate"] == pytest.approx(row["correct"] / row["asserted"])
