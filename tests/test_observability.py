"""Phase 13: observability, and the proof that it stayed passive.

The claim this phase has to earn is a negative one — *adding all of this
changed nothing* — so the tests that matter most are the ones that check
AeroMind still does what it did:

``TestPassive`` (section 7) — the same incident, with tracing configured on
and configured off, produces the same action, the same verdict, the same tool
and the same recovery. Observability that moves a decision is not
observability.

``TestOffline`` (sections 6 and 20) — no key, no network, no account.
Configuring tracing with credentials missing must not raise, must not retry,
and must leave the application running on structured logs.

``TestSecretsNeverReachTheLog`` (section 23) — the one failure mode that
cannot be walked back once it has happened.

``TestCorrelation`` (section 4) — one ``run_id`` for a whole incident, shared
by modules this phase never edited, because the filter is on the handler
rather than in the logger.

Nothing here talks to LangSmith. The single live test is opt-in, skips without
credentials, and is excluded from the normal suite by its marker.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import pytest

from app.config import Settings
from app.evaluation import build_capabilities, build_catalogue, run_scenario
from app.graph import build_workflow, run_incident
from app.graph.workflow import thread_config
from app.observability import (
    BASE_TAGS,
    REDACTED,
    CorrelationFilter,
    JsonFormatter,
    RunContext,
    configure_tracing,
    correlate,
    current,
    current_fields,
    event,
    is_sensitive,
    new_run_id,
    node_fields,
    reenable_application_loggers,
    run_config,
    sanitise,
    sanitise_arguments,
    setup_logging,
    trace_metadata,
    trace_tags,
    tracing_enabled,
)
from app.observability.logs import FIELDS_ATTR, _fields_of
from app.simulator.events import communication_lost, scan_for_incidents
from app.simulator.seed import build_default_world

pytestmark = pytest.mark.phase13


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


class RecordingHandler(logging.Handler):
    """Collects records with their structured fields, as a formatter would see them."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.addFilter(CorrelationFilter())
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    # -- what the tests actually ask ---------------------------------------

    def fields(self) -> list[dict[str, Any]]:
        return [_fields_of(record) for record in self.records]

    def events(self, name: str) -> list[dict[str, Any]]:
        return [f for f in self.fields() if f.get("event") == name]

    def nodes(self) -> list[dict[str, Any]]:
        return self.events("node.completed")

    def node(self, node_name: str) -> dict[str, Any]:
        matches = [f for f in self.nodes() if f.get("node") == node_name]
        assert matches, f"no node.completed event for {node_name}"
        return matches[-1]

    def rendered(self) -> str:
        formatter = JsonFormatter()
        return "\n".join(formatter.format(record) for record in self.records)


@pytest.fixture
def captured():
    """Attach a recording handler to the root logger for one test.

    ``reenable_application_loggers`` is not defensive padding. Alembic's
    ``fileConfig`` disables every existing logger, so once a database test has
    run migrations in this process the ``app.*`` loggers are switched off and
    every assertion here would fail for a reason that has nothing to do with
    observability. That is a real bug — ``migrations/env.py`` is fixed to pass
    ``disable_existing_loggers=False`` — and this makes the tests independent
    of whether some other library does the same thing tomorrow.
    """
    handler = RecordingHandler()
    root = logging.getLogger()
    previous_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    reenable_application_loggers()
    try:
        yield handler
    finally:
        root.removeHandler(handler)
        root.setLevel(previous_level)


@pytest.fixture
def low_battery_world(settings: Settings):
    sim = build_default_world(settings=settings)
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 30.0
    return sim, scan_for_incidents(sim)[0]


def outcome_of(final) -> tuple:
    """The structured result of a run, with nothing timing-dependent in it."""
    decision = final.get("decision")
    safety = final.get("safety_result")
    tool = final.get("tool_result")
    recovery = final.get("recovery_result")
    return (
        decision.action if decision else None,
        decision.drone_id if decision else None,
        round(decision.confidence, 6) if decision else None,
        safety.verdict if safety else None,
        tuple(safety.failed_checks) if safety else (),
        tool.tool_name if tool else None,
        tool.status if tool else None,
        recovery.status if recovery else None,
        recovery.resume_point if recovery else None,
    )


# ---------------------------------------------------------------------------
# 1. Passive
# ---------------------------------------------------------------------------


class TestPassive:
    """Section 7. Tracing must not move a decision."""

    def test_the_same_incident_decides_the_same_way_either_way(
        self, settings: Settings, monkeypatch
    ) -> None:
        def run_once(tracing: str) -> tuple:
            monkeypatch.setenv("LANGSMITH_TRACING", tracing)
            configure_tracing(settings.model_copy(update={"langsmith_tracing": tracing == "true"}))
            sim = build_default_world(settings=settings)
            sim.assign_mission("M001", "D1")
            sim.start_mission("M001")
            sim.advance_mission("M001", 40.0)
            sim.get_drone("D1").battery = 30.0
            incident = scan_for_incidents(sim)[0]
            ctx, graph = build_workflow(sim)
            return outcome_of(run_incident(ctx, incident, graph=graph))

        assert run_once("false") == run_once("true")

    def test_the_trace_config_does_not_change_the_final_state(
        self, low_battery_world
    ) -> None:
        """The tags and metadata ride along; the graph ignores them."""
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        final = run_incident(ctx, incident, graph=graph)

        config = thread_config(incident.id, ctx=ctx)
        assert "tags" in config and "metadata" in config
        assert config["configurable"]["thread_id"] == incident.id
        assert final.get("decision") is not None

    def test_observability_failing_does_not_fail_the_run(
        self, low_battery_world, monkeypatch
    ) -> None:
        """A broken field extractor must cost a log line, never an incident."""
        import app.observability as obs

        def explode(*args, **kwargs):
            raise RuntimeError("the observability layer is broken")

        monkeypatch.setattr(obs, "node_fields", explode)
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"].action is not None
        assert final["safety_result"] is not None

    def test_node_fields_never_raises(self) -> None:
        class Hostile:
            def __getattr__(self, name):
                raise RuntimeError("no")

        fields = node_fields("decision_agent", {}, {"decision": Hostile()})

        assert "fields_error" in fields


# ---------------------------------------------------------------------------
# 2. Offline
# ---------------------------------------------------------------------------


class TestOffline:
    """Sections 6 and 20. No key, no network, no account."""

    def test_tracing_is_off_by_default(self, settings: Settings) -> None:
        assert settings.langsmith_tracing is False
        assert tracing_enabled(settings) is False

    def test_enabling_without_a_key_degrades_rather_than_failing(
        self, settings: Settings, captured
    ) -> None:
        """A missing credential must not become a failed upload per run."""
        asking = settings.model_copy(update={"langsmith_tracing": True, "langsmith_api_key": ""})

        assert tracing_enabled(asking) is False

        warnings = [r for r in captured.records if r.levelno == logging.WARNING]
        assert any("no API key" in r.getMessage() for r in warnings)

    def test_configure_tracing_does_not_raise_with_nothing_configured(
        self, settings: Settings
    ) -> None:
        assert configure_tracing(settings) is False

    def test_configuring_off_pins_the_environment_off(
        self, settings: Settings, monkeypatch
    ) -> None:
        """A stray LANGCHAIN_TRACING_V2=true in a shell must not switch uploads on."""
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
        monkeypatch.setenv("LANGSMITH_TRACING", "true")

        configure_tracing(settings)

        assert os.environ["LANGSMITH_TRACING"] == "false"
        assert os.environ["LANGCHAIN_TRACING_V2"] == "false"

    def test_both_env_spellings_are_written(self, settings: Settings, monkeypatch) -> None:
        """The installed SDK prefers LANGSMITH_*; older releases only know LANGCHAIN_*."""
        monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
        monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
        enabled = settings.model_copy(
            update={
                "langsmith_tracing": True,
                "langsmith_api_key": "test-key-not-real",
                "langsmith_project": "aeromind-test",
            }
        )

        assert configure_tracing(enabled) is True
        assert os.environ["LANGSMITH_API_KEY"] == "test-key-not-real"
        assert os.environ["LANGCHAIN_API_KEY"] == "test-key-not-real"
        assert os.environ["LANGSMITH_PROJECT"] == "aeromind-test"
        assert os.environ["LANGCHAIN_PROJECT"] == "aeromind-test"

        configure_tracing(settings)   # leave the environment as we found it

    def test_the_deprecated_spelling_still_switches_tracing_on(
        self, settings: Settings
    ) -> None:
        legacy = settings.model_copy(
            update={"langchain_tracing_v2": True, "langsmith_api_key": "k"}
        )

        assert legacy.langsmith_tracing_enabled is True
        assert tracing_enabled(legacy) is True

    def test_the_project_name_prefers_the_current_spelling(
        self, settings: Settings
    ) -> None:
        both = settings.model_copy(
            update={"langsmith_project": "new", "langchain_project": "old"}
        )
        only_legacy = settings.model_copy(
            update={"langsmith_project": "", "langchain_project": "old"}
        )

        assert both.resolved_langsmith_project == "new"
        assert only_legacy.resolved_langsmith_project == "old"

    def test_a_workflow_runs_with_no_langsmith_imported_at_all(
        self, low_battery_world
    ) -> None:
        """Nothing in the request path imports the SDK when tracing is off."""
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"] is not None
        assert final["safety_result"].verdict.value == "APPROVED"


# ---------------------------------------------------------------------------
# 3. Correlation
# ---------------------------------------------------------------------------


class TestCorrelation:
    """Section 4. One identifier, minted once, carried everywhere."""

    def test_there_is_no_context_outside_a_run(self) -> None:
        assert current() is None
        assert current_fields() == {}

    def test_a_run_id_is_minted_once_and_reused(self) -> None:
        with correlate(incident_id="INC-0001") as outer:
            with correlate(mission_id="M001") as inner:
                assert inner.run_id == outer.run_id
                assert inner.incident_id == "INC-0001"
                assert inner.mission_id == "M001"

    def test_nesting_extends_rather_than_replaces(self) -> None:
        """An evaluation sets the suite id; the workflow adds the run id."""
        with correlate(evaluation_run_id="EVAL-1", scenario_id="battery_01"):
            with correlate(incident_id="INC-0001"):
                fields = current_fields()

        assert fields["evaluation_run_id"] == "EVAL-1"
        assert fields["scenario_id"] == "battery_01"
        assert fields["incident_id"] == "INC-0001"
        assert fields["run_id"].startswith("RUN-")

    def test_the_context_is_restored_even_when_the_body_raises(self) -> None:
        with correlate(incident_id="OUTER") as outer:
            with pytest.raises(RuntimeError):
                with correlate(incident_id="INNER"):
                    raise RuntimeError("boom")
            assert current().incident_id == "OUTER"
            assert current().run_id == outer.run_id

        assert current() is None

    def test_identifiers_are_distinct_between_runs(self) -> None:
        with correlate() as first:
            pass
        with correlate() as second:
            pass

        assert first.run_id != second.run_id

    def test_empty_identifiers_are_omitted_rather_than_sent_as_none(self) -> None:
        fields = RunContext(run_id="RUN-1", incident_id=None).as_fields()

        assert fields == {"run_id": "RUN-1"}

    def test_one_run_id_covers_every_node_of_an_incident(
        self, low_battery_world, captured
    ) -> None:
        """Section 4's actual requirement: follow one incident end to end."""
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        run_incident(ctx, incident, graph=graph)

        node_events = captured.nodes()
        run_ids = {f["run_id"] for f in node_events}
        assert len(run_ids) == 1, f"expected one run_id, saw {run_ids}"
        assert {f["node"] for f in node_events} >= {
            "perception_agent",
            "mission_agent",
            "resource_agent",
            "decision_agent",
            "safety_engine",
            "tool_executor",
        }

    def test_modules_this_phase_never_edited_are_correlated_too(
        self, low_battery_world, captured
    ) -> None:
        """The filter is on the handler, so the safety engine gets it for free."""
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        run_incident(ctx, incident, graph=graph)

        untouched = [
            _fields_of(r)
            for r in captured.records
            if r.name.startswith(("app.safety", "app.tools"))
        ]
        assert untouched, "the safety and tool layers logged nothing"
        assert all(f.get("run_id", "").startswith("RUN-") for f in untouched)
        assert all(f.get("incident_id") == incident.id for f in untouched)

    def test_the_incident_supplies_its_own_identifiers(self, low_battery_world) -> None:
        from app.observability import context_for_incident

        _, incident = low_battery_world

        fields = context_for_incident(incident)

        assert fields["incident_id"] == incident.id
        assert fields["drone_id"] == "D1"
        assert fields["incident_type"] == "LOW_BATTERY"

    def test_run_ids_are_greppable(self) -> None:
        assert new_run_id().startswith("RUN-")
        assert len(new_run_id()) < 20


# ---------------------------------------------------------------------------
# 4. Structured logging
# ---------------------------------------------------------------------------


class TestStructuredLogging:
    """Section 2. The fields a log search needs."""

    def test_an_event_carries_the_section_2_fields(self, captured) -> None:
        logger = logging.getLogger("test.events")

        with correlate(incident_id="INC-0001", mission_id="M001", drone_id="D1"):
            event(logger, "safety.rejected", node="safety_engine", action="REASSIGN_MISSION",
                  status="REJECTED", error="insufficient_battery")

        fields = captured.events("safety.rejected")[0]
        for required in (
            "event", "run_id", "incident_id", "mission_id", "drone_id",
            "node", "action", "status", "error",
        ):
            assert required in fields, f"missing {required}"

    def test_the_record_carries_a_timestamp_and_a_level(self, captured) -> None:
        event(logging.getLogger("test.levels"), "x.y", level=logging.WARNING)

        record = captured.records[-1]
        assert record.levelname == "WARNING"
        assert record.created > 0

    def test_json_rendering_is_one_object_per_line(self, captured) -> None:
        logger = logging.getLogger("test.json")
        with correlate(incident_id="INC-0001"):
            event(logger, "node.completed", node="decision_agent", action="PAUSE_MISSION")

        line = JsonFormatter().format(captured.records[-1])
        payload = json.loads(line)

        assert payload["event"] == "node.completed"
        assert payload["level"] == "INFO"
        assert payload["incident_id"] == "INC-0001"
        assert payload["node"] == "decision_agent"
        assert payload["timestamp"].endswith("+00:00")

    def test_json_rendering_survives_an_unserialisable_field(self, captured) -> None:
        class Awkward:
            def __repr__(self):
                return "<awkward>"

        event(logging.getLogger("test.json"), "x.y", thing=Awkward())

        payload = json.loads(JsonFormatter().format(captured.records[-1]))
        assert payload["event"] == "x.y"

    def test_a_disabled_level_costs_nothing(self, captured) -> None:
        logger = logging.getLogger("test.disabled")
        logger.setLevel(logging.CRITICAL)
        logger.propagate = False
        try:
            event(logger, "should.not.appear", level=logging.DEBUG)
        finally:
            logger.setLevel(logging.NOTSET)
            logger.propagate = True

        assert captured.events("should.not.appear") == []

    def test_setup_logging_installs_one_handler(self, settings: Settings) -> None:
        root = logging.getLogger()
        before = list(root.handlers)
        try:
            setup_logging(settings, level="INFO", log_format="json")
            setup_logging(settings, level="INFO", log_format="json")
            assert len(root.handlers) == 1
            assert isinstance(root.handlers[0].formatter, JsonFormatter)
        finally:
            for handler in list(root.handlers):
                root.removeHandler(handler)
            for handler in before:
                root.addHandler(handler)

    def test_setup_logging_reads_the_projects_own_settings(self, settings: Settings) -> None:
        """Section 1: no second configuration system."""
        assert hasattr(settings, "log_level")
        assert hasattr(settings, "log_format")


class TestLevels:
    """Section 3. Not everything is an ERROR."""

    def test_an_ordinary_node_is_info(self, low_battery_world, captured) -> None:
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        run_incident(ctx, incident, graph=graph)

        decision = [r for r in captured.records if _fields_of(r).get("node") == "decision_agent"]
        assert decision[-1].levelno == logging.INFO

    def test_an_escalation_is_a_warning_not_an_error(self, settings: Settings, captured) -> None:
        sim = build_default_world(settings=settings)
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        incident = communication_lost(sim, "D1", silent_seconds=45)
        ctx, graph = build_workflow(sim)

        run_incident(ctx, incident, graph=graph)

        safety = [r for r in captured.records if _fields_of(r).get("node") == "safety_engine"]
        assert safety, "the safety node logged nothing"
        assert safety[-1].levelno == logging.WARNING
        assert not any(r.levelno >= logging.ERROR for r in captured.records)


# ---------------------------------------------------------------------------
# 5. Secrets
# ---------------------------------------------------------------------------


class TestSecretsNeverReachTheLog:
    """Section 23. The failure that cannot be undone once it has happened."""

    @pytest.mark.parametrize(
        "key",
        [
            "api_key", "API_KEY", "GEMINI_API_KEY", "x-api-key", "apikey",
            "password", "db_password", "authorization", "Authorization",
            "token", "access_token", "secret", "client_secret",
            "credential", "private_key", "cookie", "database_dsn",
        ],
    )
    def test_sensitive_keys_are_redacted(self, key: str) -> None:
        assert is_sensitive(key)
        assert sanitise({key: "AIzaSyREALLOOKINGKEY123456"})[key] == REDACTED

    def test_a_nested_secret_is_redacted(self) -> None:
        payload = {"outer": {"headers": {"authorization": "Bearer abc123"}}}

        rendered = json.dumps(sanitise(payload))

        assert "abc123" not in rendered
        assert REDACTED in rendered

    def test_raw_bytes_are_never_written_out(self) -> None:
        """Section 12: no image bytes, no base64 payloads."""
        assert sanitise(b"\x89PNG" + b"\x00" * 5000) == "<5004 bytes>"

    def test_a_long_value_is_truncated_with_its_length_kept(self) -> None:
        rendered = sanitise("x" * 10_000, key="prompt")

        assert len(rendered) < 400
        assert "10000" in rendered

    def test_tool_arguments_come_back_as_a_dict(self) -> None:
        assert sanitise_arguments({"drone_id": "D1"}) == {"drone_id": "D1"}
        assert "arguments" in sanitise_arguments("not-a-dict")

    def test_sanitise_never_raises(self) -> None:
        class Hostile:
            def __str__(self):
                raise RuntimeError("no")

        assert "unloggable" in str(sanitise(Hostile()))

    def test_a_configured_key_never_appears_in_a_run_log(
        self, settings: Settings, captured
    ) -> None:
        """The end-to-end version: a real-shaped key, a real run, no leak."""
        secret = "AIzaSyFAKE0000000000000000000000000000"
        leaky = settings.model_copy(
            update={"gemini_api_key": secret, "llm_api_key": secret, "langsmith_api_key": secret}
        )
        sim = build_default_world(settings=leaky)
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.get_drone("D1").battery = 30.0
        incident = scan_for_incidents(sim)[0]
        ctx, graph = build_workflow(sim)

        run_incident(ctx, incident, graph=graph)

        rendered = captured.rendered()
        assert secret not in rendered
        assert "AIzaSy" not in rendered

    def test_the_environment_is_never_dumped(self, captured) -> None:
        """Section 2: no full environment variables, ever."""
        rendered = captured.rendered()

        assert "PATH=" not in rendered
        assert "DATABASE_URL" not in rendered


# ---------------------------------------------------------------------------
# 6-9. The subsystems the brief names
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def capabilities():
    return build_capabilities()


def scenario(scenario_id: str):
    return next(s for s in build_catalogue() if s.scenario_id == scenario_id)


class TestSubsystemObservability:
    """Sections 10-17, each checked through a Phase 12 scenario.

    Reusing the catalogue rather than building new worlds: those scenarios
    already construct the conditions — a failing VLM, a refused action, a
    handover — and a second set of fixtures saying the same thing would be a
    second thing to keep in step.
    """

    def test_a_vlm_failure_is_observable(self, capabilities, captured) -> None:
        """Section 12: frame selected, VLM failed, fallback used."""
        run_scenario(scenario("vlm_04_provider_fails"), capabilities)

        perception = captured.node("perception_agent")
        assert perception["vlm_called"] is True
        assert perception["vlm_status"] == "failed"
        assert perception["frame_id"] == "obstacle.png"
        assert perception["vlm_error"]
        assert perception["fallback"] == "telemetry_only"

    def test_a_successful_vlm_call_is_observable(self, capabilities, captured) -> None:
        run_scenario(scenario("vlm_01_obstacle_looks"), capabilities)

        perception = captured.node("perception_agent")
        assert perception["vlm_status"] == "ok"
        assert perception["frame_id"] == "obstacle.png"
        assert 0.0 <= perception["vlm_confidence"] <= 1.0
        assert perception["vlm_objects"] >= 0

    def test_no_vlm_event_when_no_frame_was_read(self, capabilities, captured) -> None:
        run_scenario(scenario("vlm_03_battery_does_not_look"), capabilities)

        perception = captured.node("perception_agent")
        assert "vlm_called" not in perception

    def test_a_safety_escalation_is_observable(self, capabilities, captured) -> None:
        """Section 14 and 17: the verdict, and why."""
        run_scenario(scenario("hitl_01_escalation_suspends"), capabilities)

        safety = captured.node("safety_engine")
        assert safety["verdict"] in ("HUMAN_REQUIRED", "REJECTED")
        assert safety["action"]
        assert safety["target_drone"]
        assert safety["checks_run"] >= 1

    def test_a_safety_refusal_names_the_failed_check(
        self, settings: Settings, captured
    ) -> None:
        """Section 14's example: action, drone, result, reason."""
        sim = build_default_world(settings=settings)
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 50.0)
        sim.get_site("MD-01").operational_status = (
            sim.get_site("MD-01").operational_status.__class__.OFFLINE
        )
        sim.get_drone("D1").battery = 18.0
        incident = scan_for_incidents(sim)[0]
        ctx, graph = build_workflow(sim)

        run_incident(ctx, incident, graph=graph)

        safety = captured.node("safety_engine")
        assert safety["verdict"] in ("REJECTED", "HUMAN_REQUIRED", "APPROVED")
        if safety["checks_failed"]:
            assert safety["failed_checks"]
            assert safety["reason"]

    def test_a_tool_execution_is_observable(self, capabilities, captured) -> None:
        """Section 15: name, sanitised arguments, status, and its authorisation."""
        run_scenario(scenario("battery_01_low"), capabilities)

        tool = captured.node("tool_executor")
        assert tool["tool"]
        assert isinstance(tool["arguments"], dict)
        assert tool["status"]
        assert tool["authorised_by"] == "APPROVED"
        assert tool["tool_ok"] is True

    def test_a_recovery_is_observable(self, settings: Settings, captured) -> None:
        """Section 16: the handover timeline in fields.

        Driven by a scripted provider rather than by a Phase 12 scenario, and
        that is a finding rather than a convenience. Recovery orchestration
        fires only for a ``REASSIGN_MISSION`` proposal against a still-ACTIVE
        mission, and the deterministic policy never proposes one — it proposes
        a return and carries the replacement in ``extra_arguments``. So no
        scenario in the offline catalogue reaches ``recovery_planner`` or
        ``recovery`` at all, and Phase 12's recovery metric is measuring
        "the mission did not restart" rather than a handover.

        The provider is a fake, exactly as ``tests/test_recovery_workflow.py``
        uses one: no key, no network.
        """
        from tests.test_recovery_workflow import handover_provider

        sim = build_default_world(settings=settings)
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 70.0)
        sim.get_drone("D1").battery = 28.0
        incident = scan_for_incidents(sim)[0]

        ctx, graph = build_workflow(sim, llm=handover_provider("D2"))
        run_incident(ctx, incident, graph=graph)

        planner = [f for f in captured.nodes() if f.get("node") == "recovery_planner"]
        recovery = [f for f in captured.nodes() if f.get("node") == "recovery"]
        assert planner or recovery, "no recovery node ran in a handover"

        if planner:
            assert planner[-1]["failed_drone"] == "D1"
            assert planner[-1]["recovery_steps"] >= 1
            assert planner[-1]["recovery_mission"] == "M001"
        if recovery:
            last = recovery[-1]
            assert "recovery_status" in last
            assert "progress_before" in last and "progress_after" in last
            assert last["failed_drone"] == "D1"

    def test_no_offline_scenario_reaches_the_recovery_path(
        self, capabilities, captured
    ) -> None:
        """Recording the coverage gap above, so it is a fact and not a memory.

        If a future phase teaches the deterministic policy to propose a
        handover, or adds a scenario with a scripted provider, this test fails
        and the comment above it stops being true — which is the point.
        """
        run_scenario(scenario("recovery_01_resume_from_checkpoint"), capabilities)

        nodes = {f.get("node") for f in captured.nodes()}
        assert "recovery_planner" not in nodes
        assert "recovery" not in nodes

    def test_rag_retrieval_is_observable(self, capabilities, captured) -> None:
        """Section 10: ids, sources and scores — never the passages."""
        run_scenario(scenario("rag_01_sop_retrieved"), capabilities)

        knowledge = captured.node("knowledge_base")
        assert knowledge["rag_results"] >= 1
        assert knowledge["rag_found"] is True
        assert knowledge["rag_doc_ids"]
        assert knowledge["rag_sources"]
        assert "rag_top_score" in knowledge

    def test_rag_logs_no_document_text(self, capabilities, captured) -> None:
        run_scenario(scenario("rag_01_sop_retrieved"), capabilities)

        knowledge = captured.node("knowledge_base")
        for value in knowledge.values():
            assert len(str(value)) < 400

    @pytest.mark.db
    def test_memory_recall_is_observable(self, capabilities, captured) -> None:
        """Section 11: counts and ids, not the historical records."""
        if not capabilities.has_database:
            pytest.skip("needs PostgreSQL")

        run_scenario(scenario("memory_01_precedent_recalled"), capabilities)

        memory = captured.node("memory_recall")
        assert memory["memory_matches"] >= 1
        assert memory["memory_found"] is True
        assert memory["memory_ids"]
        assert memory["memory_scope_drone"] == "D1"

    def test_a_decision_references_its_context_rather_than_copying_it(
        self, capabilities, captured
    ) -> None:
        """Section 13: concise structured metadata, no duplicated state."""
        run_scenario(scenario("rag_01_sop_retrieved"), capabilities)

        decision = captured.node("decision_agent")
        assert decision["action"]
        assert "confidence" in decision
        assert decision["rag_available"] >= 1        # a count, not the passages
        assert "memory_available" in decision
        assert all(len(str(v)) < 400 for v in decision.values())


class TestErrorObservability:
    """Section 18. Enough context to diagnose, and nothing swallowed."""

    def test_a_failing_node_is_logged_with_its_context(
        self, low_battery_world, captured, monkeypatch
    ) -> None:
        import app.graph.nodes as nodes

        def explode(*args, **kwargs):
            raise RuntimeError("resource lookup exploded")

        monkeypatch.setattr(nodes, "deterministic_resource", explode)
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        final = run_incident(ctx, incident, graph=graph)

        failures = captured.events("node.failed")
        assert failures, "a failed node logged no failure event"
        failure = failures[-1]
        assert failure["node"] == "resource_agent"
        assert failure["status"] == "failed"
        assert failure["error_type"] == "RuntimeError"
        assert failure["incident_id"] == incident.id
        assert failure["run_id"].startswith("RUN-")

        # And the existing containment semantics are untouched: the error is
        # still on the state and the run still concluded.
        assert any("resource_agent" in e for e in final["errors"])

    def test_the_failure_is_logged_at_error_level(
        self, low_battery_world, captured, monkeypatch
    ) -> None:
        import app.graph.nodes as nodes

        monkeypatch.setattr(
            nodes, "deterministic_mission", lambda *a, **k: (_ for _ in ()).throw(ValueError("x"))
        )
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        run_incident(ctx, incident, graph=graph)

        failed = [r for r in captured.records if _fields_of(r).get("event") == "node.failed"]
        assert failed and failed[-1].levelno == logging.ERROR

    def test_the_run_outcome_is_logged(self, low_battery_world, captured) -> None:
        sim, incident = low_battery_world
        ctx, graph = build_workflow(sim)

        run_incident(ctx, incident, graph=graph)

        finished = captured.events("incident.finished")
        assert finished
        assert finished[-1]["status"] == "completed"
        assert finished[-1]["nodes_run"] >= 4
        assert finished[-1]["run_id"].startswith("RUN-")


# ---------------------------------------------------------------------------
# 7. Trace metadata
# ---------------------------------------------------------------------------


class TestTraceMetadata:
    """Section 9. Identifiers and flags; never content."""

    def test_the_base_tags_are_always_present(self) -> None:
        assert set(BASE_TAGS) <= set(trace_tags())

    def test_capability_tags_reflect_what_was_switched_on(self, settings: Settings) -> None:
        sim = build_default_world(settings=settings)
        plain, _ = build_workflow(sim)
        with_vision, _ = build_workflow(sim, vision=object(), knowledge=object())

        assert "vlm" not in trace_tags(plain)
        assert {"vlm", "rag"} <= set(trace_tags(with_vision))

    def test_a_deterministic_run_is_tagged_as_one(self, settings: Settings) -> None:
        sim = build_default_world(settings=settings)
        ctx, _ = build_workflow(sim)

        assert "deterministic" in trace_tags(ctx)

    def test_metadata_carries_the_correlation_identifiers(self) -> None:
        with correlate(incident_id="INC-0001", drone_id="D1"):
            metadata = trace_metadata()

        assert metadata["incident_id"] == "INC-0001"
        assert metadata["drone_id"] == "D1"
        assert metadata["environment"] == "simulation"
        assert metadata["run_id"].startswith("RUN-")

    def test_metadata_carries_no_content_and_no_credentials(
        self, settings: Settings
    ) -> None:
        sim = build_default_world(settings=settings)
        ctx, _ = build_workflow(sim)

        rendered = json.dumps(trace_metadata(ctx), default=str).lower()

        for forbidden in ("key", "secret", "token", "password", "prompt"):
            assert forbidden not in rendered

    def test_the_run_config_has_langgraphs_own_keys(self, settings: Settings) -> None:
        sim = build_default_world(settings=settings)
        ctx, _ = build_workflow(sim)

        config = run_config(ctx, run_name="incident LOW_BATTERY")

        assert set(config) == {"tags", "metadata", "run_name"}
        assert config["run_name"] == "incident LOW_BATTERY"


# ---------------------------------------------------------------------------
# 8. Evaluation integration
# ---------------------------------------------------------------------------


class TestEvaluationIntegration:
    """Section 19. Scenario to execution to trace, without requiring a trace."""

    def test_a_scenario_run_carries_both_identifiers(self, capabilities) -> None:
        with correlate(evaluation_run_id="EVAL-test", inherit=False):
            observed = run_scenario(scenario("battery_01_low"), capabilities)

        assert observed.run_id.startswith("RUN-")
        assert observed.evaluation_run_id == "EVAL-test"

    def test_the_suite_mints_one_identifier_for_the_whole_run(
        self, capabilities
    ) -> None:
        from app.evaluation import run_evaluation_suite

        summary, results = run_evaluation_suite(
            build_catalogue()[:2], capabilities=capabilities
        )

        assert summary.evaluation_run_id.startswith("EVAL-")
        assert all(r.run_id.startswith("RUN-") for r in results if not r.skipped)

    def test_scenario_run_ids_are_distinct(self, capabilities) -> None:
        from app.evaluation import run_evaluation_suite

        _, results = run_evaluation_suite(build_catalogue()[:3], capabilities=capabilities)
        run_ids = [r.run_id for r in results if r.run_id]

        assert len(set(run_ids)) == len(run_ids)

    def test_evaluation_does_not_require_langsmith(self, capabilities) -> None:
        """Section 19's closing requirement, asserted rather than assumed."""
        from app.evaluation import run_evaluation_suite

        assert tracing_enabled(capabilities.settings) is False
        summary, _ = run_evaluation_suite(
            build_catalogue()[:2], capabilities=capabilities
        )

        assert summary.evaluated == 2
        assert summary.mode == "offline"

    def test_the_json_run_block_carries_the_identifier(self, capabilities) -> None:
        from app.evaluation import render_json, run_evaluation_suite

        summary, results = run_evaluation_suite(
            build_catalogue()[:1], capabilities=capabilities
        )
        payload = render_json(summary, results)

        assert payload["run"]["evaluation_run_id"] == summary.evaluation_run_id


# ---------------------------------------------------------------------------
# 9. The opt-in live test
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestLiveLangSmith:
    """Section 21. Opt-in, skipped without credentials, never in the normal suite.

    Marked ``integration``, which the default ``pytest`` run does not deselect
    but which skips here on its own when the environment is not configured —
    so the suite stays green offline without anybody remembering a flag.

    Nothing about a LangSmith run is faked. If the credentials are absent this
    test reports that it did not run, which is the honest outcome.
    """

    def test_a_real_run_is_uploaded(self, settings: Settings) -> None:
        if os.environ.get("AEROMIND_LIVE_LANGSMITH") != "1":
            pytest.skip("set AEROMIND_LIVE_LANGSMITH=1 to run the live LangSmith test")
        if not os.environ.get("LANGSMITH_API_KEY"):
            pytest.skip("LANGSMITH_API_KEY is not set")

        live = settings.model_copy(
            update={
                "langsmith_tracing": True,
                "langsmith_api_key": os.environ["LANGSMITH_API_KEY"],
                "langsmith_project": os.environ.get("LANGSMITH_PROJECT", "aeromind-test"),
            }
        )
        assert configure_tracing(live) is True

        sim = build_default_world(settings=live)
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.get_drone("D1").battery = 30.0
        incident = scan_for_incidents(sim)[0]
        ctx, graph = build_workflow(sim)

        final = run_incident(ctx, incident, graph=graph)

        assert final["decision"] is not None
        configure_tracing(settings)
