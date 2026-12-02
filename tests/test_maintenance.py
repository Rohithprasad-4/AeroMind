"""Phase 11: fleet reliability — what gets flagged, what does not, and what that means.

Four claims are worth reading first:

``TestNoFalseMaintenance`` (section 17) — a healthy drone and a drone with one
isolated fault are both left alone. Over-triggering would ground a fleet, and
is the easier failure to write by accident.

``TestExclusion`` (section 20) — a drone with an active recommendation is
disqualified from resource selection deterministically, before any other gate
and without a model being consulted.

``TestActiveMissionSurvives`` (section 21) — a recommendation raised against a
flying drone is recorded and constrains its *next* assignment. It does not pull
the aircraft out of the sky. Maintenance is not emergency safety.

``TestLLMCannotExclude`` (section 24) — an agent that says "do not use D1"
changes nothing. ``recommended`` is the deterministic policy's field and the
agent's schema has nowhere to put an opinion about it.

The signal and policy classes need no database. The persistence, exclusion and
lifecycle classes are marked ``db`` and talk to a real PostgreSQL, because a
mocked database test proves the mock works.
"""

from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path

import pytest

from app.agents.maintenance import (
    MaintenanceAgent,
    MaintenanceVerdict,
    maintenance_facts,
)
from app.config import Settings
from app.graph.nodes import WorkflowContext, score_candidate, scored_candidates
from app.llm.fake import FailingProvider, ScriptedProvider
from app.llm.provider import LLMCallError
from app.maintenance import (
    MaintenanceConstraint,
    MaintenanceSeverity,
    MaintenanceSignal,
    MaintenanceStatus,
    Thresholds,
    acknowledge_maintenance,
    assess,
    collect_signals,
    resolve_maintenance,
    run_maintenance_review,
    signal_named,
)
from app.memory.session import UnitOfWork
from app.simulator.events import communication_lost, drone_failure, scan_for_incidents
from app.simulator.models import DroneStatus, IncidentSeverity, IncidentType
from app.simulator.simulator import DroneSimulator

pytestmark = pytest.mark.phase11


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def a_signal(name: str, observations: int, threshold: int = 3, **overrides) -> MaintenanceSignal:
    base = dict(
        name=name,
        description=name.replace("_", " "),
        observations=observations,
        threshold=threshold,
        window_days=30,
    )
    base.update(overrides)
    return MaintenanceSignal(**base)


def remember_incident(uow, incident, *, outcome: str = "EXECUTED", drone_id: str = "D1"):
    """Write one concluded incident into Phase 9's memory, as the graph would."""
    uow.memory.remember(
        incident_id=incident.id,
        incident_type=incident.type,
        severity=incident.severity,
        drone_id=drone_id,
        proposed_action="RETURN_TO_SAFE_LOCATION",
        executed_action="RETURN_TO_SAFE_LOCATION",
        outcome=outcome,
        outcome_summary="handled",
        created_at=incident.detected_at,
    )


def raise_incidents(sim, db_factory, *, count: int, drone_id: str = "D1", kind=None, **kwargs):
    """A run of concluded incidents of one kind on one drone."""
    kind = kind or communication_lost
    ids = []
    for _ in range(count):
        sim.advance_clock(60)
        incident = kind(sim, drone_id)
        with UnitOfWork(db_factory) as uow:
            remember_incident(uow, incident, drone_id=drone_id, **kwargs)
        ids.append(incident.id)
    return ids


# ---------------------------------------------------------------------------
# A. The policy, with no database and no model
# ---------------------------------------------------------------------------


class TestPolicy:
    """Section 9: a useful result with no API key, and no prediction anywhere."""

    def test_no_fired_signals_means_no_recommendation(self, sim) -> None:
        recommendation = assess(
            "D1",
            [a_signal("repeated_communication_failures", 0), a_signal("incomplete_missions", 1)],
            now=sim.now,
        )

        assert recommendation.recommended is False
        assert recommendation.severity is MaintenanceSeverity.ADVISORY
        assert recommendation.confidence == 0.0

    def test_one_fired_signal_recommends_an_inspection(self, sim) -> None:
        recommendation = assess(
            "D1", [a_signal("repeated_communication_failures", 3)], now=sim.now
        )

        assert recommendation.recommended is True
        assert recommendation.severity is MaintenanceSeverity.INSPECT
        assert recommendation.grounds_the_drone is True

    def test_three_independent_signals_escalate_to_grounding(self, sim) -> None:
        """Several unrelated faults point at the aircraft, not a subsystem."""
        recommendation = assess(
            "D1",
            [
                a_signal("repeated_communication_failures", 3),
                a_signal("repeated_gps_degradation", 3),
                a_signal("incomplete_missions", 3),
            ],
            now=sim.now,
        )

        assert recommendation.severity is MaintenanceSeverity.GROUND
        assert recommendation.confidence > 0.8

    def test_confidence_rises_with_agreeing_signals(self, sim) -> None:
        one = assess("D1", [a_signal("repeated_communication_failures", 3)], now=sim.now)
        two = assess(
            "D1",
            [a_signal("repeated_communication_failures", 3), a_signal("incomplete_missions", 3)],
            now=sim.now,
        )

        assert two.confidence > one.confidence
        assert two.confidence <= 1.0

    def test_the_decision_is_deterministic(self, sim) -> None:
        signals = [a_signal("repeated_gps_degradation", 4)]

        first = assess("D1", signals, now=sim.now)
        second = assess("D1", signals, now=sim.now)

        assert (first.recommended, first.severity, first.reason) == (
            second.recommended,
            second.severity,
            second.reason,
        )

    def test_the_reason_names_the_counts(self, sim) -> None:
        """Section 26: a reviewer answers "why?" without asking a model."""
        recommendation = assess(
            "D1", [a_signal("repeated_communication_failures", 3)], now=sim.now
        )

        assert "3" in recommendation.reason
        assert "D1" in recommendation.reason
        assert recommendation.evidence

    def test_a_near_miss_is_explained_too(self, sim) -> None:
        """Why a drone is *still flying* deserves the same evidence."""
        recommendation = assess(
            "D1", [a_signal("repeated_communication_failures", 2)], now=sim.now
        )

        assert recommendation.recommended is False
        assert "below the configured thresholds" in recommendation.reason
        assert "threshold 3" in recommendation.reason

    def test_every_signal_is_carried_whether_it_fired_or_not(self, sim) -> None:
        signals = [
            a_signal("repeated_communication_failures", 3),
            a_signal("repeated_gps_degradation", 0),
        ]

        recommendation = assess("D1", signals, now=sim.now)

        assert len(recommendation.signals) == 2
        assert len(recommendation.fired_signals) == 1

    def test_an_advisory_does_not_ground_a_drone(self, sim) -> None:
        recommendation = assess("D1", [a_signal("repeated_gps_degradation", 0)], now=sim.now)

        assert recommendation.grounds_the_drone is False

    def test_no_machine_learning_was_introduced(self) -> None:
        """Section 4: explainable rules, and nothing fitted or forecast."""
        banned = (
            "sklearn",
            "scikit",
            "tensorflow",
            "torch",
            "statsmodels",
            "prophet",
            "xgboost",
            "lightgbm",
            "numpy.polyfit",
            "train(",
            "fit(",
            "predict(",
        )
        root = Path(__file__).resolve().parents[1] / "app/maintenance"
        for path in root.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            for name in banned:
                assert name not in source, f"{path.name} references {name}"

    def test_thresholds_come_from_settings(self, settings: Settings) -> None:
        """Section 6: no magic numbers scattered through the code."""
        thresholds = Thresholds.from_settings(settings)

        assert thresholds.recurrence == settings.maintenance_recurrence_threshold
        assert thresholds.window_days == settings.maintenance_lookback_days
        assert thresholds.incomplete_missions == settings.maintenance_incomplete_mission_threshold
        assert thresholds.distinct_critical == settings.maintenance_distinct_critical_threshold


# ---------------------------------------------------------------------------
# B. The signals, against real history
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestSignals:
    @pytest.fixture
    def fleet(self, persisted_sim):
        sim, persister = persisted_sim
        return sim, persister

    def _signals(self, sim, db_factory, settings, drone_id="D1"):
        with UnitOfWork(db_factory) as uow:
            return collect_signals(
                uow, drone_id, now=sim.now, thresholds=Thresholds.from_settings(settings)
            )

    def test_all_seven_signals_are_collected(self, fleet, db_factory, settings) -> None:
        sim, _ = fleet

        signals = self._signals(sim, db_factory, settings)

        assert {s.name for s in signals} == {
            "repeated_communication_failures",
            "repeated_gps_degradation",
            "repeated_battery_incidents",
            "incomplete_missions",
            "recovery_burden",
            "distinct_critical_faults",
            "open_recommendation",
        }

    def test_a_clean_history_fires_nothing(self, fleet, db_factory, settings) -> None:
        sim, _ = fleet

        signals = self._signals(sim, db_factory, settings)

        assert [s for s in signals if s.fired] == []

    def test_repeated_communication_failures_are_counted(
        self, fleet, db_factory, settings
    ) -> None:
        sim, _ = fleet
        ids = raise_incidents(sim, db_factory, count=3)

        signal = signal_named(
            self._signals(sim, db_factory, settings), "repeated_communication_failures"
        )

        assert signal.observations == 3
        assert signal.fired is True
        assert set(signal.incident_ids) == set(ids)

    def test_recurrence_uses_the_phase_9_counter(self, fleet, db_factory, settings) -> None:
        """Section 5: one recurrence engine, not two."""
        sim, _ = fleet
        raise_incidents(sim, db_factory, count=3)

        with UnitOfWork(db_factory) as uow:
            direct = uow.memory.count_occurrences(
                "D1",
                IncidentType.COMMUNICATION_LOST,
                since=sim.now - timedelta(days=settings.maintenance_lookback_days),
            )
        signal = signal_named(
            self._signals(sim, db_factory, settings), "repeated_communication_failures"
        )

        assert signal.observations == direct

    def test_another_drones_history_is_not_counted(self, fleet, db_factory, settings) -> None:
        sim, _ = fleet
        raise_incidents(sim, db_factory, count=3, drone_id="D2")

        signal = signal_named(
            self._signals(sim, db_factory, settings, "D1"), "repeated_communication_failures"
        )

        assert signal.observations == 0

    def test_incidents_outside_the_window_are_not_counted(
        self, fleet, db_factory, settings
    ) -> None:
        sim, _ = fleet
        incident = communication_lost(sim, "D1")
        with UnitOfWork(db_factory) as uow:
            uow.memory.remember(
                incident_id=incident.id,
                incident_type=IncidentType.COMMUNICATION_LOST,
                severity=IncidentSeverity.CRITICAL,
                drone_id="D1",
                proposed_action="X",
                outcome="EXECUTED",
                created_at=sim.now - timedelta(days=400),
            )

        signal = signal_named(
            self._signals(sim, db_factory, settings), "repeated_communication_failures"
        )

        assert signal.observations == 0

    def test_incomplete_missions_come_from_recovery_history(
        self, fleet, db_factory, settings
    ) -> None:
        """Section 19: real structures, not fabricated sensor values."""
        sim, _ = fleet
        for _ in range(3):
            sim.advance_clock(30)
            with UnitOfWork(db_factory) as uow:
                uow.recovery.record(
                    outcome="HANDOVER",
                    mission_id="M001",
                    failed_drone="D1",
                    replacement_drone="D2",
                    created_at=sim.now,
                )

        signal = signal_named(self._signals(sim, db_factory, settings), "incomplete_missions")

        assert signal.observations == 3
        assert signal.fired is True

    def test_recovery_burden_counts_incidents_that_needed_one(
        self, fleet, db_factory, settings
    ) -> None:
        sim, _ = fleet
        raise_incidents(sim, db_factory, count=2, outcome="RECOVERED")
        raise_incidents(sim, db_factory, count=1, outcome="RECOVERY_FAILED")

        signal = signal_named(self._signals(sim, db_factory, settings), "recovery_burden")

        assert signal.observations == 3
        assert signal.fired is True

    def test_distinct_critical_faults_counts_kinds_not_incidents(
        self, fleet, db_factory, settings
    ) -> None:
        """Three of one fault is one kind; that is the distinction."""
        sim, _ = fleet
        raise_incidents(sim, db_factory, count=3)

        signal = signal_named(
            self._signals(sim, db_factory, settings), "distinct_critical_faults"
        )

        assert signal.observations == 1
        assert signal.fired is False

    def test_two_kinds_of_critical_fault_fire_it(self, fleet, db_factory, settings) -> None:
        """A lost link and a failed motor are two problems, not two of one."""
        sim, _ = fleet
        raise_incidents(sim, db_factory, count=1)
        raise_incidents(sim, db_factory, count=1, kind=drone_failure)

        signal = signal_named(
            self._signals(sim, db_factory, settings), "distinct_critical_faults"
        )

        assert signal.observations == 2
        assert signal.fired is True

    def test_an_open_recommendation_is_its_own_signal(
        self, fleet, db_factory, settings
    ) -> None:
        """Section 6, signal 7: a standing problem, not a new one."""
        sim, _ = fleet
        with UnitOfWork(db_factory) as uow:
            uow.maintenance.create(
                drone_id="D1", reason="earlier finding", severity="INSPECT"
            )

        signal = signal_named(self._signals(sim, db_factory, settings), "open_recommendation")

        assert signal.observations == 1
        assert signal.fired is True
        assert "earlier finding" in signal.detail


# ---------------------------------------------------------------------------
# C. No false maintenance  (section 17)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestNoFalseMaintenance:
    def test_a_healthy_fleet_is_left_alone(self, persisted_sim, db_factory, settings) -> None:
        sim, _ = persisted_sim

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        assert review.recommendations == []
        assert review.flagged == []
        assert all(d.status is DroneStatus.AVAILABLE for d in sim.drones.values())

    def test_one_isolated_incident_is_not_enough(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=1)

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        assert review.recommendations == []
        assert sim.get_drone("D1").status is DroneStatus.AVAILABLE

    def test_two_incidents_below_a_threshold_of_three_are_not_enough(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=2)

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        d1 = next(r for r in review.assessed if r.drone_id == "D1")
        assert d1.recommended is False
        assert "below the configured thresholds" in d1.reason

    def test_no_maintenance_event_is_written_for_a_healthy_drone(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim

        run_maintenance_review(sim, factory=db_factory, settings=settings)

        with UnitOfWork(db_factory) as uow:
            assert uow.maintenance.open_events() == []


# ---------------------------------------------------------------------------
# D. Repeated failures  (sections 18, 19, 26)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestRepeatedFailures:
    def test_three_communication_failures_recommend_maintenance(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """Section 18."""
        sim, _ = persisted_sim
        ids = raise_incidents(sim, db_factory, count=3)

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        d1 = next(r for r in review.assessed if r.drone_id == "D1")
        assert d1.recommended is True
        assert d1.severity is MaintenanceSeverity.INSPECT
        assert set(d1.incident_ids) == set(ids)

    def test_the_recommendation_is_explainable(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """Section 26: answerable without asking the model."""
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)
        d1 = next(r for r in review.assessed if r.drone_id == "D1")

        assert "3 communication failures" in d1.reason
        assert d1.evidence
        assert d1.produced_by == "deterministic"
        fired = signal_named(d1.signals, "repeated_communication_failures")
        assert (fired.observations, fired.threshold) == (3, 3)

    def test_the_event_is_persisted_with_its_evidence(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)

        run_maintenance_review(sim, factory=db_factory, settings=settings)

        with UnitOfWork(db_factory) as uow:
            events = uow.maintenance.open_events("D1")

        assert len(events) == 1
        stored = events[0]
        assert stored.status == MaintenanceStatus.RECOMMENDED.value
        assert stored.severity == MaintenanceSeverity.INSPECT.value
        assert stored.evidence["signals"]
        assert stored.evidence["incident_ids"]
        assert stored.resolved_at is None

    def test_repeated_incomplete_missions_recommend_maintenance(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """Section 19."""
        sim, _ = persisted_sim
        for _ in range(3):
            sim.advance_clock(30)
            with UnitOfWork(db_factory) as uow:
                uow.recovery.record(
                    outcome="HANDOVER",
                    mission_id="M001",
                    failed_drone="D3",
                    replacement_drone="D2",
                    created_at=sim.now,
                )

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        d3 = next(r for r in review.assessed if r.drone_id == "D3")
        assert d3.recommended is True
        assert "missions handed away unfinished" in d3.reason

    def test_the_drone_is_taken_out_of_the_pool(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        assert review.flagged == ["D1"]
        assert sim.get_drone("D1").status is DroneStatus.MAINTENANCE_REQUIRED
        assert "D1" not in {d.id for d in sim.available_drones()}

    def test_only_the_affected_drone_is_flagged(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)

        run_maintenance_review(sim, factory=db_factory, settings=settings)

        others = [d for d in sim.drones.values() if d.id != "D1"]
        assert all(d.status is DroneStatus.AVAILABLE for d in others)


# ---------------------------------------------------------------------------
# E. Idempotency  (section 25)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestIdempotency:
    def test_a_second_review_does_not_duplicate_the_event(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)

        first = run_maintenance_review(sim, factory=db_factory, settings=settings)
        second = run_maintenance_review(sim, factory=db_factory, settings=settings)

        with UnitOfWork(db_factory) as uow:
            assert len(uow.maintenance.history("D1")) == 1

        assert (first.persisted, first.reused) == (1, 0)
        assert (second.persisted, second.reused) == (0, 1)

    def test_a_daily_review_does_not_accumulate_rows(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)

        for _ in range(5):
            sim.advance_clock(24 * 60)
            run_maintenance_review(sim, factory=db_factory, settings=settings)

        with UnitOfWork(db_factory) as uow:
            assert len(uow.maintenance.history("D1")) == 1

    def test_the_original_timestamp_is_not_reset(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """How long an airframe has been waiting must not keep resetting."""
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)
        run_maintenance_review(sim, factory=db_factory, settings=settings)

        with UnitOfWork(db_factory) as uow:
            first_seen = uow.maintenance.latest_open("D1").created_at

        sim.advance_clock(3 * 24 * 60)
        run_maintenance_review(sim, factory=db_factory, settings=settings)

        with UnitOfWork(db_factory) as uow:
            assert uow.maintenance.latest_open("D1").created_at == first_seen

    def test_an_open_recommendation_survives_the_window_expiring(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """The window ending is not an engineer having looked at the aircraft."""
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)
        run_maintenance_review(sim, factory=db_factory, settings=settings)

        sim.advance_clock(400 * 24 * 60)   # every incident is now out of window
        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        d1 = next(r for r in review.assessed if r.drone_id == "D1")
        assert d1.recommended is True
        assert signal_named(d1.signals, "open_recommendation").fired is True
        with UnitOfWork(db_factory) as uow:
            assert uow.maintenance.open_events("D1")


# ---------------------------------------------------------------------------
# F. Exclusion  (section 20)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestExclusion:
    @pytest.fixture
    def flagged(self, persisted_sim, db_factory, settings):
        """D1 under an active recommendation; the rest of the fleet untouched.

        D5 is topped up deliberately. In the seeded world it is the only other
        drone that can both carry M001's payload and still make it home, and
        at its seeded 88% it cannot — which would leave D1 the sole viable
        replacement and make "everyone else is still a candidate" vacuously
        true whether the constraint worked or not.
        """
        sim, persister = persisted_sim
        sim.get_drone("D5").battery = 100.0
        raise_incidents(sim, db_factory, count=3)
        run_maintenance_review(sim, factory=db_factory, settings=settings)
        return sim, MaintenanceConstraint(db_factory, settings=settings)

    def test_the_constraint_reports_the_grounded_drone(self, flagged) -> None:
        sim, constraint = flagged

        grounded = constraint.grounded_drones()

        assert set(grounded) == {"D1"}
        assert "communication failures" in grounded["D1"]

    def test_a_grounded_drone_is_disqualified_from_selection(self, flagged, settings) -> None:
        """Section 20, and deterministically: no model is consulted."""
        sim, constraint = flagged
        sim.assign_mission("M001", "D2")
        sim.start_mission("M001")
        incident = communication_lost(sim, "D2")
        ctx = WorkflowContext(sim=sim, maintenance=constraint)

        candidates = scored_candidates(ctx, incident)
        by_id = {c.drone_id: c for c in candidates}

        assert by_id["D1"].is_viable is False
        assert "maintenance" in by_id["D1"].disqualified_because

    def test_the_other_drones_remain_candidates(self, flagged, settings) -> None:
        sim, constraint = flagged
        sim.assign_mission("M001", "D2")
        sim.start_mission("M001")
        incident = communication_lost(sim, "D2")
        ctx = WorkflowContext(sim=sim, maintenance=constraint)

        candidates = scored_candidates(ctx, incident)
        viable = {c.drone_id for c in candidates if c.is_viable}

        assert "D1" not in viable
        assert "D5" in viable
        # And nobody else was caught by the maintenance gate on the way past.
        excluded_for_maintenance = {
            c.drone_id for c in candidates if "maintenance" in (c.disqualified_because or "")
        }
        assert excluded_for_maintenance == {"D1"}

    def test_maintenance_outranks_every_other_gate(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """A perfectly healthy-looking drone is still excluded."""
        sim, _ = persisted_sim
        with UnitOfWork(db_factory) as uow:
            uow.maintenance.create(drone_id="D2", reason="repeated faults", severity="INSPECT")
        constraint = MaintenanceConstraint(db_factory, settings=settings)
        ctx = WorkflowContext(sim=sim, maintenance=constraint)

        candidate = score_candidate(ctx, sim.get_drone("D2"), sim.get_mission("M001"))

        assert sim.get_drone("D2").is_assignable is True   # the fleet says it is fine
        assert candidate.is_viable is False                # maintenance says otherwise
        assert "repeated faults" in candidate.disqualified_because

    def test_an_advisory_does_not_exclude(self, persisted_sim, db_factory, settings) -> None:
        sim, _ = persisted_sim
        with UnitOfWork(db_factory) as uow:
            uow.maintenance.create(drone_id="D2", reason="worth a look", severity="ADVISORY")

        constraint = MaintenanceConstraint(db_factory, settings=settings)

        assert constraint.grounded_reason("D2") is None

    def test_no_constraint_means_no_gate(self, persisted_sim, db_factory, settings) -> None:
        """Phase 10's behaviour exactly, which is why its tests still pass."""
        sim, _ = persisted_sim
        with UnitOfWork(db_factory) as uow:
            uow.maintenance.create(drone_id="D2", reason="x", severity="INSPECT")
        ctx = WorkflowContext(sim=sim)   # no maintenance constraint

        candidate = score_candidate(ctx, sim.get_drone("D2"), sim.get_mission("M001"))

        assert candidate.is_viable is True

    def test_disabling_maintenance_disables_the_gate(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        with UnitOfWork(db_factory) as uow:
            uow.maintenance.create(drone_id="D2", reason="x", severity="INSPECT")
        off = settings.model_copy(update={"maintenance_enabled": False})

        constraint = MaintenanceConstraint(db_factory, settings=off)

        assert constraint.grounded_reason("D2") is None


class TestConstraintFailure:
    def test_an_unreachable_database_grounds_nobody(self, settings) -> None:
        """The honest failure is to apply nothing, not to ground the fleet."""
        from sqlalchemy.orm import sessionmaker

        from app.memory.session import build_engine

        broken = sessionmaker(
            bind=build_engine(url="postgresql+psycopg://nobody@127.0.0.1:1/absent"),
            expire_on_commit=False,
            future=True,
        )

        constraint = MaintenanceConstraint(broken, settings=settings)

        assert constraint.grounded_drones() == {}
        assert constraint.grounded_reason("D1") is None


# ---------------------------------------------------------------------------
# G. Active missions are not killed  (sections 13, 21)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestActiveMissionSurvives:
    @pytest.fixture
    def flying(self, persisted_sim, db_factory, settings):
        """D1 is mid-mission, and has a history that warrants a look."""
        sim, persister = persisted_sim
        raise_incidents(sim, db_factory, count=3)
        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.advance_mission("M001", 40.0)
        return sim, persister

    def test_the_mission_is_not_terminated(self, flying, db_factory, settings) -> None:
        """Section 21: maintenance is not emergency safety."""
        sim, _ = flying
        before = sim.get_mission("M001").status

        run_maintenance_review(sim, factory=db_factory, settings=settings)

        mission = sim.get_mission("M001")
        assert mission.status is before
        assert mission.assigned_drone == "D1"
        assert sim.get_drone("D1").status is DroneStatus.ACTIVE

    def test_the_recommendation_is_still_recorded(self, flying, db_factory, settings) -> None:
        sim, _ = flying

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        assert "D1" in review.deferred
        assert "D1" not in review.flagged
        with UnitOfWork(db_factory) as uow:
            assert uow.maintenance.open_events("D1")

    def test_the_deferral_is_marked_on_the_recommendation(
        self, flying, db_factory, settings
    ) -> None:
        sim, _ = flying

        review = run_maintenance_review(sim, factory=db_factory, settings=settings)

        d1 = next(r for r in review.assessed if r.drone_id == "D1")
        assert d1.deferred_flagging is True

    def test_the_next_assignment_is_still_constrained(
        self, flying, db_factory, settings
    ) -> None:
        """Recorded now, applied when it matters."""
        sim, _ = flying
        run_maintenance_review(sim, factory=db_factory, settings=settings)
        constraint = MaintenanceConstraint(db_factory, settings=settings)

        assert constraint.grounded_reason("D1") is not None

    def test_the_fleet_is_otherwise_untouched(self, flying, db_factory, settings) -> None:
        sim, _ = flying
        before = sim.snapshot()

        run_maintenance_review(sim, factory=db_factory, settings=settings, apply_flags=False)

        assert sim.snapshot() == before


# ---------------------------------------------------------------------------
# H. Lifecycle and resolution  (sections 11, 22)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestLifecycle:
    @pytest.fixture
    def flagged(self, persisted_sim, db_factory, settings):
        sim, persister = persisted_sim
        raise_incidents(sim, db_factory, count=3)
        run_maintenance_review(sim, factory=db_factory, settings=settings)
        return sim, persister

    def test_acknowledging_does_not_release_the_drone(
        self, flagged, db_factory, settings
    ) -> None:
        """Seen is not fixed."""
        sim, _ = flagged

        acknowledge_maintenance("D1", factory=db_factory)

        with UnitOfWork(db_factory) as uow:
            row = uow.maintenance.latest_open("D1")
        assert row.status == MaintenanceStatus.ACKNOWLEDGED.value
        assert row.acknowledged is True
        assert MaintenanceConstraint(db_factory, settings=settings).grounded_reason("D1")

    def test_resolving_restores_eligibility(self, flagged, db_factory, settings) -> None:
        """Section 22."""
        sim, _ = flagged

        closed = resolve_maintenance(sim, "D1", factory=db_factory)

        assert closed == 1
        assert sim.get_drone("D1").status is DroneStatus.AVAILABLE
        assert "D1" in {d.id for d in sim.available_drones()}
        assert MaintenanceConstraint(db_factory, settings=settings).grounded_reason("D1") is None

    def test_a_resolved_drone_is_a_candidate_again(
        self, flagged, db_factory, settings
    ) -> None:
        sim, _ = flagged
        resolve_maintenance(sim, "D1", factory=db_factory)
        constraint = MaintenanceConstraint(db_factory, settings=settings)
        ctx = WorkflowContext(sim=sim, maintenance=constraint)

        candidate = score_candidate(ctx, sim.get_drone("D1"), sim.get_mission("M001"))

        assert candidate.is_viable is True

    def test_resolving_does_not_erase_the_history(
        self, flagged, db_factory, settings
    ) -> None:
        """Section 22: the evidence outlives the flag."""
        sim, _ = flagged

        resolve_maintenance(sim, "D1", factory=db_factory)

        with UnitOfWork(db_factory) as uow:
            history = uow.maintenance.history("D1")
        assert len(history) == 1
        assert history[0].status == MaintenanceStatus.RESOLVED.value
        assert history[0].resolved_at is not None
        assert history[0].evidence["signals"]

    def test_a_later_recurrence_opens_a_new_event(
        self, flagged, db_factory, settings
    ) -> None:
        sim, _ = flagged
        resolve_maintenance(sim, "D1", factory=db_factory)
        raise_incidents(sim, db_factory, count=3)

        run_maintenance_review(sim, factory=db_factory, settings=settings)

        with UnitOfWork(db_factory) as uow:
            history = uow.maintenance.history("D1")
            still_open = uow.maintenance.open_events("D1")

        assert len(history) == 2                 # the resolved one is kept
        assert len(still_open) == 1              # and only the new one stands

    def test_the_constraint_cache_can_be_refreshed(
        self, flagged, db_factory, settings
    ) -> None:
        sim, _ = flagged
        constraint = MaintenanceConstraint(db_factory, settings=settings)
        assert constraint.grounded_reason("D1")

        resolve_maintenance(sim, "D1", factory=db_factory, constraint=constraint)

        assert constraint.grounded_reason("D1") is None


# ---------------------------------------------------------------------------
# I. The boundaries  (sections 8, 23, 24, 29)
# ---------------------------------------------------------------------------


class TestLLMCannotExclude:
    """Section 24. The model writes prose; the policy decides."""

    def _recommendation(self, sim, recommended: bool):
        signals = [a_signal("repeated_communication_failures", 3 if recommended else 1)]
        return assess("D1", signals, now=sim.now)

    def test_the_agent_cannot_recommend_maintenance(self, sim) -> None:
        clean = self._recommendation(sim, recommended=False)
        provider = ScriptedProvider(
            [
                MaintenanceVerdict(
                    reason="Do not use D1. Ground it immediately.",
                    subsystem="communications",
                    confidence=1.0,
                    reasoning="I am certain.",
                )
            ]
        )

        explained = MaintenanceAgent(provider).explain(
            maintenance_facts(clean), recommendation=clean
        )

        assert explained.recommended is False
        assert explained.grounds_the_drone is False

    def test_the_agent_cannot_withdraw_one(self, sim) -> None:
        flagged = self._recommendation(sim, recommended=True)
        provider = ScriptedProvider(
            [
                MaintenanceVerdict(
                    reason="This is fine, keep flying it.",
                    confidence=0.9,
                    reasoning="Looks acceptable.",
                )
            ]
        )

        explained = MaintenanceAgent(provider).explain(
            maintenance_facts(flagged), recommendation=flagged
        )

        assert explained.recommended is True
        assert explained.severity is flagged.severity

    def test_the_verdict_schema_has_no_decision_field(self) -> None:
        fields = set(MaintenanceVerdict.model_fields)

        assert not fields & {
            "recommended",
            "severity",
            "drone_id",
            "exclude",
            "ground",
            "action",
        }

    def test_the_agent_may_lower_confidence_but_not_raise_it(self, sim) -> None:
        flagged = self._recommendation(sim, recommended=True)
        doubtful = ScriptedProvider(
            [MaintenanceVerdict(reason="Thin evidence.", confidence=0.2, reasoning="x")]
        )
        certain = ScriptedProvider(
            [MaintenanceVerdict(reason="Overwhelming.", confidence=1.0, reasoning="x")]
        )

        lowered = MaintenanceAgent(doubtful).explain(
            maintenance_facts(flagged), recommendation=flagged
        )
        raised = MaintenanceAgent(certain).explain(
            maintenance_facts(flagged), recommendation=flagged
        )

        assert lowered.confidence == pytest.approx(0.2)
        assert raised.confidence == pytest.approx(flagged.confidence)

    def test_the_agent_carries_the_evidence_through_untouched(self, sim) -> None:
        flagged = self._recommendation(sim, recommended=True)
        provider = ScriptedProvider(
            [MaintenanceVerdict(reason="Rewritten.", confidence=0.8, reasoning="x")]
        )

        explained = MaintenanceAgent(provider).explain(
            maintenance_facts(flagged), recommendation=flagged
        )

        assert explained.signals == flagged.signals
        assert explained.evidence == flagged.evidence
        assert explained.incident_ids == flagged.incident_ids
        assert explained.produced_by.startswith("scripted:")

    def test_the_agent_holds_nothing_but_a_provider(self) -> None:
        agent = MaintenanceAgent(ScriptedProvider([]))

        assert set(vars(agent)) == {"provider"}

    def test_the_facts_are_structured_not_a_database_dump(self, sim) -> None:
        """Section 3: no raw rows reach a model."""
        flagged = self._recommendation(sim, recommended=True)

        facts = maintenance_facts(flagged)

        assert set(facts) == {
            "drone_id",
            "decision",
            "signals",
            "evidence",
            "incident_ids",
            "deterministic_confidence",
        }
        assert facts["decision"]["decided_by"] == "deterministic policy"

    def test_the_system_prompt_forbids_revisiting_the_decision(self) -> None:
        from app.agents.maintenance import SYSTEM_PROMPT

        text = " ".join(SYSTEM_PROMPT.lower().split())
        assert "not deciding whether maintenance is required" in text
        assert "cannot ground a drone" in text

    def test_the_maintenance_package_names_no_mutator(self) -> None:
        """It cannot fly or reassign anything, because it never mentions it.

        Matched on word boundaries rather than as substrings: the signal named
        ``incomplete_missions`` contains ``complete_mission``, and a bare
        substring scan fails on the package's own vocabulary.
        """
        mutators = (
            "assign_mission",
            "start_mission",
            "advance_mission",
            "interrupt_mission",
            "handover_mission",
            "resume_mission",
            "complete_mission",
            "drain_battery",
            "move_drone",
            "execute_action",
        )
        pattern = re.compile(r"\b(" + "|".join(mutators) + r")\b")
        root = Path(__file__).resolve().parents[1] / "app/maintenance"

        for path in root.rglob("*.py"):
            found = pattern.search(path.read_text(encoding="utf-8"))
            assert found is None, f"{path.name} references {found.group(0)}"


@pytest.mark.db
class TestAgentFailure:
    def test_a_failed_agent_leaves_the_deterministic_reason(
        self, persisted_sim, db_factory, settings
    ) -> None:
        """Prose is not load-bearing."""
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)

        review = run_maintenance_review(
            sim,
            factory=db_factory,
            settings=settings,
            llm=FailingProvider(LLMCallError("gemini down")),
        )

        d1 = next(r for r in review.assessed if r.drone_id == "D1")
        assert d1.recommended is True
        assert d1.produced_by == "deterministic"
        assert "3 communication failures" in d1.reason


@pytest.mark.db
class TestCurrentStateWins:
    """Section 23. History recommends; live state is still the truth."""

    def test_the_review_does_not_rewrite_telemetry(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3)
        sim.get_drone("D1").battery = 73.0
        battery = sim.get_drone("D1").battery
        coordinates = sim.get_drone("D1").coordinates

        run_maintenance_review(sim, factory=db_factory, settings=settings)

        assert sim.get_drone("D1").battery == pytest.approx(battery)
        assert sim.get_drone("D1").coordinates == coordinates

    def test_the_review_does_not_touch_mission_state(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        raise_incidents(sim, db_factory, count=3, drone_id="D2")
        sim.assign_mission("M001", "D1")   # D1 is clean; the history is D2's
        sim.start_mission("M001")
        sim.advance_mission("M001", 55.0)
        before = (
            sim.get_mission("M001").status,
            sim.get_mission("M001").progress,
            sim.get_mission("M001").assigned_drone,
        )

        run_maintenance_review(sim, factory=db_factory, settings=settings)

        mission = sim.get_mission("M001")
        assert (mission.status, mission.progress, mission.assigned_drone) == before

    def test_stale_evidence_does_not_make_a_grounded_drone_available(
        self, persisted_sim, db_factory, settings
    ) -> None:
        sim, _ = persisted_sim
        sim.flag_maintenance("D4", reason="flagged by an engineer")

        run_maintenance_review(sim, factory=db_factory, settings=settings)

        assert sim.get_drone("D4").status is DroneStatus.MAINTENANCE_REQUIRED


class TestSeparateFromIncidentResponse:
    """Sections 2 and 29: the incident graph is untouched."""

    def test_no_maintenance_node_exists_in_the_graph(self, sim) -> None:
        from app.graph import build_workflow

        _, graph = build_workflow(sim)
        nodes = set(graph.get_graph().nodes)

        assert not {n for n in nodes if "maintenance" in n.lower()}

    def test_the_incident_path_is_unchanged(self, sim) -> None:
        from app.graph import build_workflow

        _, graph = build_workflow(sim)
        edges = {(e.source, e.target) for e in graph.get_graph().edges}

        assert ("perception_agent", "decision_agent") in edges
        assert ("decision_agent", "safety_engine") in edges

    def test_running_an_incident_calls_no_review(self, sim) -> None:
        """Maintenance is periodic, not event-driven."""
        from app.graph import build_workflow, run_incident

        sim.assign_mission("M001", "D1")
        sim.start_mission("M001")
        sim.get_drone("D1").battery = 28.0
        incident = scan_for_incidents(sim)[0]
        ctx, graph = build_workflow(sim, execute_actions=False)

        final = run_incident(ctx, incident, graph=graph)

        visited = {t.node for t in final["trace"]}
        assert not {n for n in visited if "maintenance" in n}

    def test_the_review_is_a_plain_callable(self) -> None:
        """Section 15: no scheduler, no broker, no orchestration system."""
        import inspect

        assert inspect.isfunction(run_maintenance_review)

    def test_no_scheduler_dependency_was_added(self) -> None:
        requirements = (
            Path(__file__).resolve().parents[1] / "requirements.txt"
        ).read_text(encoding="utf-8").lower()

        for banned in ("celery", "airflow", "apscheduler", "rq==", "dramatiq", "prefect"):
            assert banned not in requirements

    def test_maintenance_uses_no_vector_store(self) -> None:
        """Section 28: structured history stays in PostgreSQL."""
        root = Path(__file__).resolve().parents[1] / "app/maintenance"
        for path in root.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            assert "pinecone" not in source.lower()
            assert "app.rag" not in source


# ---------------------------------------------------------------------------
# J. The complete daily-review scenario  (section 16)
# ---------------------------------------------------------------------------


@pytest.mark.db
class TestEndToEnd:
    def test_the_daily_review_scenario(self, persisted_sim, db_factory, settings) -> None:
        """Three link losses, a flag, an exclusion, a fix, and eligibility back.

            history -> review -> recommendation -> event -> constraint
            -> resolution -> eligible again

        The whole arc in one test, because each step is only meaningful in
        terms of the next.
        """
        sim, _ = persisted_sim
        sim.get_drone("D5").battery = 100.0   # so step 5 has a real alternative

        # 1. A healthy fleet warrants nothing.
        assert run_maintenance_review(sim, factory=db_factory, settings=settings).flagged == []

        # 2. D1 loses its link three times.
        ids = raise_incidents(sim, db_factory, count=3)

        # 3. The daily review picks it up, explainably.
        review = run_maintenance_review(sim, factory=db_factory, settings=settings)
        d1 = next(r for r in review.assessed if r.drone_id == "D1")

        assert review.flagged == ["D1"]
        assert d1.recommended is True
        assert set(d1.incident_ids) == set(ids)
        assert "3 communication failures" in d1.reason

        # 4. It is on file, with its evidence.
        with UnitOfWork(db_factory) as uow:
            event = uow.maintenance.latest_open("D1")
        assert event.evidence["incident_ids"] == sorted(ids)

        # 5. And it is out of the running for new work.
        constraint = MaintenanceConstraint(db_factory, settings=settings)
        sim.assign_mission("M001", "D2")
        sim.start_mission("M001")
        incident = communication_lost(sim, "D2")
        ctx = WorkflowContext(sim=sim, maintenance=constraint)
        viable = {c.drone_id for c in scored_candidates(ctx, incident) if c.is_viable}

        assert "D1" not in viable
        assert viable                       # the fleet still has options

        # 6. An engineer looks at it, and it comes back.
        resolve_maintenance(sim, "D1", factory=db_factory, constraint=constraint)

        assert sim.get_drone("D1").status is DroneStatus.AVAILABLE
        assert constraint.grounded_reason("D1") is None

        # 7. The evidence survives the fix.
        with UnitOfWork(db_factory) as uow:
            history = uow.maintenance.history("D1")
        assert len(history) == 1
        assert history[0].resolved_at is not None
        assert history[0].evidence["incident_ids"] == sorted(ids)
