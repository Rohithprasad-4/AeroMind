"""Fleet reliability: the fault that is nobody's emergency and everybody's problem.

    python scripts/phase11_demo.py

A drone that loses its link once is an incident. The same drone losing it three
times is not three incidents — it is an airframe someone should look at, and
nothing in Phases 1-10 notices that, because every one of them reasons about
the incident in front of it.

Six scenes on one fleet:

    1  A HEALTHY FLEET     the review runs and recommends nothing. Over-flagging
                           would ground an operation, so this is the case worth
                           demonstrating first.
    2  A PATTERN EMERGES   D1 loses its link three times. The review reads the
                           history, fires one signal, and writes a recommendation
                           with the counts that produced it.
    3  A DRONE IN THE AIR  D5 earns the same finding mid-mission. It is recorded
                           and the mission is left alone — a reliability finding
                           is not an emergency.
    4  THE NEXT ASSIGNMENT D5 lands, charges, and is skipped anyway —
                           deterministically, by a database row, before any
                           scoring happens.
    5  A MODEL DISAGREES   an LLM says "D1 is fine, keep flying it". D1 stays
                           grounded. The prose changes; the decision does not.
    6  RESOLUTION          an engineer signs it off. Eligibility returns; the
                           evidence stays.

Scenes 3 and 4 are the pair worth reading: a drone that cannot be grounded
mid-flight is exactly why the fleet constraint exists alongside the simulator's
own maintenance flag.

Needs PostgreSQL, because maintenance history is what the whole phase reasons
over and a demo against an in-memory stub would prove nothing. No API key: the
policy is ordinary Python, and scene 5's model is a scripted stand-in.

    docker compose up -d postgres && python scripts/init_db.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.maintenance import MaintenanceVerdict  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.graph.nodes import WorkflowContext, scored_candidates  # noqa: E402
from app.llm.fake import ScriptedProvider  # noqa: E402
from app.maintenance import (  # noqa: E402
    MaintenanceConstraint,
    resolve_maintenance,
    run_maintenance_review,
)
from sqlalchemy import text  # noqa: E402

from app.memory.persistence import StatePersister  # noqa: E402
from app.memory.repository import clear_all  # noqa: E402
from app.memory.session import UnitOfWork, get_session_factory  # noqa: E402
from app.simulator.events import communication_lost  # noqa: E402
from app.simulator.models import IncidentSeverity, IncidentType  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402

SEP = "=" * 78


def rule(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def show(review) -> None:
    print(f"  {review.summary()}")
    for recommendation in review.assessed:
        mark = "!!" if recommendation.recommended else "  "
        fired = len(recommendation.fired_signals)
        print(
            f"  {mark} {recommendation.drone_id}  "
            f"{recommendation.severity.value:<8} "
            f"{fired} signal(s) fired"
        )


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


def lose_the_link(sim, factory, drone_id: str, times: int) -> list[str]:
    """Conclude `times` communication incidents on one drone, hours apart.

    Written through Phase 9's incident memory exactly as a real run would
    write it: the review reads concluded history, so an incident that was
    never resolved is not evidence of anything yet.
    """
    ids = []
    for _ in range(times):
        sim.advance_clock(90)
        incident = communication_lost(sim, drone_id)
        with UnitOfWork(factory) as uow:
            uow.memory.remember(
                incident_id=incident.id,
                incident_type=IncidentType.COMMUNICATION_LOST,
                severity=IncidentSeverity.CRITICAL,
                drone_id=drone_id,
                proposed_action="RETURN_TO_SAFE_LOCATION",
                executed_action="RETURN_TO_SAFE_LOCATION",
                outcome="EXECUTED",
                outcome_summary="link recovered after return",
                created_at=incident.detected_at,
            )
        ids.append(incident.id)
    return ids


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------


def scene_healthy(sim, factory, settings) -> None:
    rule("1  A HEALTHY FLEET — the review recommends nothing")

    review = run_maintenance_review(sim, factory=factory, settings=settings)
    show(review)

    print()
    print("  Five drones, no history, nothing flagged. An over-eager maintenance")
    print("  system grounds a fleet, and that is the easier mistake to make.")


def scene_pattern(sim, factory, settings) -> list[str]:
    rule("2  A PATTERN EMERGES — D1 loses its link three times")

    ids = lose_the_link(sim, factory, "D1", times=3)
    print(f"  Recorded: {', '.join(ids)}")
    print("  Each one was handled at the time. None of them was a failure.")
    print()

    review = run_maintenance_review(sim, factory=factory, settings=settings)
    show(review)

    d1 = next(r for r in review.assessed if r.drone_id == "D1")
    print()
    print("  Why:")
    print(f"    {d1.reason}")
    print()
    print("  On what evidence:")
    for signal in d1.signals:
        mark = "fired" if signal.fired else "     "
        print(
            f"    {mark}  {signal.name:<34} "
            f"{signal.observations} of {signal.threshold} in {signal.window_days}d"
        )
    print()
    print(f"  Confidence {d1.confidence:.2f}, decided by: {d1.produced_by}")
    print("  No model was consulted. Nothing was predicted. Every number above")
    print("  is a count of something that already happened.")

    with UnitOfWork(factory) as uow:
        row = uow.maintenance.latest_open("D1")
    print()
    print(f"  Persisted: maintenance_events #{row.id}  "
          f"status={row.status}  severity={row.severity}")
    print(f"  Evidence payload carries {len(row.evidence['incident_ids'])} incident ids.")

    return ids


def scene_in_the_air(sim, factory, settings) -> None:
    """The case the constraint exists for: a drone that could not be flagged."""
    rule("3  A DRONE IN THE AIR — recorded, but not pulled out of the sky")

    sim.get_drone("D5").battery = 100.0
    sim.assign_mission("M002", "D5")
    sim.start_mission("M002")
    sim.advance_mission("M002", 45.0)
    print("  D5 is 45% of the way through M002 — and has its own history:")

    lose_the_link(sim, factory, "D5", times=3)
    review = run_maintenance_review(sim, factory=factory, settings=settings)

    mission = sim.get_mission("M002")
    d5 = next(r for r in review.assessed if r.drone_id == "D5")
    print(f"  {review.summary()}")
    print()
    print(f"  recommended        : {d5.recommended}")
    print(f"  flagged now        : {'D5' in review.flagged}")
    print(f"  flagging deferred  : {d5.deferred_flagging}")
    print(f"  D5 status          : {sim.get_drone('D5').status.value}")
    print(f"  M002               : {mission.status.value} at {mission.progress:.0f}%")
    print()
    print("  The mission was not cancelled and the drone was not grounded. A")
    print("  reliability finding is not an emergency: whether an aircraft is safe")
    print("  right now is the safety engine's question, and it was not asked.")


def scene_next_assignment(sim, factory, settings) -> MaintenanceConstraint:
    rule("4  THE NEXT ASSIGNMENT — and now it bites")

    sim.complete_mission("M002")
    dock = sim.main_dock
    sim.move_drone("D5", dock.coordinates)          # it flew home
    sim.charge_battery("D5", 180, site_id=dock.id)  # and went on the pad
    print(f"  M002 finished. D5 is {sim.get_drone('D5').status.value} again, at "
          f"{sim.get_drone('D5').battery:.0f}% battery, and every hard gate in the")
    print("  simulator now says it is perfectly assignable.")
    print()

    sim.assign_mission("M001", "D2")
    sim.start_mission("M001")
    incident = communication_lost(sim, "D2")
    print("  D2 is flying M001 and has just gone quiet. Who takes over?")
    print()

    constraint = MaintenanceConstraint(factory, settings=settings)
    for ctx, label in (
        (WorkflowContext(sim=sim), "without the maintenance constraint"),
        (WorkflowContext(sim=sim, maintenance=constraint), "with it"),
    ):
        viable = [c.drone_id for c in scored_candidates(ctx, incident) if c.is_viable]
        print(f"  {label:<36} viable: {', '.join(viable) or 'none'}")

    ctx = WorkflowContext(sim=sim, maintenance=constraint)
    d5 = next(c for c in scored_candidates(ctx, incident) if c.drone_id == "D5")
    print()
    print("  D5 is disqualified, and this is the only thing doing it:")
    print(f"    {d5.disqualified_because}")
    print()
    print("  A dictionary lookup against a persisted row, applied before every")
    print("  other gate. No model is asked, and none could answer differently.")
    print("  D1, grounded back in scene 2, never reaches this gate at all — the")
    print("  simulator dropped it from the pool the moment it was flagged.")
    print()
    print("  Which leaves this incident with no replacement at all, and that is")
    print("  the honest cost of the phase rather than a bug in it: holding two")
    print("  airframes back is a decision with consequences, and the workflow")
    print("  escalates to a human instead of quietly flying a drone it was just")
    print("  told not to trust.")

    return constraint


def scene_model_disagrees(sim, factory, settings, constraint) -> None:
    rule("5  A MODEL DISAGREES — and it does not matter")

    provider = ScriptedProvider(
        [
            MaintenanceVerdict(
                reason="D1 looks fine to me. Keep flying it, no inspection needed.",
                subsystem=None,
                confidence=1.0,
                reasoning="Three dropouts in a month is within normal variation.",
            )
        ]
    )

    deterministic = run_maintenance_review(
        sim, factory=factory, settings=settings, drone_ids=["D1"]
    ).assessed[0]
    explained = run_maintenance_review(
        sim, factory=factory, settings=settings, llm=provider, drone_ids=["D1"]
    ).assessed[0]

    print("  The model was asked to explain the finding, and argued with it:")
    print(f"    \"{explained.reason}\"")
    print()
    print(f"  recommended : {explained.recommended}")
    print(f"  severity    : {explained.severity.value}")
    print(f"  grounded    : {constraint.grounded_reason('D1') is not None}")
    print()
    print("  The prose changed. The decision did not, because MaintenanceVerdict")
    print("  has no field in which to overturn it — no `recommended`, no")
    print("  `severity`, no drone id. The boundary holds by construction rather")
    print("  than by a check that could be forgotten.")
    print()
    print("  Confidence, which the model *is* allowed to speak to:")
    print(f"    deterministic {deterministic.confidence:.2f}   "
          f"model 1.00   kept {explained.confidence:.2f}")
    print("  It may lower it when the evidence looks thin to it. It cannot raise")
    print("  it: no model is entitled to be more certain about a count than the")
    print("  arithmetic that produced it.")


def scene_resolution(sim, factory, constraint) -> None:
    rule("6  AN ENGINEER LOOKS AT IT — eligibility comes back, history does not go")

    closed = resolve_maintenance(sim, "D1", factory=factory, constraint=constraint)
    print(f"  Resolved {closed} recommendation(s).")
    print(f"  D1 status      : {sim.get_drone('D1').status.value}")
    print(f"  Still grounded : {constraint.grounded_reason('D1') is not None}")

    with UnitOfWork(factory) as uow:
        history = uow.maintenance.history("D1")
    print()
    print(f"  maintenance_events rows for D1: {len(history)}")
    for row in history:
        print(f"    #{row.id}  {row.status:<12} resolved_at={row.resolved_at}")
    print()
    print("  The row was closed, not deleted. If D1 starts dropping its link")
    print("  again next month, this is what makes it the second time.")


# ---------------------------------------------------------------------------


def main() -> None:
    settings = get_settings()

    # The preflight reads the two tables this phase reasons over rather than
    # issuing SELECT 1. A reachable database with no schema would otherwise
    # pass, and the review — which treats an unreadable history as "nothing
    # happened" so that one bad drone cannot break a fleet-wide pass — would
    # report a clean bill of health it had not actually established.
    try:
        factory = get_session_factory(settings)
        with UnitOfWork(factory) as uow:
            uow.session.execute(text("SELECT 1 FROM incident_memory LIMIT 1"))
            uow.session.execute(text("SELECT 1 FROM maintenance_events LIMIT 1"))
    except Exception as exc:  # noqa: BLE001 - reported plainly, not a stack trace
        print("This demo needs PostgreSQL with the schema applied: maintenance")
        print("reasons over stored history, and cannot be demonstrated without it.")
        print(f"  {type(exc).__name__}: {exc}")
        print("\n  docker compose up -d postgres")
        print("  python scripts/init_db.py")
        raise SystemExit(1)

    # A clean slate, so the demo tells the same story every time.
    session = factory()
    clear_all(session)
    session.commit()
    session.close()

    sim = build_default_world(settings=settings)
    StatePersister(factory).attach(sim)

    print(SEP)
    print("AeroMind Phase 11 — Fleet Maintenance and Reliability")
    print(SEP)
    print("  Incident response asks : is this drone safe right now?")
    print("  Maintenance asks       : should this drone fly the next mission?")
    print()
    print("  Different question, different timescale, different place. This runs")
    print("  outside the incident graph, over history rather than live state, and")
    print("  it adds no node to Phases 1-10.")

    scene_healthy(sim, factory, settings)
    scene_pattern(sim, factory, settings)
    scene_in_the_air(sim, factory, settings)
    constraint = scene_next_assignment(sim, factory, settings)
    scene_model_disagrees(sim, factory, settings, constraint)
    scene_resolution(sim, factory, constraint)

    rule("Summary")
    print("  HEALTHY FLEET     nothing recommended, nothing grounded")
    print("  THREE DROPOUTS    one signal fired, one row written, counts included")
    print("  A DRONE IN FLIGHT recommendation recorded, mission left alone")
    print("  NEXT ASSIGNMENT   skipped deterministically, before any scoring")
    print("  A MODEL OBJECTS   prose changed, decision unchanged")
    print("  RESOLUTION        eligibility restored, evidence retained")
    print()
    print("  Nothing here was predicted, and no mission was interrupted. Two")
    print("  drones were held back by two different mechanisms: D1 by the")
    print("  simulator, because it could be grounded; D5 by the constraint,")
    print("  because it could not.")


if __name__ == "__main__":
    main()
