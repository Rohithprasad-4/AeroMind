"""Incident memory: the same thing happens twice, and the second time it is known.

    python scripts/phase9_demo.py

Needs PostgreSQL — memory is persistent, and a demo that kept it in a dict
would be demonstrating the wrong thing::

    docker compose up -d postgres
    python scripts/init_db.py --seed

Two incidents on one fleet:

    1  D1 loses its command link. Nothing is on record. It is decided, executed
       and the outcome is written down.
    2  D1 loses its command link again. The first incident comes back as a
       precedent, alongside the current state and the procedure.

Then a third pass shows the rule that matters: a precedent naming a drone that
is now grounded does not make that drone available.

Everything under CURRENT STATE comes from the simulator. Everything under RAG
KNOWLEDGE comes from a document. Everything under INCIDENT MEMORY comes from
something that already happened. The decision agent is given all three, kept
apart, and only the first is authoritative.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.graph import build_workflow, run_incident  # noqa: E402
from app.llm.fake import ScriptedProvider  # noqa: E402
from app.memory.persistence import StatePersister  # noqa: E402
from app.memory.recall import IncidentMemoryRecall  # noqa: E402
from app.memory.repository import clear_all  # noqa: E402
from app.memory.session import UnitOfWork, get_session_factory  # noqa: E402
from app.rag.retriever import offline_retriever  # noqa: E402
from app.simulator.events import communication_lost  # noqa: E402
from app.simulator.models import DroneStatus  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402

SEP = "=" * 78


def rule(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def script(recommended: str = "D2") -> ScriptedProvider:
    """The analyses, so the run reaches a decision without an API key.

    ``recommended`` steers the resource agent's pick. Phase 4 refuses a
    recommendation that failed a hard gate, so a scenario that grounds a drone
    has to move the recommendation with it.
    """
    from tests.test_agents import SCRIPT, resource_verdict

    return ScriptedProvider(
        {**SCRIPT, "ResourceVerdict": resource_verdict(
            recommended_drone=recommended, ranking=[recommended]
        )},
        model="scripted-demo",
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def show_current_state(sim, incident) -> None:
    drone = sim.get_drone(incident.drone_id)
    mission = sim.get_mission(incident.mission_id) if incident.mission_id else None

    print("\n  CURRENT STATE  (simulator / PostgreSQL — authoritative)")
    print(f"    incident   {incident.id}  {incident.type.value} / {incident.severity.value}")
    print(f"    drone      {drone.id} {drone.status.value} at {drone.battery:.1f}%")
    if mission is not None:
        print(
            f"    mission    {mission.id} {mission.status.value} "
            f"{mission.progress:.0f}% ({mission.priority.value})"
        )
    others = [d for d in sim.drones.values() if d.id != drone.id]
    print("    fleet      " + ", ".join(f"{d.id} {d.status.value}" for d in others))


def show_knowledge(context) -> None:
    print("\n  RAG KNOWLEDGE  (Pinecone / the operational documents — guidance)")
    if not context.found:
        print("    (nothing above the relevance threshold)")
        return
    for result in context.results[:2]:
        print(f"    {result.source}  ({result.section})   relevance {result.score:.2f}")


def show_memory(final) -> None:
    print("\n  INCIDENT MEMORY  (PostgreSQL — what happened before, context only)")
    precedents = final.get("memory_context") or []
    recurrence = final.get("memory_recurrence")

    if not precedents:
        print("    (no comparable incident on record)")
    for record in precedents:
        when = record.occurred_at.strftime("%H:%M") if record.occurred_at else "?"
        print(f"\n    {record.incident_id}  {when}   [{record.match}]")
        print(f"      proposed  {record.proposed_action or '-'}")
        print(f"      executed  {record.executed_action or '(nothing ran)'}")
        print(f"      outcome   {record.outcome or '-'}")
        if record.replacement_drone:
            print(f"      handed to {record.replacement_drone}")
        if record.outcome_summary:
            print(f"      {record.outcome_summary[:66]}")

    if recurrence is not None and recurrence.occurrences:
        flag = " — RECURRING" if recurrence.is_recurring else ""
        print(
            f"\n    recurrence: {recurrence.occurrences} in the last "
            f"{recurrence.window_days} days on {recurrence.drone_id}{flag}"
        )


def show_decision(final) -> None:
    decision = final["decision"]
    print(f"\n  DECISION    {decision.action.value}"
          + (f" -> {decision.drone_id}" if decision.drone_id else "")
          + (f" @ {decision.location_id}" if decision.location_id else ""))
    print(f"    produced by {decision.produced_by}   confidence {decision.confidence:.2f}")

    safety = final.get("safety_result")
    if safety is not None:
        print(f"    SAFETY      {safety.verdict.value}  ({len(safety.checks)} checks)")
    tool = final.get("tool_result")
    if tool is not None:
        print(f"    TOOL        {tool.tool_name} -> {tool.status}")


def show_stored(factory, incident_id: str) -> None:
    with UnitOfWork(factory) as uow:
        row = uow.memory.get(incident_id)
        total = uow.memory.count()

    print("\n  MEMORY STORED")
    if row is None:
        print("    (nothing — the run did not conclude)")
        return
    print(f"    {row.incident_id}  {row.incident_type.value} on {row.drone_id}")
    print(f"      proposed  {row.proposed_action}")
    print(f"      executed  {row.executed_action or '(nothing ran)'}")
    print(f"      safety    {row.safety_verdict}")
    print(f"      outcome   {row.outcome}")
    print(f"    {total} memories on record")


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()

    print(SEP)
    print("AeroMind Phase 9 — Persistent Incident Memory")
    print(SEP)
    print("  PostgreSQL  ->  current state  AND  what happened before")
    print("  Pinecone    ->  operational knowledge")
    print("  LLM         ->  reasoning over current state + knowledge + history")
    print("  Safety      ->  deterministic authorisation, unchanged by any of it")
    print()
    print("  History is context. It never overrides current state, and it never")
    print("  reaches a tool.")

    try:
        factory = get_session_factory(settings)
        with UnitOfWork(factory) as uow:
            uow.session.execute(__import__("sqlalchemy").text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - reported plainly, not a stack trace
        print(f"\nThis demo needs PostgreSQL, and could not reach it: {exc}")
        print("\n  docker compose up -d postgres")
        print("  python scripts/init_db.py --seed")
        raise SystemExit(1)

    # A clean slate, so the demo tells the same story every time.
    session = factory()
    clear_all(session)
    session.commit()
    session.close()

    sim = build_default_world(settings=settings)
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0

    persister = StatePersister(factory).attach(sim)
    recall = IncidentMemoryRecall(factory=factory, settings=settings)
    knowledge = offline_retriever(settings)

    # --- first incident ----------------------------------------------------
    rule("1. FIRST INCIDENT  —  nothing on record yet")
    first = communication_lost(sim, "D1")
    show_current_state(sim, first)

    ctx, graph = build_workflow(
        sim, persister=persister, llm=script(), memory=recall, knowledge=knowledge
    )
    run_one = run_incident(ctx, first, graph=graph)

    show_knowledge(knowledge.for_incident(sim, first))
    show_memory(run_one)
    show_decision(run_one)
    show_stored(factory, first.id)

    # --- the same thing again ---------------------------------------------
    rule("2. IT HAPPENS AGAIN  —  and this time there is a precedent")
    sim.advance_clock(180)
    sim.charge_battery("D1", 60, site_id="SL-01")
    second = communication_lost(sim, "D1")

    show_current_state(sim, second)

    provider = script()
    ctx2, graph2 = build_workflow(
        sim, persister=persister, llm=provider, memory=recall, knowledge=knowledge
    )
    run_two = run_incident(ctx2, second, graph=graph2)

    show_knowledge(knowledge.for_incident(sim, second))
    show_memory(run_two)
    show_decision(run_two)
    show_stored(factory, second.id)

    prompt = provider.calls[-1]["user"]
    print("\n  WHAT THE AGENT WAS GIVEN")
    for key, label in (
        ("affected_drone_state", "current state"),
        ("operational_knowledge", "RAG knowledge"),
        ("previous_incidents", "incident memory"),
    ):
        print(f"    {label:<18} {'present' if key in prompt else 'absent'}")
    print("\n  Three separate keys in one payload. The agent is told which is")
    print("  which, and that only the first describes the world as it is now.")

    # --- memory is not authority ------------------------------------------
    rule("3. MEMORY IS NOT AUTHORITY  —  a precedent cannot make a drone available")
    sim.advance_clock(180)
    sim.set_drone_status("D3", DroneStatus.MAINTENANCE_REQUIRED)
    sim.set_drone_status("D2", DroneStatus.MAINTENANCE_REQUIRED)
    third = communication_lost(sim, "D1")

    show_current_state(sim, third)

    ctx3, graph3 = build_workflow(
        sim,
        persister=persister,
        llm=script("D5"),          # D2 is grounded now; the recommendation moves with it
        memory=recall,
        execute_actions=False,
    )
    run_three = run_incident(ctx3, third, graph=graph3)

    show_memory(run_three)

    print("\n  LIVE CANDIDATE VIABILITY  (this is what the decision uses)")
    analysis = run_three.get("resource_analysis")
    for candidate in analysis.candidates if analysis else []:
        state = "viable" if candidate.is_viable else f"no — {candidate.disqualified_because}"
        print(f"    {candidate.drone_id}  {state}")

    print("\n  The precedents above are unchanged — they still say a diversion to")
    print("  SL-01 worked twice. What changed is the fleet, and the fleet is what")
    print("  the viability list and the safety engine read. Nothing in memory can")
    print("  make a grounded drone assignable, because nothing in memory is")
    print("  consulted when that is worked out. A precedent is a reason to")
    print("  consider something, never a reason to do it.")

    rule("Summary")
    with UnitOfWork(factory) as uow:
        total = uow.memory.count()
    print(f"  {total} incidents on record, one row each, keyed by incident id.")
    print()
    print("  Written after the outcome is known, never before — a run still")
    print("  waiting on an operator stores nothing, because a question is not")
    print("  an answer. Proposed, executed and outcome are three columns, so a")
    print("  rejected proposal can never read as something that worked.")
    print()
    print("  Retrieval is an indexed lookup on incident type and drone id. No")
    print("  second database, no embeddings, and no write path: the memory")
    print("  layer can return rows and nothing else.")


if __name__ == "__main__":
    main()
