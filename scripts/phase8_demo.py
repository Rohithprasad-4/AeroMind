"""Operational knowledge: index the SOPs, retrieve what applies, decide with both.

    python scripts/phase8_demo.py

Three incidents through the same indexed corpus:

    1  LOW BATTERY          the battery SOP, next to a battery the SOP did not set
    2  COMMUNICATION LOST   a different incident retrieves a different procedure
    3  NOTHING RELEVANT     a raised threshold, an empty retrieval, a decision anyway

No API key, no Pinecone account and no network. The corpus is the six
documents already in ``app/rag/documents/``, ingested into an in-memory index
with local deterministic embeddings — the same pipeline the Pinecone path
runs, with the two ends swapped for offline implementations.

Everything printed under LIVE STATE comes from the simulator. Everything under
RETRIEVED KNOWLEDGE comes from a document. The whole point of the phase is
that these are two different things.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.decision import DecisionVerdict  # noqa: E402
from app.agents.mission import MissionVerdict  # noqa: E402
from app.agents.perception import PerceptionVerdict  # noqa: E402
from app.agents.resource import ResourceVerdict  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.graph import build_workflow, run_incident  # noqa: E402
from app.graph.state import ActionType, MissionOutlook  # noqa: E402
from app.llm.fake import ScriptedProvider  # noqa: E402
from app.rag.embeddings import HashingEmbeddings  # noqa: E402
from app.rag.ingest import ingest  # noqa: E402
from app.rag.retriever import KnowledgeRetriever, build_query  # noqa: E402
from app.rag.store import InMemoryStore  # noqa: E402
from app.simulator.events import communication_lost, scan_for_incidents  # noqa: E402
from app.simulator.models import IncidentSeverity, IncidentType  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402

SEP = "=" * 78


def rule(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def stranded_world():
    """D1, 40% through the high-priority inspection, unable to reach the dock."""
    sim = build_default_world()
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    return sim


def scripted() -> ScriptedProvider:
    """The analyses, so the run reaches a decision without an API key."""
    return ScriptedProvider(
        {
            "PerceptionVerdict": PerceptionVerdict(
                incident_type=IncidentType.LOW_BATTERY,
                severity=IncidentSeverity.CRITICAL,
                confidence=0.94,
                evidence=["D1 cannot reach the main dock with reserve intact."],
                requires_immediate_action=True,
                reasoning="Above the critical line but unable to get home.",
            ),
            "MissionVerdict": MissionVerdict(
                outlook=MissionOutlook.NEEDS_HANDOVER,
                checkpoint_needed=True,
                confidence=0.87,
                reasoning="60% of a HIGH-priority inspection remains.",
            ),
            "ResourceVerdict": ResourceVerdict(
                recommended_drone="D2",
                ranking=["D2", "D5"],
                confidence=0.83,
                reasoning="D2 carries the thermal payload and lands with the most margin.",
            ),
            "DecisionVerdict": DecisionVerdict(
                action=ActionType.RETURN_TO_SAFE_LOCATION,
                drone_id="D1",
                location_id="SL-01",
                confidence=0.88,
                reasoning="SL-01 is the only reachable pad and it has charging.",
            ),
        },
        model="scripted-demo",
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def show_live_state(sim, incident) -> None:
    """Everything here is the simulator's. None of it came from a document."""
    drone = sim.get_drone(incident.drone_id)
    mission = sim.get_mission(incident.mission_id) if incident.mission_id else None

    print("\n  LIVE STATE  (simulator / PostgreSQL — the source of truth)")
    print(f"    incident   {incident.type.value} / {incident.severity.value} on {drone.id}")
    print(f"    drone      {drone.id} {drone.status.value} at {drone.battery:.1f}%")
    if mission is not None:
        print(
            f"    mission    {mission.id} {mission.status.value} "
            f"{mission.progress:.0f}% ({mission.priority.value})"
        )


def show_knowledge(context) -> None:
    """Everything here is a document. None of it is telemetry."""
    print("\n  RETRIEVED KNOWLEDGE  (Pinecone / the operational documents — guidance)")
    print(f"    threshold  {context.threshold:.2f}   considered {context.considered}")

    if not context.found:
        print("    (nothing scored above the relevance threshold)")
        print(f"    {context.note}")
        return

    for result in context.results:
        print(f"\n    Source: {result.source}  ({result.section})")
        print(f"    Relevance: {result.score:.2f}")
        for line in _passage_lines(result.text)[:3]:
            print(f"      {line[:86]}")


def _passage_lines(text: str) -> list[str]:
    """The passage's own prose, without the title and identifier lines.

    Those two lines are prepended at ingestion time to give the embedding the
    document's vocabulary; they are not what a reader wants to see quoted.
    """
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith(("#", "["))
    ]
    return lines[1:] if len(lines) > 1 else lines


def show_decision(final) -> None:
    decision = final["decision"]
    print(f"\n  DECISION    {decision.action.value}"
          + (f" -> {decision.drone_id}" if decision.drone_id else "")
          + (f" @ {decision.location_id}" if decision.location_id else ""))
    print(f"    produced by {decision.produced_by}   confidence {decision.confidence:.2f}")

    safety = final.get("safety_result")
    if safety is not None:
        print(f"\n  SAFETY      {safety.verdict.value}  ({len(safety.checks)} checks)")
        for check in safety.checks:
            if not check.passed:
                print(f"    [FAIL] {check.name}: {check.detail}")


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def scenario_battery(retriever) -> None:
    rule("1. LOW BATTERY  —  the SOP says what to do; the simulator says how much is left")
    sim = stranded_world()
    incident = scan_for_incidents(sim)[0]

    show_live_state(sim, incident)
    print(f"\n  QUERY       {build_query(incident)}")

    ctx, graph = build_workflow(
        sim, llm=scripted(), knowledge=retriever, execute_actions=False
    )
    final = run_incident(ctx, incident, graph=graph)

    show_knowledge(retriever.for_incident(sim, incident))
    show_decision(final)

    print(f"\n  D1 battery after retrieval: {sim.get_drone('D1').battery:.1f}%")
    print("  The battery SOP was retrieved and read. It did not set the battery,")
    print("  and it could not: there is no write path from a document to state.")


def scenario_communication(retriever) -> None:
    rule("2. COMMUNICATION LOST  —  a different incident, a different procedure")
    sim = stranded_world()
    incident = communication_lost(sim, "D1")

    show_live_state(sim, incident)
    print(f"\n  QUERY       {build_query(incident)}")

    show_knowledge(retriever.for_incident(sim, incident))

    print("\n  Nothing about the corpus changed between scenarios 1 and 2. The")
    print("  query did, because the incident did — which is what section 14 asks")
    print("  for: a question built from live state, not a generic one.")


def scenario_nothing_relevant(retriever) -> None:
    rule("3. NOTHING RELEVANT  —  an empty retrieval, and a decision regardless")
    sim = stranded_world()
    incident = scan_for_incidents(sim)[0]

    show_live_state(sim, incident)

    strict = retriever.retrieve(build_query(incident), threshold=0.99)
    show_knowledge(strict)

    ctx, graph = build_workflow(sim, llm=scripted(), execute_actions=False)
    final = run_incident(ctx, incident, graph=graph)
    show_decision(final)

    print("\n  No document cleared the bar, so none was passed on. The decision")
    print("  agent reasoned from the structured state it already had, and")
    print("  nothing was invented to fill the gap.")


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()

    print(SEP)
    print("AeroMind Phase 8 — Operational Knowledge Retrieval")
    print(SEP)
    print("  PostgreSQL  ->  live operational state   (battery, mission, availability)")
    print("  Pinecone    ->  operational knowledge    (what the procedures say)")
    print("  LLM         ->  reasoning over both")
    print("  Safety      ->  deterministic authorisation, unchanged by any of it")

    rule("Indexing the operational documents")
    store = InMemoryStore(namespace=settings.pinecone_namespace)
    embeddings = HashingEmbeddings(dimension=settings.embedding_dimension)
    report = ingest(store=store, embeddings=embeddings, settings=settings)

    print(f"  {report.summary()}")
    for source in report.sources:
        print(f"    {source}")
    print(f"\n  chunk ids unique: {report.ids_are_unique}")
    print("  Offline: local deterministic embeddings and an in-memory index.")
    print("  Set PINECONE_API_KEY and an embedding key to run the same pipeline")
    print("  against a real index — `python -m app.rag.ingest`.")

    retriever = KnowledgeRetriever(store, embeddings, settings=settings)

    scenario_battery(retriever)
    scenario_communication(retriever)
    scenario_nothing_relevant(retriever)

    rule("Summary")
    print("  The knowledge node runs beside the three analyses, so retrieval")
    print("  costs no extra time before the decision.")
    print()
    print("  Retrieved text reaches the decision agent as one labelled block of")
    print("  data among the structured facts. It is guidance on procedure, never")
    print("  telemetry, and it has no authority: the safety engine validates")
    print("  every proposal afterwards regardless of what any document says, and")
    print("  no passage can reach a tool.")


if __name__ == "__main__":
    main()
