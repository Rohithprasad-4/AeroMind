"""PHASE 8 — retrieval for the decision agent.

One question: "what do the operational procedures say about this situation?"

The query is built from the incident and live state — incident type, severity,
mission status and priority — not from a dump of telemetry and not from a
generic "tell me about drones". A focused question retrieves the battery SOP;
a sensor dump retrieves noise.

Three properties this module is responsible for:

**Knowledge, never state.** What comes back describes procedure. The current
battery, the mission's progress and which drones are available come from the
simulator and PostgreSQL, and a retrieved passage cannot change any of them —
there is no write path from here to anywhere. A document that says "return to
dock below the configured threshold" tells the agent *what to do*; what the
battery actually is remains a fact about the world.

**Nothing is fabricated.** Below the configured score a match is dropped. If
nothing clears the bar, retrieval returns empty and says so, and the decision
agent reasons from structured state alone. An empty result is a correct answer.

**Failure is not fatal.** If the store or the embedding model is unreachable,
:meth:`KnowledgeRetriever.retrieve` records the problem and returns an empty
context. A missing procedure should make the system more cautious, never stop
it recovering an aircraft.
"""

from __future__ import annotations

import logging
from itertools import zip_longest
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.graph.state import PerceptionOutput, RetrievedDocument
from app.rag.embeddings import EmbeddingError, EmbeddingProvider, try_build_embeddings
from app.rag.store import VectorMatch, VectorStore, VectorStoreError, try_build_store
from app.simulator.models import Incident, Mission
from app.simulator.simulator import DroneSimulator

logger = logging.getLogger(__name__)


class KnowledgeContext(BaseModel):
    """The outcome of one retrieval. Structured, never a bare list.

    Carries the query that was asked and the threshold it was judged against,
    so a decision can be reviewed later without re-running it — and so "no
    procedure applied" is distinguishable from "retrieval was never attempted".
    """

    query: str = ""
    results: list[RetrievedDocument] = Field(default_factory=list)
    considered: int = Field(default=0, description="Matches before the threshold was applied.")
    threshold: float = 0.0
    available: bool = Field(
        default=True,
        description="False when the index or the embedding model could not be reached.",
    )
    note: str = ""

    @property
    def found(self) -> bool:
        return bool(self.results)

    @property
    def sources(self) -> list[str]:
        """The distinct documents behind this context, in the order retrieved."""
        seen: list[str] = []
        for result in self.results:
            if result.source not in seen:
                seen.append(result.source)
        return seen

    def as_facts(self) -> list[dict]:
        """The shape handed to the decision agent.

        Structured data with a named source and a score — not prose pasted
        into a prompt. The agent receives it as one more JSON field among the
        analyses, which is what keeps it legible as *data* rather than as
        further instructions (section 17).
        """
        return [
            {
                "source": result.source,
                "section": result.section,
                "relevance": round(result.score, 3),
                "text": result.text,
            }
            for result in self.results
        ]

    def render(self) -> str:
        """The human-readable block, for the demo and the dashboard."""
        if not self.results:
            return "RETRIEVED OPERATIONAL KNOWLEDGE\n\n  (none above the relevance threshold)"

        blocks = ["RETRIEVED OPERATIONAL KNOWLEDGE"]
        for result in self.results:
            blocks.append(
                f"\nSource: {result.source}  ({result.section})"
                f"\nRelevance: {result.score:.2f}\n\n{result.text}"
            )
        return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Query construction
# ---------------------------------------------------------------------------


def build_query(
    incident: Incident,
    *,
    perception: Optional[PerceptionOutput] = None,
) -> str:
    """The incident's own question, assembled from real state.

    Section 14: the query comes from the structured state, not from a generic
    prompt. Perception's revised severity is preferred over the raw event's
    when it is available, because that is the system's best current reading.

    Nothing is invented here, and nothing about the mission is included — that
    is :func:`build_mission_query`'s job, for the reason set out there.
    """
    incident_type = (perception.incident_type if perception else incident.type).value
    severity = (perception.severity if perception else incident.severity).value

    subject = incident_type.replace("_", " ").lower()
    return (
        f"{subject}: what operational procedure applies to a {subject} "
        f"at {severity.lower()} severity?"
    )


def build_mission_query(mission: Mission) -> str:
    """The second question an incident raises: what happens to the work?

    Kept separate from :func:`build_query` rather than bolted onto it, because
    they are different questions with different answers — "what do we do about
    a link loss" lives in one document and "what happens to a high-priority
    mission that stops at 70%" lives in another. Asking both in one sentence
    retrieves whichever document the shared words happen to favour, which in
    practice is the mission handbook every time, whatever the incident was.
    """
    return (
        f"{mission.priority.value.lower()}-priority mission {mission.status.value.lower()} "
        f"at {mission.progress:.0f}% complete: handover, checkpoint and "
        "mission continuity requirements?"
    )


# ---------------------------------------------------------------------------
# The retriever
# ---------------------------------------------------------------------------


class KnowledgeRetriever:
    """Embeds a query, searches the index, and filters what comes back.

    Holds a store and an embedding provider, both injected. It has no
    simulator, no repository and no tools — the only thing it can do is read.
    """

    def __init__(
        self,
        store: VectorStore,
        embeddings: EmbeddingProvider,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.settings = settings or get_settings()

    @property
    def threshold(self) -> float:
        """The configured floor, or the embedding provider's own.

        RAG_SCORE_THRESHOLD wins when it is set. Otherwise the provider
        decides, because the number means nothing without knowing which vector
        space it is measured in.
        """
        if self.settings.rag_score_threshold is not None:
            return self.settings.rag_score_threshold
        return getattr(self.embeddings, "default_threshold", 0.25)

    # -- the interface ------------------------------------------------------

    def retrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> KnowledgeContext:
        """Top-k passages above the relevance threshold, as structured results."""
        top_k = top_k if top_k is not None else self.settings.rag_top_k
        threshold = threshold if threshold is not None else self.threshold

        logger.info("retrieval: top_k=%d threshold=%.2f query=%r", top_k, threshold, query)

        try:
            vector = self.embeddings.embed_query(query)
            matches = self.store.query(vector, top_k=top_k)
        except (EmbeddingError, VectorStoreError) as exc:
            # Retrieval failing is not the run failing. The decision agent
            # continues on structured state alone, and this note is what tells
            # a reviewer afterwards that it had no procedure to cite.
            logger.warning("retrieval unavailable: %s", exc)
            return KnowledgeContext(
                query=query,
                threshold=threshold,
                available=False,
                note=f"Knowledge retrieval was unavailable: {exc}",
            )

        kept = [m for m in matches if m.score >= threshold]
        results = [_to_document(match) for match in kept]

        logger.info(
            "retrieval: %d matches, %d above threshold, sources=%s",
            len(matches),
            len(kept),
            [r.source for r in results] or "none",
        )

        return KnowledgeContext(
            query=query,
            results=results,
            considered=len(matches),
            threshold=threshold,
            note=(
                ""
                if results
                else "No operational document scored above the relevance threshold."
            ),
        )

    def for_incident(
        self,
        sim: DroneSimulator,
        incident: Incident,
        *,
        perception: Optional[PerceptionOutput] = None,
    ) -> KnowledgeContext:
        """Build the query from live state, then retrieve.

        The simulator is read to find the mission behind the incident — and
        only read. This is the one place the retriever touches live state, and
        it does so to *ask a better question*, never to answer one.
        """
        mission = (
            sim.get_mission(incident.mission_id)
            if incident.mission_id and incident.mission_id in sim.missions
            else None
        )
        incident_query = build_query(incident, perception=perception)

        if mission is None:
            return self.retrieve(incident_query)

        # Two questions, two searches, merged. The incident's own procedure
        # comes first and keeps the larger share of the budget; the mission
        # continuity question fills the rest.
        primary = self.retrieve(incident_query)
        secondary = self.retrieve(build_mission_query(mission))
        return _merge(primary, secondary, top_k=self.settings.rag_top_k)


def _merge(primary: KnowledgeContext, secondary: KnowledgeContext, *, top_k: int) -> KnowledgeContext:
    """Interleave two retrievals, primary first, de-duplicated.

    Deliberately **not** a sort by score. The two questions are scored in the
    same vector space but are not competing for the same slot: the mission
    handbook reliably scores higher than any incident SOP, because a mission
    query and a mission document share far more vocabulary than an incident
    query and a terse procedure. Sorting the union would hand every slot to
    the mission documents and the incident's own procedure would never appear
    — which is precisely the failure this split was introduced to fix.

    Taking alternately from each guarantees the incident's procedure is
    present whenever anything cleared the threshold for it. A chunk that
    answers both questions appears once, carrying the better of its two
    scores.
    """
    kept: list[RetrievedDocument] = []
    seen: set[str] = set()

    best_scores: dict[str, float] = {}
    for result in [*primary.results, *secondary.results]:
        best_scores[result.chunk_id] = max(
            best_scores.get(result.chunk_id, result.score), result.score
        )

    for a, b in zip_longest(primary.results, secondary.results):
        for result in (a, b):
            if result is None or result.chunk_id in seen or len(kept) >= top_k:
                continue
            seen.add(result.chunk_id)
            result.score = best_scores[result.chunk_id]
            kept.append(result)
        if len(kept) >= top_k:
            break

    return KnowledgeContext(
        query=f"{primary.query} | {secondary.query}",
        results=kept,
        considered=primary.considered + secondary.considered,
        threshold=primary.threshold,
        available=primary.available and secondary.available,
        note=(
            ""
            if kept
            else "No operational document scored above the relevance threshold."
        ),
    )


def _to_document(match: VectorMatch) -> RetrievedDocument:
    """One Pinecone match as the project's own contract.

    No SDK object travels beyond :mod:`app.rag.store`, and no match reaches the
    decision agent without a source attached — a passage nobody can trace back
    to a file is not evidence.
    """
    meta = match.metadata
    return RetrievedDocument(
        doc_id=str(meta.get("document_id", "")),
        title=str(meta.get("title", "")),
        text=str(meta.get("text", "")),
        score=match.score,
        chunk_id=str(meta.get("chunk_id", match.id)),
        section=str(meta.get("section", "")),
        source=str(meta.get("source", "")),
        topic=str(meta.get("topic", "")),
        metadata={k: v for k, v in meta.items() if k != "text"},
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def build_retriever(
    *,
    store: VectorStore,
    embeddings: EmbeddingProvider,
    settings: Optional[Settings] = None,
) -> KnowledgeRetriever:
    """A retriever over an explicitly supplied store and embedding provider."""
    return KnowledgeRetriever(store, embeddings, settings=settings)


def try_build_retriever(settings: Optional[Settings] = None) -> Optional[KnowledgeRetriever]:
    """The configured retriever, or ``None`` when RAG is not set up.

    ``None`` is a supported mode and not an error: the workflow runs without a
    knowledge node at all, exactly as it did in Phase 7, and the decision agent
    reasons from structured state.
    """
    settings = settings or get_settings()
    store = try_build_store(settings)
    if store is None:
        return None
    embeddings = try_build_embeddings(settings)
    if embeddings is None:
        return None
    return KnowledgeRetriever(store, embeddings, settings=settings)


def offline_retriever(settings: Optional[Settings] = None) -> KnowledgeRetriever:
    """A fully working retriever with no credentials and no network.

    Ingests the bundled corpus into an in-memory store using local embeddings.
    This is what the demo uses, and what makes the Phase 8 tests exercise the
    real pipeline rather than a mock of it.
    """
    from app.rag.embeddings import HashingEmbeddings
    from app.rag.ingest import ingest
    from app.rag.store import InMemoryStore

    settings = settings or get_settings()
    store = InMemoryStore(namespace=settings.pinecone_namespace)
    embeddings = HashingEmbeddings(dimension=settings.embedding_dimension)
    ingest(store=store, embeddings=embeddings, settings=settings)
    return KnowledgeRetriever(store, embeddings, settings=settings)
