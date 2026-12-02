"""PHASE 8 — build the operational knowledge index.

    documents (app/rag/documents/*.md) -> chunk -> embed -> Pinecone

Run once, as a script::

    python -m app.rag.ingest --dry-run      # local embeddings, no network
    python -m app.rag.ingest                # the configured provider and index

Four small steps, each usable on its own and each tested on its own:
loading and chunking live in :mod:`app.rag.documents_loader`, embedding behind
:mod:`app.rag.embeddings`, and the store behind :mod:`app.rag.store`. This
module is the orchestration and nothing else — there is no giant ``ingest()``
that reads files, calls an SDK and writes vectors in one function.

**Re-running is safe.** Chunk ids are derived from the document id and the
chunk's position, so the second run overwrites the vectors the first run wrote
rather than adding a second copy of the corpus. The index is created only when
it is absent, and its dimension is checked rather than assumed — nothing here
deletes an index or touches a vector it did not write.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.rag.documents_loader import (
    DOCUMENTS_DIR,
    KnowledgeChunk,
    chunk_documents,
    load_documents,
)
from app.rag.embeddings import EmbeddingProvider, build_embeddings
from app.rag.store import VectorRecord, VectorStore, build_store

logger = logging.getLogger(__name__)

# Upserted in batches so one oversized request cannot fail the whole run. The
# corpus is ~30 chunks, so this is really about the shape of the code rather
# than about throughput.
BATCH_SIZE = 64


class IngestReport(BaseModel):
    """What one ingestion run did. Returned rather than printed.

    Deliberately a model and not a log line: the demo shows it, a test asserts
    on it, and Phase 12's evaluation will want to record which corpus version
    a run was scored against.
    """

    documents: int = 0
    chunks: int = 0
    vectors_upserted: int = 0
    dimension: int = 0
    index: str = ""
    namespace: str = ""
    embedding_model: str = ""
    chunk_ids: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)

    @property
    def ids_are_unique(self) -> bool:
        """False would mean re-running ingestion duplicates the corpus."""
        return len(self.chunk_ids) == len(set(self.chunk_ids))

    def summary(self) -> str:
        return (
            f"{self.documents} documents -> {self.chunks} chunks -> "
            f"{self.vectors_upserted} vectors in {self.index}/{self.namespace} "
            f"({self.embedding_model}, dim {self.dimension})"
        )


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


def embed_chunks(
    chunks: Sequence[KnowledgeChunk],
    embeddings: EmbeddingProvider,
) -> list[VectorRecord]:
    """One vector per chunk, carrying the chunk's own metadata.

    The chunk's deterministic id becomes the vector's id. That single choice is
    what makes ingestion idempotent, and it is why nothing here needs to delete
    anything first.
    """
    if not chunks:
        return []

    texts = [chunk.text for chunk in chunks]
    logger.info("embedding %d chunks with %s", len(texts), embeddings.model)
    vectors = embeddings.embed(texts)

    if len(vectors) != len(chunks):
        raise ValueError(
            f"embedding returned {len(vectors)} vectors for {len(chunks)} chunks."
        )

    return [
        VectorRecord(id=chunk.chunk_id, values=vector, metadata=chunk.to_metadata())
        for chunk, vector in zip(chunks, vectors)
    ]


def upsert_records(store: VectorStore, records: Sequence[VectorRecord]) -> int:
    """Write the vectors in batches. Returns how many were written."""
    written = 0
    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]
        written += store.upsert(batch)
        logger.info("upserted %d/%d vectors", written, len(records))
    return written


def ingest(
    *,
    store: VectorStore,
    embeddings: EmbeddingProvider,
    directory: Path | str = DOCUMENTS_DIR,
    settings: Optional[Settings] = None,
) -> IngestReport:
    """Load, chunk, embed and upsert the corpus.

    Both the store and the embedding provider are injected rather than built
    here, which is what lets the tests run the real pipeline against an
    in-memory store with local embeddings — no credentials, no network, and no
    separate "test path" through the code that production never exercises.
    """
    settings = settings or get_settings()

    documents = load_documents(directory)
    chunks = chunk_documents(
        documents,
        size=settings.rag_chunk_size,
        overlap=settings.rag_chunk_overlap,
    )
    logger.info("chunked %d documents into %d passages", len(documents), len(chunks))

    store.ensure_index(embeddings.dimension)
    records = embed_chunks(chunks, embeddings)
    written = upsert_records(store, records)

    report = IngestReport(
        documents=len(documents),
        chunks=len(chunks),
        vectors_upserted=written,
        dimension=embeddings.dimension,
        index=getattr(store, "index_name", store.name),
        namespace=store.namespace,
        embedding_model=embeddings.model,
        chunk_ids=[chunk.chunk_id for chunk in chunks],
        sources=sorted({document.source for document in documents}),
    )
    logger.info("ingestion complete: %s", report.summary())
    return report


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the AeroMind knowledge index.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run the whole pipeline against local embeddings and an in-memory "
            "store. No credentials, no network, nothing written to Pinecone."
        ),
    )
    parser.add_argument(
        "--documents",
        default=str(DOCUMENTS_DIR),
        help="Directory of Markdown documents (defaults to the bundled corpus).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")
    settings = get_settings()

    if args.dry_run:
        from app.rag.embeddings import HashingEmbeddings
        from app.rag.store import InMemoryStore

        embeddings: EmbeddingProvider = HashingEmbeddings(
            dimension=settings.embedding_dimension
        )
        store: VectorStore = InMemoryStore(namespace=settings.pinecone_namespace)
        print("DRY RUN — local embeddings, in-memory store, nothing is written to Pinecone.\n")
    else:
        try:
            embeddings = build_embeddings(settings)
            store = build_store(settings)
        except Exception as exc:  # noqa: BLE001 - a configuration problem, reported plainly
            print(f"Cannot ingest: {exc}", file=sys.stderr)
            print(
                "\nSet PINECONE_API_KEY and an embedding key in your environment, "
                "or run with --dry-run.",
                file=sys.stderr,
            )
            return 1

    report = ingest(store=store, embeddings=embeddings, directory=args.documents, settings=settings)

    print(report.summary())
    for source in report.sources:
        print(f"  {source}")
    if not report.ids_are_unique:  # pragma: no cover - would be a chunking bug
        print("WARNING: duplicate chunk ids; re-running would duplicate vectors.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
