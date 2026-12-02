"""PHASE 8 — the vector store, behind one small interface.

:class:`PineconeStore` is the real one. :class:`InMemoryStore` is a complete,
deterministic implementation of the same interface that the tests and the
offline demo use — not a stub with a ``pass`` in it, but exact cosine search
over vectors held in a dict, so a test that exercises top-k, thresholds and
metadata round-tripping is exercising the real pipeline.

The interface is deliberately tiny: ensure an index exists, upsert vectors,
query for the nearest. No Pinecone type escapes this module, so nothing
downstream has to change if the store does.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """The store could not be reached or could not accept what it was given."""


@dataclass(frozen=True)
class VectorRecord:
    """One vector on its way into the store."""

    id: str
    values: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VectorMatch:
    """One result on its way out. Plain data, never an SDK object."""

    id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore(Protocol):
    """What the RAG pipeline needs from a vector database."""

    name: str
    namespace: str

    def ensure_index(self, dimension: int) -> None:
        """Make sure an index of this dimension exists. Never recreate one."""
        ...

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        """Write vectors by id, replacing any with the same id. Returns the count."""
        ...

    def query(self, vector: Sequence[float], *, top_k: int) -> list[VectorMatch]:
        """The nearest ``top_k`` vectors, best first."""
        ...

    def count(self) -> int:
        """How many vectors are in this namespace."""
        ...


# ---------------------------------------------------------------------------
# In memory
# ---------------------------------------------------------------------------


class InMemoryStore:
    """Exact cosine search over a dict. Deterministic, offline, no credentials.

    Used by the entire test suite and by the offline demo. Because ids are
    deterministic, re-ingesting the same corpus overwrites rather than
    duplicates — the same property the Pinecone path relies on, exercised for
    real in every test run rather than assumed.
    """

    name = "memory"

    def __init__(self, *, namespace: str = "operational-knowledge") -> None:
        self.namespace = namespace
        self._vectors: dict[str, VectorRecord] = {}
        self._dimension: Optional[int] = None

    def ensure_index(self, dimension: int) -> None:
        if self._dimension is not None and self._dimension != dimension:
            raise VectorStoreError(
                f"this store holds {self._dimension}-dimensional vectors; "
                f"refusing to mix in {dimension}-dimensional ones."
            )
        self._dimension = dimension

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        for record in records:
            if self._dimension is not None and len(record.values) != self._dimension:
                raise VectorStoreError(
                    f"vector {record.id} has {len(record.values)} dimensions, "
                    f"expected {self._dimension}."
                )
            self._vectors[record.id] = record
        return len(records)

    def query(self, vector: Sequence[float], *, top_k: int) -> list[VectorMatch]:
        scored = [
            VectorMatch(id=record.id, score=_cosine(vector, record.values), metadata=record.metadata)
            for record in self._vectors.values()
        ]
        # Sorted by score, then by id: two chunks that score identically must
        # come back in the same order every run, or the demo output changes
        # between runs for no reason.
        scored.sort(key=lambda m: (-m.score, m.id))
        return scored[:top_k]

    def count(self) -> int:
        return len(self._vectors)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity, clamped to [-1, 1] against floating-point drift."""
    if len(a) != len(b):
        raise VectorStoreError(f"cannot compare a {len(a)}-vector with a {len(b)}-vector.")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


# ---------------------------------------------------------------------------
# Pinecone
# ---------------------------------------------------------------------------


class PineconeStore:
    """Pinecone, via the client already pinned in requirements.

    The SDK import is inside ``__init__``, so this module imports on a machine
    that has never installed ``pinecone-client`` — which is every machine
    running the test suite.
    """

    name = "pinecone"

    def __init__(
        self,
        *,
        api_key: str,
        index_name: str,
        namespace: str,
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        if not api_key:
            raise VectorStoreError(
                "No PINECONE_API_KEY. Set it in the environment — never in code."
            )
        if not index_name:
            raise VectorStoreError("No PINECONE_INDEX configured.")

        try:
            from pinecone import Pinecone
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise VectorStoreError(
                "pinecone-client is not installed. It is pinned in requirements.txt."
            ) from exc

        self.index_name = index_name
        self.namespace = namespace
        self._cloud = cloud
        self._region = region
        self._client = Pinecone(api_key=api_key)
        self._index = None

    # -- the interface ------------------------------------------------------

    def ensure_index(self, dimension: int) -> None:
        """Create the index only if it is absent, and never recreate it.

        Section 8 of the brief is explicit about this. Dropping and rebuilding
        on every run would make ingestion destructive, and an index shared with
        anything else would lose whatever else was in it.
        """
        existing = {index["name"] for index in self._client.list_indexes()}

        if self.index_name not in existing:
            from pinecone import ServerlessSpec

            logger.info(
                "creating Pinecone index %s (dimension=%d, metric=cosine)",
                self.index_name,
                dimension,
            )
            self._client.create_index(
                name=self.index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self._cloud, region=self._region),
            )
        else:
            logger.info("Pinecone index %s already exists; leaving it alone", self.index_name)

        self._index = self._client.Index(self.index_name)
        self._check_dimension(dimension)

    def _check_dimension(self, dimension: int) -> None:
        """An index built at another dimension cannot take these vectors.

        Checked once, up front, rather than discovered one rejected upsert at
        a time — and never by silently recreating the index, which would throw
        away whatever is already in it.
        """
        try:
            described = self._client.describe_index(self.index_name)
            actual = int(described["dimension"])
        except Exception as exc:  # noqa: BLE001 - surfaced as VectorStoreError
            raise VectorStoreError(f"could not describe index {self.index_name}: {exc}") from exc

        if actual != dimension:
            raise VectorStoreError(
                f"index {self.index_name} has dimension {actual} but the embedding "
                f"model produces {dimension}. Point EMBEDDING_MODEL at a matching "
                "model, or use a different PINECONE_INDEX — this will not silently "
                "recreate the index."
            )

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        if self._index is None:
            raise VectorStoreError("ensure_index() must run before upsert().")
        payload = [
            {"id": r.id, "values": list(r.values), "metadata": dict(r.metadata)} for r in records
        ]
        try:
            self._index.upsert(vectors=payload, namespace=self.namespace)
        except Exception as exc:  # noqa: BLE001 - surfaced as VectorStoreError
            raise VectorStoreError(f"upsert of {len(records)} vectors failed: {exc}") from exc
        return len(records)

    def query(self, vector: Sequence[float], *, top_k: int) -> list[VectorMatch]:
        index = self._index or self._client.Index(self.index_name)
        try:
            response = index.query(
                vector=list(vector),
                top_k=top_k,
                namespace=self.namespace,
                include_metadata=True,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as VectorStoreError
            raise VectorStoreError(f"query failed: {exc}") from exc

        return [
            VectorMatch(
                id=str(match["id"]),
                score=float(match["score"]),
                metadata=dict(match.get("metadata") or {}),
            )
            for match in response.get("matches", [])
        ]

    def count(self) -> int:
        index = self._index or self._client.Index(self.index_name)
        try:
            stats = index.describe_index_stats()
        except Exception as exc:  # noqa: BLE001 - surfaced as VectorStoreError
            raise VectorStoreError(f"could not read index stats: {exc}") from exc
        namespaces = stats.get("namespaces") or {}
        return int((namespaces.get(self.namespace) or {}).get("vector_count", 0))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def build_store(settings: Optional[Settings] = None) -> VectorStore:
    """The configured store, or raise.

    With no ``PINECONE_API_KEY`` this raises rather than quietly returning the
    in-memory store: an ingestion run that thinks it wrote to Pinecone and
    actually wrote to a dict that disappears is worse than one that stops.
    """
    settings = settings or get_settings()
    if not settings.pinecone_api_key:
        raise VectorStoreError(
            "No PINECONE_API_KEY configured. Set it in the environment to use "
            "Pinecone, or pass an InMemoryStore explicitly for offline work."
        )
    return PineconeStore(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        namespace=settings.pinecone_namespace,
        region=settings.pinecone_environment,
    )


def try_build_store(settings: Optional[Settings] = None) -> Optional[VectorStore]:
    """The store, or ``None`` when Pinecone is not configured."""
    settings = settings or get_settings()
    if not settings.pinecone_api_key:
        logger.info("no Pinecone API key configured; knowledge retrieval is off")
        return None
    try:
        return build_store(settings)
    except VectorStoreError as exc:
        logger.warning("Pinecone is configured but unusable: %s", exc)
        return None
