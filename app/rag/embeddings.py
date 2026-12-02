"""PHASE 8 — turning text into vectors, behind one small interface.

Two implementations, and the reason for both is the same as in
:mod:`app.llm.provider`: the test suite and the offline demos must run with no
key, no network and no vendor SDK installed, while production uses a real
embedding model.

* :class:`GeminiEmbeddings` calls Google's embedding endpoint. The SDK import
  is inside ``__init__`` so importing this module costs nothing.
* :class:`HashingEmbeddings` is a deterministic bag-of-words projection
  computed locally. It is not a language model and makes no claim to be one —
  but it is a real vector space in which passages that share operational
  vocabulary score higher than passages that do not, which is enough for the
  retrieval pipeline to be exercised end to end offline.

Nothing outside this module imports an embedding SDK, and nothing outside it
knows which implementation is in use.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Optional, Protocol, Sequence

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# Words that appear in nearly every operational document and therefore carry
# no signal about which one to retrieve. Deliberately short: an aggressive stop
# list would start removing the operational vocabulary the corpus is made of.
STOPWORDS = frozenset(
    """
    a an and are as at be been by can do does for from has have if in into is it
    its may must not of on or should so than that the their then there these this
    to until up use used when which while will with within without
    """.split()
)


class EmbeddingError(RuntimeError):
    """Embedding could not be produced. Never swallowed silently."""


class EmbeddingProvider(Protocol):
    """What the RAG pipeline needs from an embedding model. Nothing more."""

    name: str
    model: str
    dimension: int
    default_threshold: float
    """Below this similarity a match is noise, in *this* vector space.

    It belongs to the provider because it is a property of the embedding, not
    of the application: a lexical projection and a semantic model do not put
    "clearly relevant" at the same number.
    """

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents. One vector per input, in order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query.

        Separate from :meth:`embed` because several providers — Gemini among
        them — distinguish a document from a query and produce better matches
        when told which is which.
        """
        ...


# ---------------------------------------------------------------------------
# Local, deterministic
# ---------------------------------------------------------------------------


class HashingEmbeddings:
    """A deterministic hashed bag-of-words projection. No network, no key.

    Each token is hashed to a coordinate and accumulated with a sub-linear
    weight, then the vector is L2-normalised so that a dot product is a cosine
    similarity. Two passages about battery reserves land near each other
    because they use the same words; a passage about GNSS does not.

    What it is good for: exercising the whole pipeline — chunking, upsert,
    query, threshold, citation — deterministically and offline, which is what
    the tests and the demo need. What it is not: semantic. It cannot match
    "link loss" to "communication failure" unless the words overlap, and a
    production index should use a real embedding model.
    """

    name = "hashing"
    # Lexical overlap between a one-sentence question and a paragraph of prose
    # rarely exceeds ~0.35 even when they are plainly about the same thing, so
    # the floor sits well below a semantic model's. Measured against the
    # bundled corpus, not guessed: the right document scores 0.14-0.27 and the
    # nearest wrong one 0.08-0.10.
    default_threshold = 0.12

    def __init__(self, *, dimension: int = 768, model: str = "hashing-v1") -> None:
        if dimension < 8:
            raise EmbeddingError(f"dimension {dimension} is too small to be useful.")
        self.dimension = dimension
        self.model = model

    # -- the interface ------------------------------------------------------

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    # -- internals ----------------------------------------------------------

    def _vector(self, text: str) -> list[float]:
        counts: dict[int, float] = {}
        for token in self._tokens(text):
            index, sign = self._bucket(token)
            counts[index] = counts.get(index, 0.0) + sign

        vector = [0.0] * self.dimension
        for index, weight in counts.items():
            if weight == 0.0:
                # Two different tokens hashed to the same coordinate with
                # opposite signs and cancelled exactly. That is the signed-
                # hashing trick working; the coordinate carries no information.
                continue
            # Sub-linear in term frequency: a word repeated eight times is not
            # eight times as informative, and without this a long section about
            # one topic swamps a short precise one.
            vector[index] = math.copysign(1.0 + math.log(abs(weight)), weight)

        return self._normalise(vector)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [t for t in TOKEN_PATTERN.findall(text.lower()) if t not in STOPWORDS]

    def _bucket(self, token: str) -> tuple[int, float]:
        """Hash a token to a coordinate and a sign.

        The sign is the standard signed-hashing trick: it makes collisions
        cancel on average instead of always adding, so unrelated words that
        happen to share a bucket do not inflate similarity.
        """
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % self.dimension
        sign = 1.0 if digest[4] & 1 else -1.0
        return index, sign

    @staticmethod
    def _normalise(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            # An empty or all-stopword passage. Returning zeros rather than
            # faking a direction: it will simply match nothing.
            return vector
        return [value / norm for value in vector]


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------


class GeminiEmbeddings:
    """Google's embedding model, via ``langchain-google-genai``.

    Already pinned in requirements for the Phase 4 provider, so Phase 8 adds no
    dependency. The import stays inside ``__init__`` for the same reason it
    does in :class:`app.llm.provider.GeminiProvider`: this module must import
    on a machine that has never installed the Google packages.
    """

    name = "gemini"
    # Semantic embeddings put unrelated text around 0.5-0.6 and genuinely
    # related text above 0.7, so the floor has to be much higher here than for
    # the lexical projection above.
    default_threshold = 0.65

    def __init__(self, *, api_key: str, model: str, dimension: int) -> None:
        if not api_key:
            raise EmbeddingError(
                "No API key for the embedding provider. Set EMBEDDING_API_KEY "
                "(or LLM_API_KEY / GEMINI_API_KEY) in the environment — never in code."
            )
        if not model:
            raise EmbeddingError("No EMBEDDING_MODEL configured.")

        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise EmbeddingError(
                "langchain-google-genai is not installed. It is pinned in "
                "requirements.txt; install it, or use the local embeddings."
            ) from exc

        self.model = model
        self.dimension = dimension
        self._client = GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            vectors = self._client.embed_documents(list(texts))
        except Exception as exc:  # noqa: BLE001 - surfaced as EmbeddingError
            raise EmbeddingError(f"embedding {len(texts)} passages failed: {exc}") from exc
        self._check(vectors[0] if vectors else [])
        return [list(v) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        try:
            vector = self._client.embed_query(text)
        except Exception as exc:  # noqa: BLE001 - surfaced as EmbeddingError
            raise EmbeddingError(f"embedding the query failed: {exc}") from exc
        self._check(vector)
        return list(vector)

    def _check(self, vector: Sequence[float]) -> None:
        """Fail on the first vector rather than on the hundredth upsert."""
        if vector and len(vector) != self.dimension:
            raise EmbeddingError(
                f"{self.model} returned {len(vector)}-dimensional vectors but "
                f"EMBEDDING_DIMENSION is {self.dimension}. The index and the model "
                "have to agree."
            )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

EMBEDDING_PROVIDERS = {"gemini": GeminiEmbeddings, "hashing": HashingEmbeddings}


def resolved_embedding_key(settings: Settings) -> str:
    """EMBEDDING_API_KEY, falling back to the LLM's key.

    Most deployments use one Google key for both. Keeping a separate setting
    means the two can be split without a code change.
    """
    return settings.embedding_api_key or settings.resolved_llm_api_key


def build_embeddings(settings: Optional[Settings] = None) -> EmbeddingProvider:
    """The configured embedding provider, or raise.

    Mirrors :func:`app.llm.provider.build_provider` deliberately — one pattern
    for every external dependency in this codebase.
    """
    settings = settings or get_settings()
    name = (settings.embedding_provider or "").strip().lower()

    if name == "hashing":
        return HashingEmbeddings(dimension=settings.embedding_dimension)

    if name not in EMBEDDING_PROVIDERS:
        raise EmbeddingError(
            f"Unknown EMBEDDING_PROVIDER {settings.embedding_provider!r}. "
            f"Supported: {sorted(EMBEDDING_PROVIDERS)}."
        )

    return GeminiEmbeddings(
        api_key=resolved_embedding_key(settings),
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
    )


def try_build_embeddings(settings: Optional[Settings] = None) -> Optional[EmbeddingProvider]:
    """The provider, or ``None`` when one is not configured.

    ``None`` means "no knowledge retrieval is available", which is a supported
    mode: the decision agent reasons from structured state alone and records
    that it had no procedure to cite.
    """
    settings = settings or get_settings()
    if (settings.embedding_provider or "").strip().lower() != "hashing" and not (
        resolved_embedding_key(settings)
    ):
        logger.info("no embedding API key configured; knowledge retrieval is off")
        return None
    try:
        return build_embeddings(settings)
    except EmbeddingError as exc:
        logger.warning("embeddings are configured but unusable: %s", exc)
        return None
