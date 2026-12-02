"""PHASE 4 — the LLM provider abstraction.

One interface, one implementation. Every agent depends on
:class:`LLMProvider`, never on an SDK, so swapping models or adding a second
provider later is a new class here rather than an edit in three agents.

Deliberately narrow: **one method, and it only returns validated Pydantic
objects.** There is no `complete(prompt) -> str`. Free text would mean parsing,
parsing means a regex, and a regex around a model's prose is how an incident
severity ends up being whatever the model felt like writing that day. If a
future provider cannot do structured output, that is the provider's problem to
solve inside :meth:`structured`, not the agents'.

The error taxonomy matters as much as the happy path. Agents need to
distinguish "this is misconfigured, stop asking" from "the API hiccuped, a
retry might work" from "the model answered but the answer was not usable".
Those get different treatment, so they get different exception types.

Nothing here reads a key from source. Configuration comes from
``app.config.Settings``, which reads the environment.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class LLMError(RuntimeError):
    """Base class, so a caller can catch everything from this layer at once."""


class LLMConfigurationError(LLMError):
    """No key, no model, or an unknown provider.

    Not retryable and not the model's fault. Raised when the provider is
    built, not when it is called, so a misconfiguration surfaces at startup
    rather than in the middle of a recovery.
    """


class LLMCallError(LLMError):
    """The API failed: network, timeout, rate limit, server error.

    Raised after retries are exhausted. ``attempts`` says how many were made,
    which is worth logging when a run is slow rather than broken.
    """

    def __init__(self, message: str, *, attempts: int = 1) -> None:
        super().__init__(message)
        self.attempts = attempts


class LLMResponseError(LLMError):
    """The model answered, but the answer did not fit the schema.

    Kept separate from :class:`LLMCallError` because it means something
    different: the call worked, so retrying the same prompt will probably
    produce the same malformed answer. It is a prompt or schema problem.
    """


# Errors whose text suggests another attempt could succeed. Matched on the
# message because the Gemini client raises several unrelated exception types
# for what is operationally the same "try again shortly".
RETRYABLE_MARKERS = (
    "rate limit",
    "rate_limit",
    "resource exhausted",
    "resource_exhausted",
    "429",
    "timeout",
    "timed out",
    "deadline exceeded",
    "unavailable",
    "503",
    "500",
    "internal error",
    "connection",
)


def is_retryable(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in RETRYABLE_MARKERS)


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------


class LLMProvider(Protocol):
    """What an agent needs from a model. Nothing more."""

    name: str
    model: str

    def structured(self, *, system: str, user: str, schema: type[T]) -> T:
        """Return an instance of ``schema``, or raise an :class:`LLMError`.

        Implementations must never return ``None`` and never return a
        partially-filled object: either the schema validated, or it raised.
        """
        ...


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------


class GeminiProvider:
    """Gemini via ``langchain-google-genai``, already pinned in requirements.

    The SDK import is deliberately inside ``__init__`` rather than at module
    level: the tests use a fake provider and must not need the Google
    packages installed to import this module.
    """

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        temperature: float = 0.1,
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise LLMConfigurationError(
                "No API key. Set LLM_API_KEY (or GEMINI_API_KEY) in your environment; "
                "keys are never read from source."
            )
        if not model:
            raise LLMConfigurationError("No model configured. Set LLM_MODEL.")

        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise LLMConfigurationError(
                "langchain-google-genai is not installed. It is pinned in "
                "requirements.txt: pip install -r requirements.txt"
            ) from exc

        self.model = model
        self.max_retries = max(0, max_retries)
        # Low temperature on purpose. These agents classify and assess; a
        # creative severity rating is not a feature.
        self._client = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
            timeout=timeout,
            max_retries=0,  # retries are handled here, so they can be logged
        )

    def structured(self, *, system: str, user: str, schema: type[T]) -> T:
        """One structured call, with bounded retries on transient failures."""
        bound = self._client.with_structured_output(schema)
        messages = [("system", system), ("human", user)]

        last: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 2):
            try:
                result = bound.invoke(messages)
            except ValidationError as exc:
                # The model answered; the answer did not fit. Retrying the
                # same prompt will very likely fail the same way.
                raise LLMResponseError(
                    f"{self.model} returned a response that failed {schema.__name__} "
                    f"validation: {exc}"
                ) from exc
            except Exception as exc:  # noqa: BLE001 - classified immediately below
                last = exc
                if not is_retryable(exc) or attempt > self.max_retries:
                    raise LLMCallError(
                        f"{self.model} call failed: {type(exc).__name__}: {exc}",
                        attempts=attempt,
                    ) from exc
                backoff = 0.5 * (2 ** (attempt - 1))
                logger.warning(
                    "llm call failed (attempt %d/%d), retrying in %.1fs: %s",
                    attempt,
                    self.max_retries + 1,
                    backoff,
                    exc,
                )
                time.sleep(backoff)
                continue

            if result is None:
                raise LLMResponseError(
                    f"{self.model} returned no structured output for {schema.__name__}."
                )
            if not isinstance(result, schema):
                # with_structured_output can hand back a dict on some paths.
                try:
                    return schema.model_validate(result)
                except ValidationError as exc:
                    raise LLMResponseError(
                        f"{self.model} returned {type(result).__name__} that failed "
                        f"{schema.__name__} validation: {exc}"
                    ) from exc
            return result

        raise LLMCallError(  # pragma: no cover - loop always returns or raises
            f"{self.model} call failed: {last}", attempts=self.max_retries + 1
        )


# ---------------------------------------------------------------------------
# Construction from configuration
# ---------------------------------------------------------------------------

PROVIDERS = {"gemini": GeminiProvider}


def build_provider(settings: Optional[Settings] = None) -> LLMProvider:
    """Build the configured provider, or raise :class:`LLMConfigurationError`.

    Use this when an LLM is required. Use :func:`try_build_provider` when the
    caller can run without one.
    """
    settings = settings or get_settings()
    provider_name = (settings.llm_provider or "").strip().lower()

    if provider_name not in PROVIDERS:
        raise LLMConfigurationError(
            f"Unknown LLM_PROVIDER {settings.llm_provider!r}. "
            f"Supported: {sorted(PROVIDERS)}."
        )

    return PROVIDERS[provider_name](
        api_key=settings.resolved_llm_api_key,
        model=settings.resolved_llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def try_build_provider(settings: Optional[Settings] = None) -> Optional[LLMProvider]:
    """The provider, or ``None`` when one is not configured.

    ``None`` means "run the deterministic path", which is a legitimate mode —
    it is how the test suite and the offline demos work. It does **not** mean
    "an LLM failed"; that raises, and the graph escalates. Keeping those two
    situations distinct is the point of having two constructors.
    """
    settings = settings or get_settings()
    if not settings.resolved_llm_api_key:
        logger.info("no LLM API key configured; agents will run deterministically")
        return None
    try:
        return build_provider(settings)
    except LLMConfigurationError as exc:
        logger.warning("LLM is configured but unusable, running deterministically: %s", exc)
        return None
