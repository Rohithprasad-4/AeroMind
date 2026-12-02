"""PHASE 10 — the vision model, behind one small interface.

The Phase 4 :class:`~app.llm.provider.LLMProvider` takes a system prompt, a
user prompt and a schema. It has no way to carry an image, and widening it
would mean every text-only agent grew a parameter it never uses. So vision
gets its own interface — the same shape, one argument wider — and nothing
outside this module imports a vision SDK or knows which implementation is in
use.

The errors are deliberately the same family as the text provider's, because
the failure modes are the same and the graph already knows how to contain
them: a configuration problem, a call that failed, and an answer that did not
validate are three different things and stay three different things.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.vision.frames import ImageFrame

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class VisionError(RuntimeError):
    """Base for every vision failure. Never swallowed silently."""


class VisionConfigurationError(VisionError):
    """No model is configured, or the configuration cannot be used."""


class VisionCallError(VisionError):
    """The call failed: timeout, transport, rate limit, refusal."""

    def __init__(self, message: str, *, attempts: int = 1) -> None:
        super().__init__(message)
        self.attempts = attempts


class VisionResponseError(VisionError):
    """The model answered, and the answer was not usable."""


class VisionProvider(Protocol):
    """What the visual analyst needs from a vision model. Nothing more."""

    name: str
    model: str

    def observe(
        self,
        *,
        system: str,
        user: str,
        frame: ImageFrame,
        schema: type[T],
    ) -> T:
        """Return an instance of ``schema``, or raise a :class:`VisionError`.

        Implementations must never return ``None`` and never return a
        partially-filled object: either the schema validated, or it raised.
        """
        ...


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------


class GeminiVision:
    """Gemini's multimodal endpoint, via ``langchain-google-genai``.

    The same package Phase 4 already pins, so Phase 10 adds no dependency. The
    import is inside ``__init__`` for the same reason it is there: this module
    must import on a machine that has never installed the Google packages, and
    the whole test suite runs on such a machine.

    ``GEMINI_VISION_MODEL`` is a separate setting from ``LLM_MODEL`` because
    they are separate choices. A deployment may want a cheaper model doing the
    looking than the one doing the reasoning.
    """

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout: float = 30.0,
        max_retries: int = 1,
    ) -> None:
        if not api_key:
            raise VisionConfigurationError(
                "No API key for the vision provider. Set VISION_API_KEY (or "
                "LLM_API_KEY / GEMINI_API_KEY) in the environment — never in code."
            )
        if not model:
            raise VisionConfigurationError("No GEMINI_VISION_MODEL configured.")

        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise VisionConfigurationError(
                "langchain-google-genai is not installed. It is pinned in "
                "requirements.txt."
            ) from exc

        self.model = model
        self._timeout = timeout
        self._max_retries = max_retries
        self._client = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
            timeout=timeout,
            max_retries=0,  # retried here, so the attempt count is ours to report
        )

    def observe(
        self,
        *,
        system: str,
        user: str,
        frame: ImageFrame,
        schema: type[T],
    ) -> T:
        import base64

        encoded = base64.b64encode(frame.content).decode("ascii")
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": user},
                {
                    "type": "image_url",
                    "image_url": f"data:{frame.media_type};base64,{encoded}",
                },
            ],
        }
        structured = self._client.with_structured_output(schema)

        last: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 2):
            try:
                answer = structured.invoke([{"role": "system", "content": system}, message])
            except Exception as exc:  # noqa: BLE001 - classified below
                last = exc
                if not _is_retryable(exc) or attempt > self._max_retries:
                    raise VisionCallError(str(exc), attempts=attempt) from exc
                logger.warning("vision: attempt %d failed (%s); retrying", attempt, exc)
                time.sleep(0.2 * attempt)
                continue

            if answer is None:
                raise VisionResponseError(f"{self.model} returned no structured answer.")
            try:
                return schema.model_validate(answer, from_attributes=True)
            except ValidationError as exc:
                raise VisionResponseError(f"vision response failed validation: {exc}") from exc

        raise VisionCallError(str(last), attempts=self._max_retries + 1)  # pragma: no cover


# The same classification the text provider uses, and for the same reason: a
# rate limit is worth retrying and a bad key is not.
_RETRYABLE = ("429", "rate limit", "deadline", "timeout", "503", "unavailable",
              "connection", "resource exhausted")


def _is_retryable(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _RETRYABLE)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

VISION_PROVIDERS = {"gemini": GeminiVision}


def resolved_vision_key(settings: Settings) -> str:
    """VISION_API_KEY, falling back to the LLM's key."""
    return settings.vision_api_key or settings.resolved_llm_api_key


def build_vision_provider(settings: Optional[Settings] = None) -> VisionProvider:
    """The configured vision provider, or raise."""
    settings = settings or get_settings()
    name = (settings.vision_provider or "").strip().lower()

    if name not in VISION_PROVIDERS:
        raise VisionConfigurationError(
            f"Unknown VISION_PROVIDER {settings.vision_provider!r}. "
            f"Supported: {sorted(VISION_PROVIDERS)}."
        )

    return VISION_PROVIDERS[name](
        api_key=resolved_vision_key(settings),
        model=settings.gemini_vision_model,
        temperature=settings.vision_temperature,
        timeout=settings.vision_timeout_seconds,
        max_retries=settings.vision_max_retries,
    )


def try_build_vision_provider(settings: Optional[Settings] = None) -> Optional[VisionProvider]:
    """The provider, or ``None`` when one is not configured.

    ``None`` is a supported mode and not an error: incidents that would have
    been looked at are simply not looked at, perception works from telemetry,
    and the observation records that no model was available. It is how the
    test suite and the offline demos run.
    """
    settings = settings or get_settings()
    if not settings.vision_enabled:
        logger.info("visual analysis is disabled")
        return None
    if not resolved_vision_key(settings):
        logger.info("no vision API key configured; visual analysis is off")
        return None
    try:
        return build_vision_provider(settings)
    except VisionConfigurationError as exc:
        logger.warning("vision is configured but unusable: %s", exc)
        return None
