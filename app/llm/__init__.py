"""PHASE 4 — LLM access.

    from app.llm import try_build_provider
    provider = try_build_provider()      # None when no key is configured

Agents depend on the :class:`~app.llm.provider.LLMProvider` protocol, never on
an SDK. Configuration comes from the environment through ``app.config``; no key
is ever read from source.
"""

from app.llm.provider import (
    GeminiProvider,
    LLMCallError,
    LLMConfigurationError,
    LLMError,
    LLMProvider,
    LLMResponseError,
    build_provider,
    is_retryable,
    try_build_provider,
)

__all__ = [
    "GeminiProvider",
    "LLMCallError",
    "LLMConfigurationError",
    "LLMError",
    "LLMProvider",
    "LLMResponseError",
    "build_provider",
    "is_retryable",
    "try_build_provider",
]
