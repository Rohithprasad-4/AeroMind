"""PHASE 13 — LangSmith, and the fact that it is optional.

Section 6 is the requirement that shapes this module: AeroMind must work with
``LANGSMITH_TRACING=false``, with no key, and with no network. Unit tests, CI,
the demos and the whole evaluation suite run in exactly that state, so the
default path has to be the one that needs nothing.

The integration is therefore **configuration, not code**. Section 5 asks for
the existing LangChain-compatible mechanism rather than a custom tracing
layer, and the graph already runs through LangGraph — which traces itself when
the SDK's environment variables are set. So there is no tracer here, no
callback handler and no wrapper around the workflow. What this module does is:

* decide whether tracing is on, from :class:`~app.config.Settings`;
* export the environment variables the installed SDK actually reads;
* build the ``tags`` and ``metadata`` that go on the run config.

That last part is the only thing the workflow passes in, and LangGraph forwards
it to the tracer when there is one and ignores it when there is not. Turning
tracing off therefore changes nothing about what the graph computes — which is
section 7, and is checked by running the whole evaluation suite either way.

**Environment names.** The installed ``langsmith`` reads ``LANGSMITH_TRACING``
and falls back to ``LANGCHAIN_TRACING_V2``; the same for ``_API_KEY``,
``_PROJECT`` and ``_ENDPOINT``. Older releases only know the ``LANGCHAIN_``
spelling. :func:`configure_tracing` writes **both**, so the behaviour does not
depend on which version resolved, and ``.env.example`` documents the current
names as primary.

**Privacy.** When tracing is on, the SDK sends prompts and completions to
LangSmith — that is what it is for, and it is the one place Phase 13 moves
data off the machine. ``LANGSMITH_HIDE_INPUTS`` / ``LANGSMITH_HIDE_OUTPUTS``
are exported from settings so a deployment can turn that off, and the README
says plainly what leaves the process.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from app.observability.context import current

logger = logging.getLogger(__name__)

# Tags every AeroMind run carries, so a shared LangSmith project can be
# filtered down to this system. Section 9.
BASE_TAGS = ("aeromind", "incident-response", "simulation")

# Optional tags, added when the run actually involved that capability. A tag
# for something that did not happen is worse than no tag.
CAPABILITY_TAGS = {
    "vision": "vlm",
    "knowledge": "rag",
    "memory": "memory",
    "maintenance": "maintenance",
}


def tracing_enabled(settings: Optional[Any] = None) -> bool:
    """Whether LangSmith tracing is switched on *and* usable.

    Both halves matter. ``LANGSMITH_TRACING=true`` with no API key would have
    the SDK attempt an upload on every run and fail on every run, turning a
    missing credential into a flood of warnings — so a missing key means off,
    reported once, and the application carries on with structured logs.
    """
    if settings is None:
        from app.config import get_settings

        settings = get_settings()

    if not getattr(settings, "langsmith_tracing_enabled", False):
        return False

    if not getattr(settings, "resolved_langsmith_api_key", ""):
        logger.warning(
            "LangSmith tracing is enabled but no API key is configured; "
            "continuing with structured logs only"
        )
        return False

    return True


def configure_tracing(settings: Optional[Any] = None) -> bool:
    """Export the SDK's environment variables. Returns whether tracing is on.

    Idempotent, and safe to call when tracing is off: it then makes sure the
    tracing flag is explicitly ``false`` rather than leaving whatever was in
    the environment, so a stray ``LANGCHAIN_TRACING_V2=true`` in someone's
    shell cannot switch on uploads that the application's own configuration
    says are off.
    """
    if settings is None:
        from app.config import get_settings

        settings = get_settings()

    enabled = tracing_enabled(settings)

    # Written in both spellings: the installed SDK prefers LANGSMITH_*, older
    # releases only know LANGCHAIN_*, and a pinned-but-not-installed version
    # should not decide whether tracing works.
    _export("TRACING", "true" if enabled else "false", legacy="TRACING_V2")

    if not enabled:
        return False

    _export("API_KEY", settings.resolved_langsmith_api_key)
    _export("PROJECT", getattr(settings, "resolved_langsmith_project", "aeromind"))

    endpoint = getattr(settings, "langsmith_endpoint", "") or ""
    if endpoint:
        _export("ENDPOINT", endpoint)

    if getattr(settings, "langsmith_hide_inputs", False):
        os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
    if getattr(settings, "langsmith_hide_outputs", False):
        os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"

    logger.info(
        "LangSmith tracing enabled for project %r",
        getattr(settings, "resolved_langsmith_project", "aeromind"),
    )
    return True


def _export(name: str, value: str, *, legacy: Optional[str] = None) -> None:
    """Write one setting under both namespaces the SDK might read."""
    os.environ[f"LANGSMITH_{name}"] = value
    os.environ[f"LANGCHAIN_{legacy or name}"] = value


# ---------------------------------------------------------------------------
# What goes on a run
# ---------------------------------------------------------------------------


def trace_tags(ctx: Optional[Any] = None, *, extra: Optional[list[str]] = None) -> list[str]:
    """Tags for this run: the base three, plus whatever was switched on.

    ``ctx`` is a :class:`~app.graph.nodes.WorkflowContext`, duck-typed. Reading
    its optional capability fields is how a run that used the VLM gets a
    ``vlm`` tag and a run that did not does not.
    """
    tags = list(BASE_TAGS)
    if ctx is not None:
        for attribute, tag in CAPABILITY_TAGS.items():
            if getattr(ctx, attribute, None) is not None:
                tags.append(tag)
        if getattr(ctx, "llm", None) is None:
            tags.append("deterministic")
    tags.extend(extra or [])
    return sorted(set(tags))


def trace_metadata(
    ctx: Optional[Any] = None,
    *,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Metadata for this run — the correlation identifiers and the environment.

    Section 9, and section 32's warning read literally: identifiers and flags,
    never content. There is no prompt here, no document text, no telemetry and
    no credential — a LangSmith project is a third-party system and what goes
    into it should be the same thing that goes into a log line.
    """
    metadata: dict[str, Any] = {"environment": "simulation", "system": "aeromind"}

    context = current()
    if context is not None:
        metadata.update(context.as_fields())

    if ctx is not None:
        metadata["decision_mode"] = "agent" if getattr(ctx, "llm", None) else "deterministic"
        metadata["executes_actions"] = bool(getattr(ctx, "execute_actions", False))

    metadata.update(extra or {})
    return metadata


def run_config(
    ctx: Optional[Any] = None,
    *,
    run_name: Optional[str] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """The tracing half of a LangGraph invoke config.

    Merged into the existing ``thread_config`` rather than replacing it.
    LangGraph forwards these keys to its tracer when one is active and ignores
    them otherwise, which is why this is safe to attach unconditionally and
    why tracing-disabled runs are byte-identical.
    """
    config: dict[str, Any] = {
        "tags": trace_tags(ctx, extra=tags),
        "metadata": trace_metadata(ctx, extra=metadata),
    }
    if run_name:
        config["run_name"] = run_name
    return config
