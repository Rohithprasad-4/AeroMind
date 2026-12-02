"""PHASE 13 — observability: logs, correlation, and optional LangSmith traces.

    from app.observability import correlate, event, setup_logging

    setup_logging()                                  # once, at an entry point
    with correlate(incident_id="INC-0001"):
        event(logger, "node.completed", node="safety_engine", verdict="APPROVED")

One question to answer: **what happened inside AeroMind during this incident?**

Three pieces, in the order they matter:

    context.py     one run_id, minted once, carried implicitly
    logs.py        structured records, rendered as text or JSON
    fields.py      what each node contributes to its event
    tracing.py     LangSmith, when it is switched on
    redaction.py   what never reaches a log

**Passive by construction.** Nothing in this package is consulted by a
decision. The safety engine, the tool layer, RAG, memory, the VLM and
maintenance are not edited by this phase at all — the node wrapper in
``app.graph.nodes.traced`` already sees every node's input and output, so one
seam describes all of them. Turning tracing on or off changes what is
recorded and nothing about what is computed; the evaluation suite is run both
ways to show it.

**Offline is the default.** No key, no network, no LangSmith account. Tracing
is opt-in through ``LANGSMITH_TRACING=true``, and a missing credential
degrades to structured logging with one warning rather than a failure.
"""

from app.observability.context import (
    RunContext,
    context_for_incident,
    correlate,
    current,
    current_fields,
    new_evaluation_run_id,
    new_run_id,
    reset_context,
    set_context,
)
from app.observability.fields import level_for, node_fields
from app.observability.logs import (
    FIELDS_ATTR,
    CorrelationFilter,
    JsonFormatter,
    TextFormatter,
    build_formatter,
    event,
    reenable_application_loggers,
    setup_logging,
)
from app.observability.redaction import (
    REDACTED,
    is_bulk,
    is_sensitive,
    sanitise,
    sanitise_arguments,
)
from app.observability.tracing import (
    BASE_TAGS,
    configure_tracing,
    run_config,
    trace_metadata,
    trace_tags,
    tracing_enabled,
)

__all__ = [
    "BASE_TAGS",
    "CorrelationFilter",
    "FIELDS_ATTR",
    "JsonFormatter",
    "REDACTED",
    "RunContext",
    "TextFormatter",
    "build_formatter",
    "configure_tracing",
    "context_for_incident",
    "correlate",
    "current",
    "current_fields",
    "event",
    "is_bulk",
    "is_sensitive",
    "level_for",
    "new_evaluation_run_id",
    "new_run_id",
    "node_fields",
    "reenable_application_loggers",
    "reset_context",
    "run_config",
    "sanitise",
    "sanitise_arguments",
    "set_context",
    "setup_logging",
    "trace_metadata",
    "trace_tags",
    "tracing_enabled",
]
