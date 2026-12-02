"""PHASE 13 — structured logging that always works.

Two things are wanted at once, and they pull in opposite directions: a human
debugging a demo wants readable lines, and anything ingesting logs wants JSON.
So the fields are attached to the record and the *formatter* decides how they
are rendered:

    LOG_FORMAT=text     22:31:04 INFO  node.completed  graph  run_id=RUN-3f2a…
    LOG_FORMAT=json     {"timestamp":"…","level":"INFO","event":"node.completed",…}

**Correlation comes from a filter, not from the call site.** ``CorrelationFilter``
stamps every record with the current :mod:`~app.observability.context` before
it is formatted. That is what makes correlation work for the twenty-nine
modules this phase never touches: the safety engine's existing
``logger.info`` lines pick up ``run_id`` and ``incident_id`` without a single
edit, because the filter is on the handler rather than in the logger.

**Nothing is configured on import.** :func:`setup_logging` is called by entry
points — the CLI, the demos, a test that wants to assert on output. Importing
this module from library code and having it reach in and reconfigure the root
logger would be rude, and would fight pytest's own capture.

The structured fields survive either way: :func:`event` puts them in the
record's ``extra`` whether or not a handler was ever configured, so a caller
capturing records directly sees them.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from app.observability.context import current_fields
from app.observability.redaction import sanitise

# Where the structured payload is parked on a LogRecord. One attribute rather
# than many, so nothing collides with LogRecord's own names (``message``,
# ``module``, ``args`` and friends are all taken, and stdlib raises on a
# clash rather than warning).
FIELDS_ATTR = "aeromind_fields"

# LogRecord's built-ins, so the JSON formatter can tell "a field somebody
# attached" from "plumbing".
_RESERVED = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message",
    "asctime",
    "taskName",
    FIELDS_ATTR,
}


def _fields_of(record: logging.LogRecord) -> dict[str, Any]:
    """Structured fields on a record, from either attachment route."""
    fields: dict[str, Any] = {}
    attached = getattr(record, FIELDS_ATTR, None)
    if isinstance(attached, Mapping):
        fields.update(attached)
    # Anything passed as extra={...} by code that does not know about event().
    for key, value in record.__dict__.items():
        if key not in _RESERVED and not key.startswith("_"):
            fields.setdefault(key, value)
    return fields


class CorrelationFilter(logging.Filter):
    """Stamp the current run's identifiers onto every record.

    A filter rather than a formatter because filters run on records from
    *every* logger in the process. That is the whole point: modules written in
    Phases 1-12 gain correlation without being edited.

    Never raises and never drops a record — it returns True unconditionally,
    because a log line with no correlation is worth more than no log line.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            correlation = current_fields()
            if correlation:
                existing = getattr(record, FIELDS_ATTR, None)
                merged = dict(correlation)
                if isinstance(existing, Mapping):
                    merged.update(existing)   # an explicit field wins
                setattr(record, FIELDS_ATTR, merged)
        except Exception:  # noqa: BLE001 - never break logging
            pass
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the section 2 fields at the top."""

    def format(self, record: logging.LogRecord) -> str:
        fields = _fields_of(record)
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
        }
        event_name = fields.pop("event", None)
        if event_name:
            payload["event"] = event_name

        payload["message"] = record.getMessage()

        for key in ("run_id", "incident_id", "mission_id", "drone_id", "node", "action", "status"):
            if key in fields:
                payload[key] = fields.pop(key)

        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info).splitlines()[-1]
            payload["error_type"] = getattr(record.exc_info[0], "__name__", "Exception")

        for key, value in sorted(fields.items()):
            payload[key] = sanitise(value, key=key)

        try:
            return json.dumps(payload, default=str, ensure_ascii=False)
        except Exception:  # noqa: BLE001 - a log line must always render
            return json.dumps(
                {"timestamp": payload["timestamp"], "level": payload["level"],
                 "message": record.getMessage(), "logger": record.name}
            )


class TextFormatter(logging.Formatter):
    """Human-readable, with the structured fields appended as key=value."""

    default_time_format = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        fields = _fields_of(record)
        event_name = fields.pop("event", None)

        head = (
            f"{self.formatTime(record, self.default_time_format)} "
            f"{record.levelname:<7} "
            f"{event_name or record.name}"
        )
        body = record.getMessage()

        # run_id first, then the rest alphabetically — a run is what a reader
        # is usually grepping for.
        ordered = []
        for key in ("run_id", "incident_id", "mission_id", "drone_id", "node", "action", "status"):
            if key in fields:
                ordered.append((key, fields.pop(key)))
        ordered.extend(sorted(fields.items()))

        rendered = " ".join(f"{k}={sanitise(v, key=k)}" for k, v in ordered)
        line = f"{head}  {body}" if body else head
        if rendered:
            line = f"{line}  {rendered}"
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


def build_formatter(log_format: str) -> logging.Formatter:
    return JsonFormatter() if str(log_format).lower() == "json" else TextFormatter()


def setup_logging(
    settings: Optional[Any] = None,
    *,
    level: Optional[str] = None,
    log_format: Optional[str] = None,
    stream: Any = None,
    force: bool = True,
) -> logging.Handler:
    """Configure the root logger for structured output. Returns the handler.

    Called by entry points, never on import. ``force`` replaces existing
    handlers, which is what an entry point wants and what keeps a second call
    from doubling every line.

    Settings are read through the project's existing
    :class:`~app.config.Settings` — section 1 is explicit that this must not
    become a second configuration system — but every value can be overridden
    for a caller that knows better, such as a test.
    """
    if settings is None:
        from app.config import get_settings

        settings = get_settings()

    resolved_level = (level or getattr(settings, "log_level", "INFO") or "INFO").upper()
    resolved_format = log_format or getattr(settings, "log_format", "text") or "text"

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(build_formatter(resolved_format))
    handler.addFilter(CorrelationFilter())

    root = logging.getLogger()
    if force:
        for existing in list(root.handlers):
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(getattr(logging, resolved_level, logging.INFO))
    reenable_application_loggers()
    return handler


def reenable_application_loggers(prefix: str = "app") -> int:
    """Undo a ``fileConfig`` that switched AeroMind's loggers off.

    ``logging.config.fileConfig`` defaults to ``disable_existing_loggers=True``
    and sets ``disabled = True`` on every logger that already exists. Alembic
    calls it, so a process that runs a migration and then does work would
    otherwise be unable to log anything for the rest of its life —
    ``migrations/env.py`` is fixed to pass ``False``, and this is the belt to
    that braces: any third-party code that configures logging the same way
    cannot silence the application by accident.

    Returns how many loggers were re-enabled, which is 0 in the normal case.
    """
    revived = 0
    for name, logger in logging.Logger.manager.loggerDict.items():
        if isinstance(logger, logging.Logger) and logger.disabled:
            if name == prefix or name.startswith(f"{prefix}."):
                logger.disabled = False
                revived += 1
    return revived


def event(
    logger: logging.Logger,
    name: str,
    *,
    level: int = logging.INFO,
    message: str = "",
    exc_info: Any = None,
    **fields: Any,
) -> None:
    """Emit one structured event.

    ``name`` is a dotted event name — ``node.completed``, ``safety.rejected``,
    ``tool.executed`` — so a log search can select a kind of thing rather than
    matching prose. The correlation fields are merged in here as well as by
    the filter, so a caller capturing records without a configured handler
    still sees them.

    Fields are sanitised at render time rather than here: a log line that is
    never emitted, because the level is off, should cost nothing.
    """
    if not logger.isEnabledFor(level):
        return

    payload: dict[str, Any] = {"event": name}
    payload.update(current_fields())
    payload.update({k: v for k, v in fields.items() if v is not None})

    logger.log(level, message, extra={FIELDS_ATTR: payload}, exc_info=exc_info)
