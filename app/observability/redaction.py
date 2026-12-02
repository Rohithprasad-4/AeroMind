"""PHASE 13 — keeping secrets out of the logs.

Sections 2, 15 and 23. The rule is simple and the implementation is
deliberately blunt: **redact by key name, and truncate by size.**

Blunt because the alternative is a value-shaped heuristic — "does this look
like an API key?" — and a heuristic that is wrong once has already written the
key to disk. A name-based filter can only fail by redacting something
harmless, which is the direction to fail in.

Two dangers, and they are different:

**Named secrets.** ``api_key``, ``authorization``, ``password``, ``token``.
Matched as substrings of the key, case-insensitively, so ``GEMINI_API_KEY``,
``x-api-key`` and ``db_password`` are all caught by the same three entries.

**Bulk payloads.** A base64 frame, a full prompt, a whole document. Not
secret, but section 22 is about overhead and section 12 is explicit that raw
image bytes must never be logged. These are truncated with their length kept,
because "8.4 MB of base64" is the useful fact and the bytes are not.

Nothing here is on the hot path of a decision. It runs when something is about
to be written to a log, and if it raises, the log line is worth less than the
run — so it does not raise.
"""

from __future__ import annotations

from typing import Any

REDACTED = "[redacted]"

# Substrings that make a key sensitive. Lower-case; the check folds case.
SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "token",
    "authorization",
    "auth_header",
    "credential",
    "private_key",
    "session_key",
    "cookie",
    "dsn",
)

# Keys whose values are bulk rather than secret: kept, but only the shape of
# them. An image is the obvious one; a prompt is the expensive one.
BULK_KEY_PARTS = (
    "image",
    "frame_bytes",
    "base64",
    "prompt",
    "payload",
    "document",
    "text",
    "content",
    "raw",
)

# Anything longer than this is summarised rather than written out. Generous
# enough for a reason string, far short of a document.
MAX_VALUE_CHARS = 300

# How deep to walk a nested structure before giving up. Tool arguments are
# flat; this is a guard against a cycle or a surprise, not a feature.
MAX_DEPTH = 4


def _normalise(key: str) -> str:
    """Fold case and separators so one entry catches every spelling.

    ``api_key``, ``API-KEY``, ``x-api-key`` and ``apiKey`` are the same secret
    written four ways, and a filter that catches three of them is a filter
    that leaks. HTTP headers use hyphens and Python uses underscores, so both
    become underscores here before matching.
    """
    return str(key).lower().replace("-", "_").replace(" ", "_")


def is_sensitive(key: str) -> bool:
    normalised = _normalise(key)
    return any(part in normalised for part in SENSITIVE_KEY_PARTS)


def is_bulk(key: str) -> bool:
    normalised = _normalise(key)
    return any(part in normalised for part in BULK_KEY_PARTS)


def _shorten(value: str, *, label: str = "chars") -> str:
    if len(value) <= MAX_VALUE_CHARS:
        return value
    return f"{value[:MAX_VALUE_CHARS]}... [{len(value)} {label} truncated]"


def sanitise(value: Any, *, key: str = "", depth: int = 0) -> Any:
    """Return ``value`` with secrets removed and bulk content summarised.

    Never raises. A value that cannot be walked comes back as its type name,
    which is still more useful in a log than an exception during logging.
    """
    try:
        if key and is_sensitive(key):
            return REDACTED

        if depth >= MAX_DEPTH:
            return f"<{type(value).__name__}>"

        if isinstance(value, dict):
            return {
                str(k): sanitise(v, key=str(k), depth=depth + 1) for k, v in value.items()
            }

        if isinstance(value, (list, tuple, set)):
            items = list(value)
            if len(items) > 20:
                return [
                    *(sanitise(v, key=key, depth=depth + 1) for v in items[:20]),
                    f"... [{len(items) - 20} more]",
                ]
            return [sanitise(v, key=key, depth=depth + 1) for v in items]

        if isinstance(value, (bytes, bytearray)):
            return f"<{len(value)} bytes>"

        if isinstance(value, str):
            if key and is_bulk(key):
                return _shorten(value)
            return _shorten(value)

        if isinstance(value, (int, float, bool)) or value is None:
            return value

        # A Pydantic model, an enum, a path. Its repr is usually short and
        # informative; if it is not, it gets truncated like anything else.
        rendered = getattr(value, "value", None)
        if isinstance(rendered, (str, int, float, bool)):
            return rendered
        return _shorten(str(value))
    except Exception:  # noqa: BLE001 - logging must not fail the run
        return f"<unloggable {type(value).__name__}>"


def sanitise_arguments(arguments: Any) -> dict[str, Any]:
    """A tool call's arguments, in the form section 15 asks for.

    Always a dict, so a caller writing ``fields["arguments"]`` never has to
    check. A non-dict argument set — which should not happen — is reported as
    one rather than dropped, because a surprise is worth seeing.
    """
    if isinstance(arguments, dict):
        return sanitise(arguments)
    return {"arguments": sanitise(arguments, key="arguments")}
