"""PHASE 15 — the pieces every page uses.

Chiefly one thing: a single place where an API failure becomes something an
operator can read. Section 21 lists the cases — unavailable, timeout, 404,
409, validation, malformed — and a dashboard that handled them in six
different ways would show six different kinds of confusion.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import streamlit as st

from dashboard.api_client import (
    ApiError,
    ApiMalformedResponse,
    ApiStatusError,
    ApiTimeout,
    ApiUnavailable,
)

VERDICT_STYLE = {
    "APPROVED": ("APPROVED", "#2e7d32"),
    "REJECTED": ("REJECTED", "#c62828"),
    "HUMAN_REQUIRED": ("HUMAN REQUIRED", "#ef6c00"),
}


def show_api_error(exc: ApiError, *, what: str) -> None:
    """Render one failure, at the severity it deserves.

    A 404 for an evaluation that has not been run is information, not an
    error; a refused state change is a warning; an unreachable API is an
    error with the address in it, because that is the thing to go and fix.
    The diagnostic detail is always available and never shown by default —
    an operator does not need a transport exception, and an engineer does.
    """
    if isinstance(exc, ApiUnavailable):
        st.error(
            f"Cannot reach the AeroMind API. {exc.message}\n\n"
            "Start it with `uvicorn app.api.main:app --reload`, or set "
            "`AEROMIND_API_URL` if it is running somewhere else."
        )
    elif isinstance(exc, ApiTimeout):
        st.error(f"{what} timed out. {exc.message}")
    elif isinstance(exc, ApiMalformedResponse):
        st.error(f"{what} returned something unexpected. {exc.message}")
    elif isinstance(exc, ApiStatusError) and exc.not_found:
        st.info(exc.detail or f"{what}: nothing to show yet.")
    elif isinstance(exc, ApiStatusError) and exc.conflict:
        st.warning(f"{what} cannot be done right now. {exc.detail}")
    elif isinstance(exc, ApiStatusError) and exc.invalid:
        st.warning(f"{what} was rejected. {exc.detail}")
    else:
        st.error(f"{what} failed. {getattr(exc, 'detail', '') or exc.message}")

    detail = getattr(exc, "detail", "")
    if detail:
        with st.expander("Diagnostic detail"):
            st.code(detail, language="text")


def fetch(call: Callable[[], Any], *, what: str) -> Optional[Any]:
    """Run an API call, showing any failure rather than raising it.

    Returns ``None`` when it failed, so a view reads as
    ``data = fetch(...)`` / ``if data is None: return`` and never has a
    traceback reach the browser.
    """
    try:
        return call()
    except ApiError as exc:
        show_api_error(exc, what=what)
        return None


def verdict_badge(verdict: str) -> str:
    """Coloured HTML for a safety verdict. The three are visually distinct."""
    label, colour = VERDICT_STYLE.get(verdict, (verdict or "UNKNOWN", "#607d8b"))
    return (
        f"<span style='background:{colour};color:white;padding:3px 10px;"
        f"border-radius:3px;font-weight:600;font-size:0.85rem;"
        f"letter-spacing:0.03em'>{label}</span>"
    )


def pill(text: str, colour: str = "#455a64") -> str:
    return (
        f"<span style='background:{colour};color:white;padding:2px 9px;"
        f"border-radius:3px;font-size:0.8rem'>{text}</span>"
    )


def section(title: str, caption: str = "") -> None:
    st.subheader(title)
    if caption:
        st.caption(caption)
