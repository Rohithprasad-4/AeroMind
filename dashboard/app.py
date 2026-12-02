"""PHASE 15 — the AeroMind operations dashboard.

    Terminal 1:  uvicorn app.api.main:app --reload
    Terminal 2:  streamlit run dashboard/app.py

An operations view, and a *client*. Everything on every page came over HTTP
from the Phase 14 API:

    Streamlit -> FastAPI -> AeroMind

There is no database connection here, no LangGraph import, no agent, and no
copy of any rule the system already owns. The dashboard decides nothing: it
asks, arranges and shows. That boundary is what keeps the operator view and
the system from drifting into disagreeing about the state of the world, and it
is checked by tests rather than left as an intention.

Four pages, answering the questions in the brief:

    Fleet       what is happening, and which drones are grounded
    Missions    what each mission is doing, its timeline, and asking for recovery
    Incidents   raise one, and read what the agents, safety and tools did
    Evaluation  how the suite is performing, measured now, not remembered

Two things this page deliberately does not have. There is no approval button,
because the API exposes no approval endpoint and a button here would bypass
the Phase 6 human-in-the-loop path rather than use it — the state is shown
instead. And there is no chart that exists to fill space; each one is
justified in :mod:`dashboard.charts`, including the ones not built.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run dashboard/app.py` puts the *script's* directory on sys.path —
# dashboard/, not the repository root — so the absolute imports below would
# fail with ModuleNotFoundError before a single widget rendered. Put the root
# in front of it. This runs before the dashboard imports and therefore before
# the import block below, which is why it sits above them.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st  # noqa: E402

from dashboard.api_client import AeroMindClient, resolve_base_url  # noqa: E402
from dashboard.views import evaluation, fleet, incidents, missions  # noqa: E402

PAGES = {
    "Fleet": fleet.render,
    "Missions": missions.render,
    "Incidents": incidents.render,
    "Evaluation": evaluation.render,
}


def main() -> None:
    st.set_page_config(
        page_title="AeroMind Operations",
        page_icon=None,       # an operations console, not a toy
        layout="wide",
        initial_sidebar_state="expanded",
    )

    client = AeroMindClient(st.session_state.get("api_url"))
    page = _sidebar(client)

    st.title("AeroMind")
    st.caption("Autonomous drone mission operations — simulated fleet")

    PAGES[page](client)


def _sidebar(client: AeroMindClient) -> str:
    """API status, navigation, refresh. Section 24."""
    with st.sidebar:
        st.markdown("### AeroMind")

        url = st.text_input(
            "API URL",
            value=client.base_url,
            help="Set AEROMIND_API_URL to change the default.",
            key="api_url_input",
        )
        if url.rstrip("/") != client.base_url:
            st.session_state["api_url"] = url
            st.rerun()

        _status(client)

        st.divider()
        page = st.radio("View", list(PAGES), key="page", label_visibility="collapsed")

        st.divider()
        if st.button("Refresh", use_container_width=True):
            # Streamlit re-reads every page on a rerun, and nothing here is
            # cached, so a rerun *is* a refresh. Explicit polling would add API
            # traffic without adding freshness (section 20).
            st.rerun()
        st.caption(
            "Every view fetches on render, so switching pages or pressing "
            "Refresh gets current data. There is no background polling."
        )

    return page


def _status(client: AeroMindClient) -> None:
    """The one place the dashboard reports on its own dependency."""
    from dashboard.api_client import ApiError

    try:
        ready = client.get_ready()
    except ApiError as exc:
        st.error("API unreachable")
        st.caption(
            f"{client.base_url} did not answer. Start it with "
            "`uvicorn app.api.main:app --reload`."
        )
        with st.expander("Detail"):
            st.code(getattr(exc, "detail", "") or exc.message, language="text")
        return

    st.success("API connected")
    st.caption(f"{ready.get('drones', 0)} drones, {ready.get('missions', 0)} missions")

    capabilities = ready.get("capabilities") or []
    if capabilities:
        with st.expander("Subsystems"):
            for capability in capabilities:
                mark = "available" if capability["available"] else "unavailable"
                st.markdown(f"**{capability['name']}** — {mark}")
                if capability.get("detail"):
                    st.caption(capability["detail"])


if __name__ == "__main__":
    main()
