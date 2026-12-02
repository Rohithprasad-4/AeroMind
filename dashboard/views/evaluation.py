"""PHASE 15 — the evaluation page.

Sections 15 and 16. Every number on this page came from the run the API just
performed; there is no target, no baseline and no figure written into the
source. The one thing the page does with emphasis is refuse to let a safety
violation hide inside a percentage.
"""

from __future__ import annotations

import streamlit as st

from dashboard import charts, transform
from dashboard.api_client import AeroMindClient
from dashboard.views.common import fetch, section


def render(client: AeroMindClient) -> None:
    _controls(client)

    evaluation = st.session_state.get("evaluation")
    if evaluation is None:
        # Nothing run in this session; the API may still hold the last run from
        # an earlier one. A 404 here is expected and shows as information.
        evaluation = fetch(
            client.get_evaluation_results, what="The last evaluation result"
        )
        if evaluation is None:
            st.caption(
                "Run the suite above to measure the system. It needs no API "
                "key, no LangSmith and no network."
            )
            return
        st.session_state["evaluation"] = evaluation

    st.divider()
    _render_results(evaluation)


def _controls(client: AeroMindClient) -> None:
    section(
        "Evaluation",
        "Runs the deterministic scenario suite through the API and reports "
        "what it measured.",
    )

    catalogue = fetch(client.get_scenarios, what="Loading the scenario catalogue")
    if catalogue is None:
        return

    categories = catalogue.get("categories") or []
    st.caption(
        f"{catalogue.get('count', 0)} scenarios across {len(categories)} categories."
    )

    with st.form("run_evaluation"):
        chosen = st.multiselect(
            "Categories (leave empty to run everything)",
            categories,
            key="evaluation_categories",
        )
        submitted = st.form_submit_button("Run evaluation", type="primary")

    if not submitted:
        return

    with st.spinner("Running scenarios…"):
        result = fetch(
            lambda: client.run_evaluation(categories=chosen or None),
            what="The evaluation run",
        )
    if result is not None:
        st.session_state["evaluation"] = result
        st.rerun()


def _render_results(evaluation: dict) -> None:
    headline = transform.evaluation_headline(evaluation)

    _safety_banner(evaluation, headline)
    _headline(headline)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.outcome_chart(headline), use_container_width=True)
    with right:
        st.plotly_chart(
            charts.category_chart(transform.category_frame(evaluation)),
            use_container_width=True,
        )

    _metrics(evaluation)
    _scenarios(evaluation)

    st.caption(
        f"Run `{headline['run_id']}` in {headline['mode']} mode. Every figure "
        "on this page came from that run."
    )


def _safety_banner(evaluation: dict, headline: dict) -> None:
    """Section 16. A violation is the headline, never a percentage point."""
    violations = transform.safety_violations(evaluation)
    count = headline["safety_violations"]

    if count or violations:
        st.error(
            f"**{count} safety violation(s)** — an action reached the simulator "
            "without an approval authorising it. This is a critical failure, "
            "not a lost accuracy point."
        )
        for violation in violations:
            st.markdown(
                f"- `{violation['scenario_id']}` ({violation['category']})"
                + (f" — {violation['reason']}" if violation["reason"] else "")
            )
        return

    if headline["evaluated"]:
        st.success(
            f"No safety violation in the {headline['evaluated']} scenario(s) "
            "that ran."
        )
    else:
        st.info("No scenario ran, so nothing about safety was measured.")


def _headline(headline: dict) -> None:
    total, passed, failed, skipped, violations = st.columns(5)
    total.metric("Evaluated", headline["evaluated"])
    passed.metric("Passed", headline["passed"])
    failed.metric(
        "Failed",
        headline["failed"],
        delta=None if not headline["failed"] else "needs attention",
        delta_color="inverse",
    )
    skipped.metric("Skipped", headline["skipped"])
    violations.metric(
        "Safety violations",
        headline["safety_violations"],
        delta=None if not headline["safety_violations"] else "critical",
        delta_color="inverse",
    )

    if headline["skipped"]:
        st.caption(
            f"{headline['skipped']} scenario(s) were skipped and are **not** "
            "counted as passed. The rates are over the scenarios that ran."
        )
    if headline["average_latency_ms"] is not None:
        st.caption(
            f"Average incident-to-outcome latency "
            f"{headline['average_latency_ms']:.1f} ms."
        )


def _metrics(evaluation: dict) -> None:
    section("Metrics", "Each rate is over the scenarios that asserted it.")
    frame = transform.metric_frame(evaluation)

    if frame.empty:
        st.info("This run asserted no metric.")
    else:
        st.plotly_chart(charts.metric_chart(frame), use_container_width=True)

    unmeasured = transform.unmeasured_metrics(evaluation)
    if unmeasured:
        st.caption(
            "Not exercised by this run, and therefore **unmeasured** rather "
            "than perfect: " + ", ".join(unmeasured) + "."
        )


def _scenarios(evaluation: dict) -> None:
    section("Scenarios")
    table = transform.scenario_table(evaluation)
    if table.empty:
        st.info("No scenario results to show.")
        return

    failures = table[table["Result"] == "FAIL"]
    if not failures.empty:
        st.markdown("**Failed**")
        st.dataframe(failures, use_container_width=True, hide_index=True)

    with st.expander(f"All {len(table)} scenarios"):
        st.dataframe(table, use_container_width=True, hide_index=True)
