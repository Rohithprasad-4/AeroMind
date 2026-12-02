"""PHASE 15 — the Plotly figures, and the ones deliberately not built.

Section 6 asks for charts that improve understanding and warns against charts
for decoration. That is a real constraint, so here is what was built and why,
and what was left out:

**Battery by drone.** Built. A bar sorted low-to-high answers "who is closest
to being unable to fly?" at a glance, with the reserve line marked — the
number that decides whether a return is feasible. A table of five batteries
would require reading five numbers and comparing them mentally.

**Mission progress.** Built. A stacked bar of done-versus-remaining shows how
much work would be lost in a handover, which is the question a recovery
raises.

**Mission timeline.** Built. Time is the axis the events belong on, and a
scatter over it shows gaps and clustering that a chronological list does not.

**Safety check outcomes.** Built, as a compact horizontal bar. When an action
is rejected, the shape of *how many* checks passed before one failed is the
difference between a marginal call and a clear refusal.

**Node latency.** Built. Where the milliseconds went across the graph, which
is the only latency breakdown the API exposes.

**Evaluation metrics and categories.** Built. The metric bar is drawn with the
``correct/asserted`` counts in the hover, because a rate without its
denominator is not a measurement.

**A pie chart of drone statuses.** Not built. Five slices restating a column
that is already on screen, and a pie is the worst way to compare five numbers.
The status distribution appears as colour on the battery chart instead, where
it explains something.

**A gauge of "fleet health".** Not built. There is no such number in the API,
and inventing one by averaging batteries would be a made-up metric presented
with more authority than it has earned.

Every figure takes a DataFrame from :mod:`dashboard.transform` and returns a
``go.Figure``. No Streamlit import, no network, no domain logic — so the tests
can build every chart without a browser.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from dashboard.transform import SEVERITY_COLOURS, STATUS_COLOURS, VERDICT_COLOURS

# One plot style for the whole dashboard, so the pages read as one thing.
LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=10, r=10, t=40, b=10),
    font=dict(size=13),
    hoverlabel=dict(font_size=13),
)

EMPTY_MESSAGE = "No data"


def _empty(title: str, message: str = EMPTY_MESSAGE) -> go.Figure:
    """A figure that says there is nothing to show, rather than showing nothing.

    An empty chart with axes looks like a loading failure. This looks like an
    answer, which is what an empty fleet or an unrun evaluation actually is.
    """
    figure = go.Figure()
    figure.add_annotation(
        text=message, showarrow=False, font=dict(size=14, color="#78909c"),
        xref="paper", yref="paper", x=0.5, y=0.5,
    )
    figure.update_layout(
        title=title, xaxis=dict(visible=False), yaxis=dict(visible=False),
        height=220, **LAYOUT,
    )
    return figure


# ---------------------------------------------------------------------------
# Fleet
# ---------------------------------------------------------------------------


def battery_chart(frame: pd.DataFrame, *, reserve: float = 15.0) -> go.Figure:
    """Battery by drone, lowest first, coloured by status.

    The reserve line is the point of the chart: a drone below it cannot be
    sent anywhere and has to be recovered, so the eye should land on whoever
    is nearest to it.
    """
    if frame.empty:
        return _empty("Battery by drone", "No drones reported")

    ordered = frame.sort_values("battery")
    figure = go.Figure(
        go.Bar(
            x=ordered["battery"],
            y=ordered["drone_id"],
            orientation="h",
            marker_color=ordered["colour"],
            text=[f"{v:.0f}%" for v in ordered["battery"]],
            textposition="auto",
            customdata=ordered["status"],
            hovertemplate="<b>%{y}</b><br>%{x:.1f}%%<br>%{customdata}<extra></extra>",
        )
    )
    figure.add_vline(
        x=reserve,
        line=dict(color="#c62828", width=2, dash="dash"),
        annotation_text=f"{reserve:.0f}% reserve",
        annotation_position="top",
    )
    figure.update_layout(
        title="Battery by drone",
        xaxis=dict(title="Battery %", range=[0, 105]),
        yaxis=dict(title=None),
        height=max(220, 60 * len(ordered)),
        showlegend=False,
        **LAYOUT,
    )
    return figure


def fleet_map(frame: pd.DataFrame) -> Optional[go.Figure]:
    """Where the drones are.

    Returns ``None`` when the response carried no coordinates, so the caller
    can leave the section out entirely rather than drawing an empty map of the
    Atlantic. Section 25: positions are never invented.
    """
    if frame.empty:
        return None

    figure = go.Figure()
    for status, group in frame.groupby("status"):
        figure.add_trace(
            go.Scattermapbox(
                lat=group["latitude"],
                lon=group["longitude"],
                mode="markers+text",
                marker=dict(size=14, color=STATUS_COLOURS.get(status, "#607d8b")),
                text=group["drone_id"],
                textposition="top right",
                name=status,
                customdata=group["label"],
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    figure.update_layout(
        title="Fleet positions",
        mapbox=dict(
            style="open-street-map",   # no token required
            center=dict(
                lat=float(frame["latitude"].mean()),
                lon=float(frame["longitude"].mean()),
            ),
            zoom=11,
        ),
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
        **LAYOUT,
    )
    return figure


# ---------------------------------------------------------------------------
# Missions
# ---------------------------------------------------------------------------


def mission_progress_chart(frame: pd.DataFrame) -> go.Figure:
    """Done versus remaining per mission — what a handover would have to carry."""
    if frame.empty:
        return _empty("Mission progress", "No missions reported")

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=frame["progress"], y=frame["mission_id"], orientation="h",
            name="Complete", marker_color="#1565c0",
            text=[f"{v:.0f}%" for v in frame["progress"]], textposition="inside",
            hovertemplate="<b>%{y}</b><br>%{x:.1f}%% complete<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=frame["remaining"], y=frame["mission_id"], orientation="h",
            name="Remaining", marker_color="#cfd8dc",
            hovertemplate="<b>%{y}</b><br>%{x:.1f}%% remaining<extra></extra>",
        )
    )
    figure.update_layout(
        title="Mission progress",
        barmode="stack",
        xaxis=dict(title="Percent", range=[0, 100]),
        yaxis=dict(title=None),
        height=max(220, 70 * len(frame)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
        **LAYOUT,
    )
    return figure


def timeline_chart(frame: pd.DataFrame) -> go.Figure:
    """Events on a time axis, one row per kind.

    Only the events the API timestamped. The ones it deliberately returned
    with ``at: null`` are real and are listed beneath the chart by the view —
    putting them on the axis would mean choosing a time the system does not
    know, which is the fabrication section 9 forbids.
    """
    plottable = frame[frame["plottable"]] if not frame.empty else frame
    if plottable.empty:
        return _empty(
            "Mission timeline",
            "No timestamped events yet",
        )

    kinds = list(dict.fromkeys(plottable["kind"]))
    figure = go.Figure()
    for kind in kinds:
        group = plottable[plottable["kind"] == kind]
        figure.add_trace(
            go.Scatter(
                x=group["at"],
                y=[kind] * len(group),
                mode="markers",
                marker=dict(size=13, symbol="circle"),
                name=kind,
                customdata=group[["summary", "source"]],
                hovertemplate="<b>%{customdata[0]}</b><br>%{x}<br>source: %{customdata[1]}<extra></extra>",
            )
        )

    figure.update_layout(
        title="Mission timeline",
        xaxis=dict(title=None),
        yaxis=dict(title=None, categoryorder="array", categoryarray=kinds[::-1]),
        height=max(240, 60 * len(kinds)),
        showlegend=False,
        **LAYOUT,
    )
    return figure


# ---------------------------------------------------------------------------
# Incident
# ---------------------------------------------------------------------------


def safety_check_chart(checks: pd.DataFrame, verdict: str) -> go.Figure:
    """Which checks passed and which failed, in the order they ran."""
    if checks.empty:
        return _empty("Safety checks", "No checks were run")

    colours = ["#2e7d32" if r == "PASS" else "#c62828" for r in checks["Result"]]
    figure = go.Figure(
        go.Bar(
            x=[1] * len(checks),
            y=checks["Check"],
            orientation="h",
            marker_color=colours,
            customdata=checks[["Result", "Detail"]],
            hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"Safety checks — {verdict}",
        title_font_color=VERDICT_COLOURS.get(verdict, "#37474f"),
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(title=None, autorange="reversed"),
        height=max(200, 44 * len(checks)),
        showlegend=False,
        **LAYOUT,
    )
    return figure


def node_latency_chart(frame: pd.DataFrame) -> go.Figure:
    """Where the milliseconds went, node by node, in execution order."""
    if frame.empty:
        return _empty("Node latency", "No node timings reported")

    colours = ["#1565c0" if ok else "#c62828" for ok in frame["ok"]]
    figure = go.Figure(
        go.Bar(
            x=frame["node"],
            y=frame["duration_ms"],
            marker_color=colours,
            text=[f"{v:.1f}" for v in frame["duration_ms"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>%{y:.2f} ms<extra></extra>",
        )
    )
    figure.update_layout(
        title="Node latency",
        xaxis=dict(title=None, tickangle=-30),
        yaxis=dict(title="ms"),
        height=300,
        showlegend=False,
        **LAYOUT,
    )
    return figure


def candidate_chart(candidates: pd.DataFrame) -> go.Figure:
    """Suitability per candidate, with the disqualified ones shown as refused.

    The disqualified drones are kept on the chart rather than filtered out:
    "D3 was considered and rejected for payload" is more informative than D3
    simply being absent.
    """
    if candidates.empty:
        return _empty("Replacement candidates", "No candidates were considered")

    colours = ["#2e7d32" if v else "#b0bec5" for v in candidates["Viable"]]
    figure = go.Figure(
        go.Bar(
            x=candidates["Drone"],
            y=candidates["Suitability"],
            marker_color=colours,
            customdata=candidates[["Battery %", "Disqualified because"]],
            hovertemplate=(
                "<b>%{x}</b><br>suitability %{y:.2f}"
                "<br>battery %{customdata[0]}%%<br>%{customdata[1]}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Replacement candidates (grey = disqualified)",
        xaxis=dict(title=None),
        yaxis=dict(title="Suitability", range=[0, 1]),
        height=300,
        showlegend=False,
        **LAYOUT,
    )
    return figure


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def outcome_chart(headline: dict) -> go.Figure:
    """Passed, failed and skipped as one stacked bar.

    Skipped is its own colour rather than folded into either: a scenario that
    could not run is not a scenario that passed, and the Phase 12 contract is
    explicit about never counting it as one.
    """
    total = headline["passed"] + headline["failed"] + headline["skipped"]
    if not total:
        return _empty("Scenario outcomes", "No scenarios have been run")

    figure = go.Figure()
    for label, value, colour in (
        ("Passed", headline["passed"], "#2e7d32"),
        ("Failed", headline["failed"], "#c62828"),
        ("Skipped", headline["skipped"], "#90a4ae"),
    ):
        if value:
            figure.add_trace(
                go.Bar(
                    x=[value], y=["scenarios"], orientation="h", name=label,
                    marker_color=colour, text=[f"{label}: {value}"],
                    textposition="inside",
                    hovertemplate=f"{label}: {value}<extra></extra>",
                )
            )

    figure.update_layout(
        title="Scenario outcomes",
        barmode="stack",
        xaxis=dict(title=None, range=[0, total]),
        yaxis=dict(visible=False),
        height=180,
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
        **LAYOUT,
    )
    return figure


def metric_chart(frame: pd.DataFrame) -> go.Figure:
    """Accuracy per metric, with the counts behind each rate in the hover."""
    if frame.empty:
        return _empty("Metrics", "No metric was asserted by this run")

    figure = go.Figure(
        go.Bar(
            x=frame["rate"] * 100,
            y=frame["label"],
            orientation="h",
            marker_color=["#c62828" if r < 1.0 else "#2e7d32" for r in frame["rate"]],
            text=[f"{c}/{a}" for c, a in zip(frame["correct"], frame["asserted"])],
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>%{x:.1f}%% (%{text})<extra></extra>",
        )
    )
    figure.update_layout(
        title="Accuracy by metric (bar label is correct / asserted)",
        xaxis=dict(title="Percent", range=[0, 105]),
        yaxis=dict(title=None),
        height=max(260, 42 * len(frame)),
        showlegend=False,
        **LAYOUT,
    )
    return figure


def category_chart(frame: pd.DataFrame) -> go.Figure:
    """Pass, fail and skip per scenario category — where the failures are."""
    if frame.empty:
        return _empty("Results by category", "No scenarios have been run")

    figure = go.Figure()
    for label, column, colour in (
        ("Passed", "passed", "#2e7d32"),
        ("Failed", "failed", "#c62828"),
        ("Skipped", "skipped", "#90a4ae"),
    ):
        figure.add_trace(
            go.Bar(
                x=frame["category"], y=frame[column], name=label, marker_color=colour,
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y}}<extra></extra>",
            )
        )

    figure.update_layout(
        title="Results by category",
        barmode="stack",
        xaxis=dict(title=None, tickangle=-30),
        yaxis=dict(title="Scenarios"),
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
        **LAYOUT,
    )
    return figure


def severity_colour(severity: str) -> str:
    return SEVERITY_COLOURS.get(severity, "#607d8b")
