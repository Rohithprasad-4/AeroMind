"""PHASE 15 — fleet overview and maintenance.

Answers sections 1 and 7 of the objective: what is happening with the fleet,
and which drones have maintenance warnings.
"""

from __future__ import annotations

import streamlit as st

from dashboard import charts, transform
from dashboard.api_client import AeroMindClient
from dashboard.views.common import fetch, pill, section


def render(client: AeroMindClient) -> None:
    fleet = fetch(client.get_drones, what="Loading the fleet")
    if fleet is None:
        return

    drones = fleet.get("drones") or []
    if not drones:
        st.warning("The API returned no drones. The simulated world may be empty.")
        return

    _metrics(drones)
    st.divider()
    _maintenance(drones)
    _positions(drones)
    _table_and_battery(drones)


def _metrics(drones: list[dict]) -> None:
    counts = transform.fleet_counts(drones)
    total, available, flying, maintenance = st.columns(4)
    total.metric("Fleet", counts["total"])
    available.metric("Available", counts["available"])
    flying.metric("In flight", counts["flying"])
    maintenance.metric(
        "Maintenance",
        counts["maintenance"],
        delta=None if not counts["maintenance"] else "grounded",
        delta_color="inverse",
    )


def _maintenance(drones: list[dict]) -> None:
    """Section 14. Active findings, and honesty about what is not exposed."""
    section("Maintenance", "Drones the fleet will not assign new work to.")
    grounded = transform.maintenance_rows(drones)

    if not grounded:
        st.success("No drone is currently grounded for maintenance.")
    else:
        for row in grounded:
            with st.container(border=True):
                st.markdown(
                    f"**{row['drone_id']}** &nbsp; {pill('ACTIVE', '#c62828')}",
                    unsafe_allow_html=True,
                )
                st.write(row["reason"])
                if not row["has_open_recommendation"]:
                    st.caption(
                        "Grounded in the simulator. No open recommendation is "
                        "readable — the maintenance constraint needs PostgreSQL."
                    )

    st.caption(
        "Resolved maintenance history is not shown because the API does not "
        "expose it: `/drones` reports an open recommendation and its reason, "
        "and there is no endpoint for closed ones. The records exist in "
        "`maintenance_events` and survive resolution — they are simply not "
        "reachable from here yet."
    )


def _positions(drones: list[dict]) -> None:
    """Section 25. A map only because the API really does carry coordinates."""
    frame = transform.location_frame(drones)
    figure = charts.fleet_map(frame)
    if figure is None:
        return
    section("Positions")
    st.plotly_chart(figure, use_container_width=True)
    if len(frame) < len(drones):
        st.caption(
            f"{len(drones) - len(frame)} drone(s) omitted: the API reported no "
            "coordinates for them."
        )


def _table_and_battery(drones: list[dict]) -> None:
    left, right = st.columns([3, 2])

    with left:
        section("Fleet")
        st.dataframe(
            transform.fleet_table(drones),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Battery %": st.column_config.ProgressColumn(
                    "Battery %", min_value=0, max_value=100, format="%.0f%%"
                ),
                "Assignable": st.column_config.CheckboxColumn("Assignable"),
            },
        )

    with right:
        st.plotly_chart(
            charts.battery_chart(transform.battery_frame(drones)),
            use_container_width=True,
        )
        st.caption(
            "The dashed line is the 15% safety reserve: below it a drone "
            "cannot be sent anywhere and has to be recovered."
        )
