"""PHASE 15 — missions, their detail, and their timeline.

Sections 7 through 9. The recovery control lives here too, because "this
mission is in trouble" is a thought an operator has while looking at the
mission — but the control itself does nothing except call the API.
"""

from __future__ import annotations

import streamlit as st

from dashboard import charts, transform
from dashboard.api_client import AeroMindClient
from dashboard.views.common import fetch, pill, section
from dashboard.views.incidents import render_run


def render(client: AeroMindClient) -> None:
    listing = fetch(client.get_missions, what="Loading missions")
    if listing is None:
        return

    missions = listing.get("missions") or []
    if not missions:
        st.warning("The API returned no missions.")
        return

    _overview(missions)
    st.divider()

    selected = _selector(missions)
    if selected is None:
        return

    detail = fetch(lambda: client.get_mission(selected), what=f"Loading {selected}")
    if detail is None:
        return

    _detail(detail)
    _timeline(client, selected)
    _recovery(client, detail)


def _overview(missions: list[dict]) -> None:
    section("Missions")
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(
            transform.mission_table(missions),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Progress %": st.column_config.ProgressColumn(
                    "Progress %", min_value=0, max_value=100, format="%.0f%%"
                ),
                "Overdue": st.column_config.CheckboxColumn("Overdue"),
            },
        )
    with right:
        st.plotly_chart(
            charts.mission_progress_chart(transform.mission_progress_frame(missions)),
            use_container_width=True,
        )


def _selector(missions: list[dict]) -> str | None:
    ids = [m.get("mission_id") for m in missions if m.get("mission_id")]
    if not ids:
        return None
    # Session state holds the selection and nothing else (section 23).
    return st.selectbox("Mission detail", ids, key="selected_mission")


def _detail(mission: dict) -> None:
    section(f"{mission['mission_id']} — {mission.get('name', '')}")

    status, priority, drone, progress = st.columns(4)
    status.metric("Status", mission.get("status", "—"))
    priority.metric("Priority", mission.get("priority", "—"))
    drone.metric("Drone", mission.get("assigned_drone") or "—")
    progress.metric("Progress", f"{mission.get('progress', 0):.0f}%")

    left, right = st.columns(2)
    with left:
        checkpoint = mission.get("latest_checkpoint")
        if checkpoint:
            st.markdown(
                f"**Checkpoint** `{checkpoint['label']}` at "
                f"{checkpoint['progress']:.0f}%"
            )
            if checkpoint.get("note"):
                st.caption(checkpoint["note"])
            st.caption(
                f"{mission.get('checkpoint_count', 0)} checkpoint(s) saved. A "
                "handover resumes from the latest, not from the beginning."
            )
        else:
            st.markdown("**Checkpoint** — none saved")
            st.caption(
                "Nothing to resume from: a handover now would lose the work "
                "done so far."
            )

    with right:
        deadline = mission.get("deadline")
        st.markdown(f"**Deadline** {deadline or '—'}")
        if mission.get("is_overdue"):
            st.error("This mission is past its deadline.")
        st.markdown(
            f"**Remaining** {mission.get('remaining_work', 0):.0f}% "
            f"(~{mission.get('remaining_minutes', 0):.0f} min)"
        )

    previous = mission.get("previous_drones") or []
    if previous:
        st.markdown(
            "**Handed away from** "
            + " ".join(pill(d, "#6a1b9a") for d in previous),
            unsafe_allow_html=True,
        )
    if mission.get("resume_point"):
        st.markdown(f"**Resume point** `{mission['resume_point']}`")


def _timeline(client: AeroMindClient, mission_id: str) -> None:
    """Section 9. Only the events the API reported, with their sources."""
    payload = fetch(
        lambda: client.get_timeline(mission_id), what=f"Loading the {mission_id} timeline"
    )
    if payload is None:
        return

    events = payload.get("events") or []
    section("Timeline", f"{payload.get('count', 0)} recorded event(s).")
    if not events:
        st.info("Nothing has been recorded for this mission yet.")
        return

    frame = transform.timeline_frame(events)
    if frame["plottable"].any():
        st.plotly_chart(charts.timeline_chart(frame), use_container_width=True)

    for event in events:
        when = event.get("at") or "time not recorded"
        st.markdown(
            f"`{when}` &nbsp; **{event.get('kind')}** — {event.get('summary')} "
            f"&nbsp; {pill(event.get('source', ''), '#78909c')}",
            unsafe_allow_html=True,
        )

    undated = int((~frame["plottable"]).sum())
    if undated:
        st.caption(
            f"{undated} event(s) are shown without a time because the system "
            "records that they happened but not when — an assignment or a "
            "handover. They are omitted from the chart rather than given a "
            "timestamp that would be made up."
        )

    sources = payload.get("sources") or []
    if sources == ["simulator"]:
        st.caption(
            "Only live simulator state contributed. Recovery history and "
            "remembered outcomes need PostgreSQL."
        )


def _recovery(client: AeroMindClient, mission: dict) -> None:
    """Section 9 of Phase 14, driven from the operator's side.

    The form has no replacement-drone field, and that is the API's design
    rather than an omission here: choosing one belongs to the planner and the
    safety engine. The operator reports what has gone wrong.
    """
    mission_id = mission["mission_id"]
    section("Request recovery")

    if not mission.get("assigned_drone"):
        st.info(
            f"{mission_id} has no assigned drone, so there is nothing to "
            "recover from."
        )
        return

    st.caption(
        f"Reports a problem with **{mission['assigned_drone']}** and runs the "
        "AeroMind workflow. The replacement, if any, is chosen by the Phase 7 "
        "planner and authorised by the safety engine — this form cannot name "
        "one, and cannot reassign anything by itself."
    )

    with st.form(f"recover_{mission_id}"):
        left, right = st.columns(2)
        incident_type = left.selectbox(
            "What has gone wrong",
            ["DRONE_FAILURE", "COMMUNICATION_LOST", "GPS_DEGRADED", "EQUIPMENT_DAMAGE"],
            key=f"recover_type_{mission_id}",
        )
        execute = right.checkbox(
            "Execute the approved action",
            value=True,
            help="Unticked, the workflow analyses and rules on the action without "
                 "carrying it out. It cannot make an unsafe action safe.",
            key=f"recover_execute_{mission_id}",
        )
        submitted = st.form_submit_button("Request recovery", type="primary")

    if not submitted:
        return

    with st.spinner("Running the workflow…"):
        run = fetch(
            lambda: client.recover_mission(
                mission_id, incident_type=incident_type, execute_actions=execute
            ),
            what="The recovery request",
        )
    if run is None:
        return

    st.session_state["last_run"] = run
    st.divider()
    render_run(run)
