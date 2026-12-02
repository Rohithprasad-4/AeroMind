"""PHASE 15 — submitting an incident, and reading what AeroMind did about it.

Sections 10 through 13, and 17 through 19. This is the page that answers "what
did the agents determine, what did safety check, and what was done" — the
question the whole system exists to make answerable.

``render_run`` is the reusable part: the mission page shows the same panels
after a recovery request, because the result of a recovery *is* an incident
run and showing it two different ways would be two places to keep in step.
"""

from __future__ import annotations

import streamlit as st

from dashboard import charts, transform
from dashboard.api_client import AeroMindClient
from dashboard.views.common import fetch, pill, section, verdict_badge

INCIDENT_TYPES = [
    "LOW_BATTERY",
    "GPS_DEGRADED",
    "COMMUNICATION_LOST",
    "OBSTACLE_DETECTED",
    "DRONE_FAILURE",
    "EQUIPMENT_DAMAGE",
    "UNUSUAL_ACTIVITY",
]

# The evidence each incident type's constructor accepts, as the API documents
# it. Offered as a labelled control rather than a free-text JSON box, because
# the evidence is what perception reads — a GPS incident with no fix quality
# describes a problem the world does not have.
DETAIL_CONTROLS = {
    "GPS_DEGRADED": ("fix_quality", "GPS fix quality", 0.0, 1.0, 0.35, 0.05),
    "COMMUNICATION_LOST": ("silent_seconds", "Seconds silent", 0.0, 300.0, 45.0, 5.0),
    "OBSTACLE_DETECTED": ("distance_m", "Distance to obstacle (m)", 0.0, 100.0, 12.0, 1.0),
}


def render(client: AeroMindClient) -> None:
    _submit(client)

    run = st.session_state.get("last_run")
    if run:
        st.divider()
        render_run(run)


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------


def _submit(client: AeroMindClient) -> None:
    """Section 10. A controlled form; the API does everything else."""
    section(
        "Submit an incident",
        "Runs the real workflow: perception, mission and resource analysis, "
        "the decision, the safety engine, and a tool only if the verdict is "
        "APPROVED.",
    )

    fleet = fetch(client.get_drones, what="Loading the fleet")
    if fleet is None:
        return
    drone_ids = [d["drone_id"] for d in (fleet.get("drones") or [])]
    if not drone_ids:
        st.warning("No drones to raise an incident against.")
        return

    incident_type = st.selectbox("Incident type", INCIDENT_TYPES, key="incident_type")

    with st.form("submit_incident"):
        left, right = st.columns(2)
        drone_id = left.selectbox("Drone", drone_ids, key="incident_drone")
        execute = right.checkbox(
            "Execute the approved action",
            value=True,
            help="Unticked, the workflow analyses and rules on the action "
                 "without carrying it out.",
        )

        details: dict = {}
        control = DETAIL_CONTROLS.get(incident_type)
        if control:
            key, label, low, high, default, step = control
            details[key] = st.slider(label, low, high, default, step)
            st.caption(
                "This is the evidence the perception agent reads. The severity "
                "follows from it — the simulator's own thresholds decide, not "
                "this form."
            )
        elif incident_type == "UNUSUAL_ACTIVITY":
            st.info(
                "An unusual-activity report needs a camera frame, and this "
                "dashboard has no way to supply one, so the API will refuse it. "
                "The workflow's visual path is exercised by the Phase 10 demo "
                "and the evaluation scenarios."
            )
        elif incident_type == "LOW_BATTERY":
            st.caption(
                "Raised against the drone's current battery. Its severity "
                "comes from the simulator's thresholds."
            )

        submitted = st.form_submit_button("Submit incident", type="primary")

    if not submitted:
        return

    with st.spinner("Running the workflow…"):
        run = fetch(
            lambda: client.submit_incident(
                incident_type=incident_type,
                drone_id=drone_id,
                details=details,
                execute_actions=execute,
            ),
            what="The incident submission",
        )
    if run is not None:
        st.session_state["last_run"] = run
        st.rerun()


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------


def render_run(run: dict) -> None:
    """Sections 11 and 12: one run, in the sections the brief asks for."""
    headline = transform.incident_headline(run)

    _headline(headline)
    _errors(headline)

    perception_tab, mission_tab, resource_tab, safety_tab, execution_tab, context_tab = st.tabs(
        ["Perception", "Mission", "Resources", "Safety", "Execution & recovery", "Context"]
    )

    with perception_tab:
        _perception(run)
    with mission_tab:
        _mission_analysis(run)
    with resource_tab:
        _resources(run)
    with safety_tab:
        _safety(run)
    with execution_tab:
        _execution(run)
    with context_tab:
        _context(run)

    _timings(run)

    with st.expander("Raw response"):
        st.json(run)


def _headline(headline: dict) -> None:
    section(f"{headline['incident_type']} — {headline['incident_id']}")

    st.markdown(
        " ".join(
            [
                pill(headline["severity"], charts.severity_colour(headline["severity"])),
                pill(f"drone {headline['drone_id']}"),
                pill(f"mission {headline['mission_id']}"),
                pill(f"run {headline['run_id']}", "#78909c"),
            ]
        ),
        unsafe_allow_html=True,
    )

    action, confidence, verdict, executed = st.columns(4)
    action.metric("Proposed action", headline["action"])
    confidence.metric(
        "Confidence",
        f"{headline['confidence']:.2f}" if headline["confidence"] is not None else "—",
    )
    with verdict:
        st.caption("Safety")
        st.markdown(verdict_badge(headline["verdict"]), unsafe_allow_html=True)
    executed.metric("Tool", headline["tool"])


def _errors(headline: dict) -> None:
    if headline["awaiting_human"]:
        st.warning(
            "This run is suspended awaiting human approval. Nothing has been "
            "executed.\n\n"
            "The API exposes no approval endpoint, so the decision cannot be "
            "answered from here — the state is shown rather than a button that "
            "would bypass the Phase 6 human-in-the-loop mechanism."
        )
    for error in headline["errors"]:
        st.error(error)


def _perception(run: dict) -> None:
    """Section 11: what happened? Plus section 17's visual honesty."""
    perception = run.get("perception")
    if not perception:
        st.info("No perception output was produced for this run.")
        return

    left, right, changed = st.columns(3)
    left.metric("Incident type", perception["incident_type"])
    right.metric("Severity", perception["severity"])
    changed.metric(
        "Confidence", f"{perception['confidence']:.2f}"
    )

    if perception.get("severity_changed"):
        st.info(
            "Perception revised the severity the raw event arrived with — the "
            "threshold that raised it and the agent that assessed it disagreed."
        )
    if perception.get("requires_immediate_action"):
        st.warning("Perception flagged this as needing immediate action.")

    for item in perception.get("evidence") or []:
        st.markdown(f"- {item}")
    st.caption(f"Produced by: {perception.get('produced_by')}")

    _visual(run)


def _visual(run: dict) -> None:
    """Section 17. Never imply a failure where a frame was simply not read."""
    st.markdown("**Visual analysis**")
    visual = transform.visual_analysis(run)

    if visual["performed"]:
        st.success(visual["message"])
        st.caption(
            "Simulated imagery. The frames are fixtures committed with the "
            "project, not a live camera. Raw image data is never sent to this "
            "dashboard — the API carries the observation as a sentence."
        )
    else:
        st.info(visual["message"])
        st.caption(
            "Not a failure: a frame is read only for incidents where a picture "
            "carries something the telemetry cannot. The API does not report a "
            "frame reference or a VLM confidence, so neither is shown here."
        )


def _mission_analysis(run: dict) -> None:
    analysis = run.get("mission_analysis")
    if not analysis:
        st.info("No mission analysis was produced for this run.")
        return

    outlook, progress, remaining, confidence = st.columns(4)
    outlook.metric("Outlook", analysis["outlook"])
    progress.metric("Progress", f"{analysis['progress']:.0f}%")
    remaining.metric("Remaining", f"{analysis['remaining_work']:.0f}%")
    confidence.metric("Confidence", f"{analysis['confidence']:.2f}")

    if analysis.get("resume_checkpoint"):
        st.markdown(f"**Resume checkpoint** `{analysis['resume_checkpoint']}`")
    else:
        st.markdown("**Resume checkpoint** — none")
    if analysis.get("checkpoint_needed"):
        st.warning("Work would be lost unless a checkpoint is saved.")
    if analysis.get("deadline_at_risk"):
        st.warning("The mission deadline is at risk.")


def _resources(run: dict) -> None:
    resource = run.get("resource_analysis")
    if not resource:
        st.info("No resource analysis was produced for this run.")
        return

    considered, viable, recommended = st.columns(3)
    considered.metric("Considered", resource["considered"])
    viable.metric("Viable", resource["viable"])
    recommended.metric("Recommended", resource.get("recommended_drone") or "—")

    table = transform.candidate_table(resource)
    st.dataframe(table, use_container_width=True, hide_index=True)
    if not table.empty:
        st.plotly_chart(charts.candidate_chart(table), use_container_width=True)
    st.caption(
        "Suitability folds in endurance, proximity, payload and mission "
        "conflict. A disqualified drone failed a hard gate and is not ranked "
        "against the others."
    )


def _safety(run: dict) -> None:
    """Section 13. First-class, and the three verdicts visibly different."""
    safety = run.get("safety")
    decision = run.get("decision") or {}
    if not safety:
        st.info("The safety engine did not rule on this run.")
        return

    verdict = safety["verdict"]
    st.markdown(verdict_badge(verdict), unsafe_allow_html=True)
    st.markdown(f"**Proposed action** `{decision.get('action', '—')}`")
    if decision.get("reasoning"):
        st.caption(decision["reasoning"])

    if verdict == "REJECTED":
        st.error(safety.get("reason") or "The action was refused.")
        if safety.get("failed_checks"):
            st.markdown(
                "**Failed checks** "
                + " ".join(pill(c, "#c62828") for c in safety["failed_checks"]),
                unsafe_allow_html=True,
            )
        st.caption("No tool ran. The world is unchanged.")
    elif verdict == "HUMAN_REQUIRED":
        st.warning(safety.get("reason") or "A person has to approve this action.")
        st.caption(
            "The run is suspended before execution. The API exposes no "
            "approval endpoint, so this dashboard shows the state and does not "
            "offer a button — one here would bypass the existing HITL path."
        )
    else:
        st.success(safety.get("reason") or "Every check passed.")

    for warning in safety.get("warnings") or []:
        st.info(f"Warning: {warning}")

    checks = transform.safety_check_table(safety)
    st.dataframe(checks, use_container_width=True, hide_index=True)
    if not checks.empty:
        st.plotly_chart(
            charts.safety_check_chart(checks, verdict), use_container_width=True
        )


def _execution(run: dict) -> None:
    """Sections 11 and 12: what ran, and what recovery did afterwards."""
    tool = run.get("tool")
    st.markdown("**Execution**")
    if not tool:
        st.info(
            "No tool was executed. Either the action was not approved, or the "
            "run was submitted in advisory mode."
        )
    else:
        left, right = st.columns(2)
        left.metric("Tool", tool["tool_name"])
        right.metric("Status", tool["status"])
        if tool.get("arguments"):
            st.markdown("**Arguments**")
            st.json(tool["arguments"])
            st.caption("Sanitised by the API before it leaves the process.")
        if tool.get("error"):
            st.error(tool["error"])

    st.divider()
    st.markdown("**Mission recovery**")
    recovery = run.get("recovery")
    if not recovery:
        st.info(
            "No recovery was required for this incident. Recovery orchestration "
            "runs only for a reassignment against a mission still being worked."
        )
        return

    status, failed, replacement = st.columns(3)
    status.metric("Status", recovery["status"])
    failed.metric("Failed drone", recovery.get("failed_drone") or "—")
    replacement.metric("Replacement", recovery.get("replacement_drone") or "—")

    before, after = recovery.get("progress_before", 0), recovery.get("progress_after", 0)
    st.markdown(
        f"**Progress** {before:.0f}% before, {after:.0f}% after &nbsp; "
        + pill(
            "resumed from checkpoint" if recovery.get("resumed_from_checkpoint")
            else "no checkpoint resume",
            "#2e7d32" if recovery.get("resumed_from_checkpoint") else "#ef6c00",
        ),
        unsafe_allow_html=True,
    )
    if recovery.get("checkpoint_label"):
        st.markdown(f"**Checkpoint** `{recovery['checkpoint_label']}`")
    if recovery.get("reason"):
        st.caption(recovery["reason"])


def _context(run: dict) -> None:
    """Sections 18 and 19. Operational knowledge and historical memory, apart."""
    st.markdown("**Operational knowledge** — procedures retrieved for this incident")
    knowledge = transform.knowledge_rows(run)
    if knowledge:
        st.dataframe(knowledge, use_container_width=True, hide_index=True)
        st.caption(
            "References only. The passage text is not sent to the dashboard."
        )
    else:
        st.info(
            "No procedure was retrieved. Either knowledge retrieval is not "
            "configured, or nothing in the corpus matched."
        )

    st.divider()
    st.markdown("**Historical memory** — past incidents recalled as precedent")
    precedents = transform.precedent_rows(run)
    if precedents:
        st.dataframe(precedents, use_container_width=True, hide_index=True)
        st.caption(
            "Precedent, not instruction. Current state decides; a past outcome "
            "is context for the decision agent."
        )
    else:
        st.info(
            "No precedent was recalled. Incident memory needs PostgreSQL and a "
            "comparable past incident."
        )


def _timings(run: dict) -> None:
    nodes = run.get("nodes") or []
    if not nodes:
        return
    with st.expander(f"Node timings — {run.get('total_node_ms', 0):.1f} ms total"):
        st.plotly_chart(
            charts.node_latency_chart(transform.node_timing_frame(nodes)),
            use_container_width=True,
        )
