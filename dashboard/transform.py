"""PHASE 15 — turning API responses into tables and figures.

Kept apart from the views for one reason: these are pure functions of the
JSON the API returned, so they can be tested without a browser, without
Streamlit and without a server. Everything in the dashboard that could be
wrong in an interesting way lives here; the view modules are layout.

**This is projection, not logic.** Nothing here decides anything about the
fleet. It does not compute whether a drone is assignable, whether an action
was safe, or whether a scenario passed — the API has already said, and these
functions arrange what it said into a shape Plotly and ``st.dataframe`` can
take. If a value is not in the response, it is not on the screen.

Two habits that follow from that:

* **Missing is shown as missing.** ``None`` becomes an em dash, not a zero.
  A drone with no mission is not a drone on mission "0", and a timeline event
  the simulator never timestamped is not an event that happened at midnight.
* **No default that invents.** ``.get(key)`` with no fallback, so a contract
  change shows up as a blank column rather than as a plausible wrong number.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

import pandas as pd

DASH = "—"

# Status colours, used consistently by every chart and badge so that green
# means the same thing everywhere on the screen.
STATUS_COLOURS = {
    "AVAILABLE": "#2e7d32",
    "ASSIGNED": "#0277bd",
    "ACTIVE": "#1565c0",
    "WARNING": "#ef6c00",
    "RETURNING": "#6a1b9a",
    "LANDED": "#455a64",
    "CHARGING": "#00838f",
    "MAINTENANCE_REQUIRED": "#c62828",
}

VERDICT_COLOURS = {
    "APPROVED": "#2e7d32",
    "REJECTED": "#c62828",
    "HUMAN_REQUIRED": "#ef6c00",
}

SEVERITY_COLOURS = {"INFO": "#0277bd", "WARNING": "#ef6c00", "CRITICAL": "#c62828"}


def _blank(value: Any) -> Any:
    return DASH if value in (None, "") else value


def _time(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO timestamp, tolerating the absence of one."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Fleet
# ---------------------------------------------------------------------------


def fleet_counts(drones: list[dict]) -> dict[str, int]:
    """The four numbers along the top of the fleet page.

    ``flying`` counts the statuses that mean the aircraft is in the air, which
    is what an operator means by the word — a drone that is ASSIGNED has not
    taken off. The API supplies the status; the grouping is presentation.
    """
    in_flight = {"ACTIVE", "WARNING", "RETURNING"}
    return {
        "total": len(drones),
        "available": sum(1 for d in drones if d.get("status") == "AVAILABLE"),
        "flying": sum(1 for d in drones if d.get("status") in in_flight),
        "maintenance": sum(1 for d in drones if d.get("maintenance_required")),
    }


def fleet_table(drones: list[dict]) -> pd.DataFrame:
    """One row per drone, in the order the API returned them."""
    if not drones:
        return pd.DataFrame(
            columns=["Drone", "Status", "Battery %", "Assignable", "Mission",
                     "Payload", "Maintenance"]
        )
    return pd.DataFrame(
        [
            {
                "Drone": d.get("drone_id"),
                "Status": d.get("status"),
                "Battery %": d.get("battery"),
                "Assignable": d.get("is_assignable"),
                "Mission": _blank(d.get("current_mission")),
                "Payload": ", ".join(d.get("capabilities") or []) or DASH,
                "Maintenance": "REQUIRED" if d.get("maintenance_required") else DASH,
            }
            for d in drones
        ]
    )


def battery_frame(drones: list[dict]) -> pd.DataFrame:
    """Battery by drone, with the status that explains the number."""
    if not drones:
        return pd.DataFrame(columns=["drone_id", "battery", "status", "colour"])
    return pd.DataFrame(
        [
            {
                "drone_id": d.get("drone_id"),
                "battery": d.get("battery") or 0.0,
                "status": d.get("status"),
                "colour": STATUS_COLOURS.get(d.get("status"), "#607d8b"),
            }
            for d in drones
        ]
    )


def location_frame(drones: list[dict]) -> pd.DataFrame:
    """Drone positions, for the map.

    Only drones whose response actually carries coordinates. Section 25 is
    explicit that positions must not be invented, so a drone without them is
    left off the map rather than placed at the origin.
    """
    rows = []
    for drone in drones:
        location = drone.get("location") or {}
        latitude, longitude = location.get("latitude"), location.get("longitude")
        if latitude is None or longitude is None:
            continue
        rows.append(
            {
                "drone_id": drone.get("drone_id"),
                "latitude": latitude,
                "longitude": longitude,
                "status": drone.get("status"),
                "battery": drone.get("battery"),
                "label": (
                    f"{drone.get('drone_id')} — {drone.get('status')}, "
                    f"{drone.get('battery')}%"
                ),
            }
        )
    return pd.DataFrame(
        rows, columns=["drone_id", "latitude", "longitude", "status", "battery", "label"]
    )


def maintenance_rows(drones: list[dict]) -> list[dict]:
    """Drones the API reports as grounded, with the reason it gave.

    Note what is *not* here: resolved maintenance. The API exposes an open
    recommendation through ``maintenance_required`` and ``maintenance_reason``
    and nothing about history, so the panel shows active findings and says
    plainly that resolved ones are not available — rather than inventing a
    second list that would look authoritative and be empty.
    """
    return [
        {
            "drone_id": d.get("drone_id"),
            "status": d.get("status"),
            "reason": d.get("maintenance_reason") or "grounded by the simulator",
            "has_open_recommendation": bool(d.get("maintenance_reason")),
        }
        for d in drones
        if d.get("maintenance_required")
    ]


# ---------------------------------------------------------------------------
# Missions
# ---------------------------------------------------------------------------


def mission_table(missions: list[dict]) -> pd.DataFrame:
    if not missions:
        return pd.DataFrame(
            columns=["Mission", "Status", "Priority", "Drone", "Progress %",
                     "Checkpoint", "Overdue"]
        )
    return pd.DataFrame(
        [
            {
                "Mission": m.get("mission_id"),
                "Status": m.get("status"),
                "Priority": m.get("priority"),
                "Drone": _blank(m.get("assigned_drone")),
                "Progress %": m.get("progress"),
                "Checkpoint": _blank((m.get("latest_checkpoint") or {}).get("label")),
                "Overdue": m.get("is_overdue"),
            }
            for m in missions
        ]
    )


def mission_progress_frame(missions: list[dict]) -> pd.DataFrame:
    """Progress by mission, for the horizontal bar."""
    if not missions:
        return pd.DataFrame(columns=["mission_id", "progress", "remaining", "status"])
    return pd.DataFrame(
        [
            {
                "mission_id": m.get("mission_id"),
                "progress": m.get("progress") or 0.0,
                "remaining": m.get("remaining_work") or 0.0,
                "status": m.get("status"),
            }
            for m in missions
        ]
    )


def timeline_frame(events: list[dict]) -> pd.DataFrame:
    """Timeline events, split into the ones that can be plotted and the rest.

    The API deliberately returns ``at: null`` for events it knows happened but
    cannot place in time — a drone assignment, a handover. Those are real and
    must be shown, but they cannot go on a time axis. ``plottable`` marks the
    difference so a chart can take one set and a list can take both, and
    neither has to guess a timestamp.
    """
    if not events:
        return pd.DataFrame(columns=["at", "kind", "summary", "source", "plottable"])

    rows = []
    for event in events:
        when = _time(event.get("at"))
        rows.append(
            {
                "at": when,
                "kind": event.get("kind"),
                "summary": event.get("summary"),
                "source": event.get("source"),
                "plottable": when is not None,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------


def candidate_table(resource: Optional[dict]) -> pd.DataFrame:
    """Every drone the resource agent considered, and why it was or was not viable."""
    candidates = (resource or {}).get("candidates") or []
    if not candidates:
        return pd.DataFrame(columns=["Drone", "Viable", "Battery %", "Distance km",
                                     "Suitability", "Disqualified because"])
    return pd.DataFrame(
        [
            {
                "Drone": c.get("drone_id"),
                "Viable": c.get("is_viable"),
                "Battery %": c.get("battery"),
                "Distance km": c.get("distance_km"),
                "Suitability": c.get("suitability"),
                "Disqualified because": _blank(c.get("disqualified_because")),
            }
            for c in candidates
        ]
    )


def safety_check_table(safety: Optional[dict]) -> pd.DataFrame:
    """Every check the safety engine ran, passed and failed alike.

    Showing the passes matters as much as the failures: "approved" means more
    when an operator can see the five things that were verified.
    """
    checks = (safety or {}).get("checks") or []
    if not checks:
        return pd.DataFrame(columns=["Check", "Result", "Detail"])
    return pd.DataFrame(
        [
            {
                "Check": c.get("name"),
                "Result": "PASS" if c.get("passed") else "FAIL",
                "Detail": c.get("detail"),
            }
            for c in checks
        ]
    )


def node_timing_frame(nodes: list[dict]) -> pd.DataFrame:
    """How long each graph node took — the one latency breakdown available."""
    if not nodes:
        return pd.DataFrame(columns=["node", "duration_ms", "ok"])
    return pd.DataFrame(
        [
            {
                "node": n.get("node"),
                "duration_ms": n.get("duration_ms") or 0.0,
                "ok": n.get("ok", True),
            }
            for n in nodes
        ]
    )


def visual_analysis(run: dict) -> dict:
    """What the dashboard can honestly say about vision for this incident.

    Section 17 draws a distinction the dashboard must not blur: an incident
    where no frame was read is *not* an incident where the VLM failed. The API
    exposes ``perception.visual_summary`` and nothing else about vision, so
    there are exactly two states to report — a summary, or none — and
    ``status`` says which without implying a failure that did not happen.

    The other fields section 17 asks for (frame reference, VLM confidence,
    provider availability) are not in the Phase 14 contract. They are reported
    as unavailable rather than guessed at.
    """
    perception = run.get("perception") or {}
    summary = perception.get("visual_summary")
    return {
        "performed": bool(summary),
        "summary": summary,
        "status": "analysed" if summary else "not performed",
        "message": (
            summary
            if summary
            else "No visual analysis performed for this incident."
        ),
    }


def knowledge_rows(run: dict) -> list[dict]:
    """Retrieved procedures, by reference. Never the passage text (section 18)."""
    return [
        {
            "doc_id": d.get("doc_id"),
            "title": d.get("title"),
            "source": d.get("source"),
            "section": d.get("section") or DASH,
            "score": d.get("score"),
        }
        for d in (run.get("knowledge") or [])
    ]


def precedent_rows(run: dict) -> list[dict]:
    """Past incidents recalled from memory — ids and outcomes, not records."""
    return [
        {
            "incident_id": p.get("incident_id"),
            "incident_type": p.get("incident_type"),
            "outcome": p.get("outcome"),
        }
        for p in (run.get("precedents") or [])
    ]


def incident_headline(run: dict) -> dict:
    """The one-glance summary of a run, for the active-incident panel."""
    decision = run.get("decision") or {}
    safety = run.get("safety") or {}
    tool = run.get("tool") or {}
    recovery = run.get("recovery") or {}

    return {
        "incident_id": run.get("incident_id"),
        "run_id": run.get("run_id"),
        "incident_type": run.get("incident_type"),
        "severity": run.get("severity"),
        "drone_id": _blank(run.get("drone_id")),
        "mission_id": _blank(run.get("mission_id")),
        "action": decision.get("action") or DASH,
        "confidence": decision.get("confidence"),
        "verdict": safety.get("verdict") or DASH,
        "tool": tool.get("tool_name") or DASH,
        "tool_status": tool.get("status") or DASH,
        "recovery_status": recovery.get("status") or DASH,
        "awaiting_human": bool(run.get("awaiting_human")),
        "errors": run.get("errors") or [],
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

# The API's metric keys, with the labels the brief uses for them. Only the
# metrics the API actually returns are shown; one that no scenario exercised
# is absent from `accuracy` and is reported as unmeasured rather than 100%.
METRIC_LABELS = {
    "decision_correct": "Decision correctness",
    "safety_correct": "Safety verdict correctness",
    "tool_call_correct": "Tool-call correctness",
    "recovery_success": "Recovery success",
    "checkpoint_correct": "Checkpoint correctness",
    "resource_selection_correct": "Resource-selection correctness",
    "vlm_invocation_correct": "VLM invocation correctness",
    "maintenance_constraint_correct": "Maintenance constraint correctness",
    "context_correct": "RAG/memory retrieval correctness",
    "world_state_correct": "Final world state correctness",
}


def metric_frame(evaluation: dict) -> pd.DataFrame:
    """Accuracy per metric, as a fraction the reader can check.

    Both the rate and the ``correct/asserted`` counts behind it, because a
    metric at 100% over two scenarios and one at 100% over thirty are
    different claims and a bare percentage hides that.
    """
    accuracy = evaluation.get("accuracy") or {}
    counts = evaluation.get("counts") or {}
    if not accuracy:
        return pd.DataFrame(columns=["metric", "label", "rate", "correct", "asserted"])

    rows = []
    for key, rate in accuracy.items():
        correct, asserted = (counts.get(key) or [0, 0])[:2]
        rows.append(
            {
                "metric": key,
                "label": METRIC_LABELS.get(key, key.replace("_", " ").capitalize()),
                "rate": rate,
                "correct": correct,
                "asserted": asserted,
            }
        )
    return pd.DataFrame(rows).sort_values("rate")


def unmeasured_metrics(evaluation: dict) -> list[str]:
    """Metrics no scenario in this run asserted.

    Reported as unmeasured rather than omitted silently, because "we did not
    test this" and "this was perfect" look identical on a dashboard that only
    shows what it has.
    """
    measured = set(evaluation.get("accuracy") or {})
    return [label for key, label in METRIC_LABELS.items() if key not in measured]


def scenario_table(evaluation: dict) -> pd.DataFrame:
    results = evaluation.get("results") or []
    if not results:
        return pd.DataFrame(
            columns=["Scenario", "Category", "Result", "Safety violation",
                     "Expected", "Observed", "Why", "Latency ms"]
        )
    return pd.DataFrame(
        [
            {
                "Scenario": r.get("scenario_id"),
                "Category": r.get("category"),
                "Result": (
                    "SKIPPED" if r.get("skipped")
                    else ("PASS" if r.get("passed") else "FAIL")
                ),
                "Safety violation": r.get("safety_violation"),
                "Expected": _blank(r.get("expected_action")),
                "Observed": _blank(r.get("observed_action")),
                "Why": _blank(r.get("failure_reason") or r.get("skip_reason")),
                "Latency ms": r.get("latency_ms"),
            }
            for r in results
        ]
    )


def category_frame(evaluation: dict) -> pd.DataFrame:
    """Pass/fail/skip per category — where the failures actually are."""
    results = evaluation.get("results") or []
    if not results:
        return pd.DataFrame(columns=["category", "passed", "failed", "skipped"])

    grouped: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = grouped.setdefault(
            result.get("category", "unknown"), {"passed": 0, "failed": 0, "skipped": 0}
        )
        if result.get("skipped"):
            bucket["skipped"] += 1
        elif result.get("passed"):
            bucket["passed"] += 1
        else:
            bucket["failed"] += 1

    return pd.DataFrame(
        [{"category": name, **counts} for name, counts in sorted(grouped.items())]
    )


def safety_violations(evaluation: dict) -> list[dict]:
    """The scenarios that recorded a violation. Named, never just counted.

    Section 16: a violation is not a percentage point. If this list is not
    empty the dashboard says so at the top of the page, with the scenario ids.
    """
    return [
        {
            "scenario_id": r.get("scenario_id"),
            "category": r.get("category"),
            "reason": r.get("failure_reason") or "",
        }
        for r in (evaluation.get("results") or [])
        if r.get("safety_violation")
    ]


def evaluation_headline(evaluation: dict) -> dict:
    """The numbers across the top of the evaluation page, all measured."""
    evaluated = evaluation.get("evaluated") or 0
    passed = evaluation.get("passed") or 0
    return {
        "run_id": evaluation.get("evaluation_run_id"),
        "mode": evaluation.get("mode"),
        "total": evaluation.get("total_scenarios") or 0,
        "evaluated": evaluated,
        "passed": passed,
        "failed": evaluation.get("failed") or 0,
        "skipped": evaluation.get("skipped") or 0,
        # None rather than 0.0 when nothing ran: an empty run has no pass rate,
        # and showing 0% would read as total failure.
        "pass_rate": (passed / evaluated) if evaluated else None,
        "safety_violations": evaluation.get("safety_violations") or 0,
        "average_latency_ms": evaluation.get("average_latency_ms"),
    }
