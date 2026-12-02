"""PHASE 6 — security response tools.

    MUTATING  send_security_alert

One tool, and the only action in the system whose consequences leave the
fleet — which is why it lives in its own module and why
``settings.safety_require_human_for_security_alert`` defaults to on. It moves
no aircraft and changes no drone state; what it changes is who is involved.

It is nonetheless a **mutating** tool in the sense this layer cares about: it
has an external effect, so it requires a safety approval like any other. A
"harmless" action that fires without authorisation is exactly how an alerting
system loses the trust of the people it alerts.

There is no security agent. Section 4 of the specification rules one out, and
it would not earn its place: the perception and decision agents already produce
everything this path needs.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.graph.state import ActionType, ToolResult
from app.simulator.models import IncidentStatus
from app.tools.base import ToolContext, ToolError, mutating, success

logger = logging.getLogger(__name__)


@mutating(ActionType.SEND_SECURITY_ALERT)
def send_security_alert(ctx: ToolContext, incident_id: Optional[str] = None) -> ToolResult:
    """Raise an incident with the security workflow.

    In a deployed system this would post to whatever the site actually uses. In
    the simulator it builds the alert payload from real incident state and
    marks the incident as awaiting a response, so the alert is recorded and the
    run leaves a trace someone can audit.

    The payload is assembled from the incident record, not from anything a
    model wrote: an alert that misstates where or what is worse than no alert.
    """
    if not incident_id:
        raise ToolError("a security alert needs an incident id")
    if incident_id not in ctx.sim.incidents:
        raise ToolError(f"no such incident: {incident_id}")

    incident = ctx.sim.get_incident(incident_id)
    drone = ctx.sim.get_drone(incident.drone_id)

    payload = {
        "incident_id": incident.id,
        "type": incident.type.value,
        "severity": incident.severity.value,
        "confidence": round(incident.confidence, 3),
        "detected_at": incident.detected_at.isoformat(),
        "reporting_drone": drone.id,
        "latitude": (incident.coordinates or drone.coordinates).latitude,
        "longitude": (incident.coordinates or drone.coordinates).longitude,
        "mission_id": incident.mission_id,
        "image_available": incident.image_path is not None,
    }

    # The incident is now with a human responder rather than with the system.
    previous = incident.status
    incident.status = IncidentStatus.AWAITING_APPROVAL

    logger.info(
        "security alert raised for %s (%s, %s)",
        incident.id,
        incident.type.value,
        incident.severity.value,
    )

    return success(
        "send_security_alert",
        {"incident_id": incident_id},
        message=(
            f"Security alert raised for {incident.id} "
            f"({incident.type.value}, {incident.severity.value}); "
            f"incident {previous.value} -> {incident.status.value}. No aircraft moved."
        ),
        updated_state={"alert": payload, "incident_status": incident.status.value},
    )
