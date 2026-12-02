"""PHASE 11 — what the maintenance layer produces, and the vocabulary for it.

Deliberately not in :mod:`app.graph.state`. Maintenance is not part of the
incident graph — it runs periodically over history, not in response to an
event — and putting its contracts alongside the graph's would suggest
otherwise. The layer owns its own models.

Nothing here is a prediction. A signal is a count of things that already
happened, a recommendation is an argument built from those counts, and both
are readable by a person who never asks the model anything.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class MaintenanceStatus(str, Enum):
    """The lifecycle of one recommendation.

    Three states and no more. ``RECOMMENDED`` and ``ACKNOWLEDGED`` are both
    *active* — the drone stays out of future assignments either way — and
    ``RESOLVED`` is the only one that gives it back. Acknowledgement is a
    human saying "seen", not a human saying "fixed".
    """

    RECOMMENDED = "RECOMMENDED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"


ACTIVE_STATUSES = (MaintenanceStatus.RECOMMENDED, MaintenanceStatus.ACKNOWLEDGED)


class MaintenanceSeverity(str, Enum):
    """How much the evidence warrants.

    ``ADVISORY`` is a note for a reviewer and does not ground the drone.
    ``INSPECT`` and ``GROUND`` both do; the difference is urgency, and it is
    the count of independent signals rather than any one of them.
    """

    ADVISORY = "ADVISORY"
    INSPECT = "INSPECT"
    GROUND = "GROUND"


# Severities that keep a drone out of future assignments. An advisory does
# not: flagging an airframe on a single soft signal would ground a fleet.
GROUNDING_SEVERITIES = (MaintenanceSeverity.INSPECT, MaintenanceSeverity.GROUND)


class MaintenanceSignal(BaseModel):
    """One countable thing that happened, with what it was counted against.

    The unit of evidence. A signal carries its own threshold so a reviewer
    reading "3 of 3" never has to go and find the configuration to know
    whether that was the line, and ``incident_ids`` points at the records the
    count came from.
    """

    name: str
    description: str
    observations: int = 0
    threshold: int = 1
    window_days: int = 0
    incident_ids: list[str] = Field(default_factory=list)
    detail: str = ""

    @property
    def fired(self) -> bool:
        return self.observations >= self.threshold

    def summarise(self) -> str:
        return f"{self.description} ({self.observations} of {self.threshold} in {self.window_days}d)"


class MaintenanceRecommendation(BaseModel):
    """What the review concluded about one drone.

    ``recommended`` is the deterministic policy's, always. An LLM may write
    ``reason`` and may qualify its confidence, but it cannot flip this field —
    which is the whole of the boundary in section 8.

    Explainable by construction: ``signals`` holds every check that ran with
    its counts, and ``evidence`` is the same thing as lines a person can read.
    A reviewer can answer "why was D1 flagged?" without asking a model.
    """

    drone_id: str
    recommended: bool = False
    severity: MaintenanceSeverity = MaintenanceSeverity.ADVISORY
    reason: str = ""
    evidence: list[str] = Field(default_factory=list)
    signals: list[MaintenanceSignal] = Field(default_factory=list)
    incident_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)
    generated_at: Optional[datetime] = None
    produced_by: str = "deterministic"
    # Set when the drone was airborne at review time. The recommendation is
    # still recorded and still constrains future assignments; what it does not
    # do is pull an aircraft out of the sky (section 13).
    deferred_flagging: bool = False

    @property
    def fired_signals(self) -> list[MaintenanceSignal]:
        return [signal for signal in self.signals if signal.fired]

    @property
    def grounds_the_drone(self) -> bool:
        """Whether this keeps the drone out of future assignments."""
        return self.recommended and self.severity in GROUNDING_SEVERITIES

    def to_evidence_payload(self) -> dict:
        """What is stored in ``maintenance_events.evidence``, as plain JSON."""
        return {
            "severity": self.severity.value,
            "confidence": round(self.confidence, 3),
            "produced_by": self.produced_by,
            "incident_ids": list(self.incident_ids),
            "signals": [
                {
                    "name": signal.name,
                    "observations": signal.observations,
                    "threshold": signal.threshold,
                    "window_days": signal.window_days,
                    "fired": signal.fired,
                    "detail": signal.detail,
                }
                for signal in self.signals
            ],
            "evidence": list(self.evidence),
        }


class MaintenanceReview(BaseModel):
    """One pass over the fleet.

    Returned rather than printed, so the demo can show it, a test can assert
    on it, and a future scheduler has something to log.
    """

    reviewed_at: Optional[datetime] = None
    window_days: int = 0
    assessed: list[MaintenanceRecommendation] = Field(default_factory=list)
    flagged: list[str] = Field(default_factory=list)
    deferred: list[str] = Field(default_factory=list)
    persisted: int = 0
    reused: int = 0

    @property
    def recommendations(self) -> list[MaintenanceRecommendation]:
        return [item for item in self.assessed if item.recommended]

    def summary(self) -> str:
        return (
            f"{len(self.assessed)} drones reviewed over {self.window_days}d: "
            f"{len(self.recommendations)} recommended, {len(self.flagged)} flagged, "
            f"{len(self.deferred)} deferred, {self.persisted} events written, "
            f"{self.reused} updated"
        )
