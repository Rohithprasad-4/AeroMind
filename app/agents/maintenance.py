"""PHASE 11 — Maintenance Agent. "Is this drone repeatedly unreliable?"

Runs daily, outside the incident workflow, over history rather than live state.

Signals: repeated incomplete missions, recurring battery interruptions, GPS and
communication incidents, how often a drone needed recovery, and whether a
recommendation is already open against it. Those are counted in
:mod:`app.maintenance.signals`, and the decision is made in
:mod:`app.maintenance.policy` — deterministically, with no model involved.

**What this agent adds, and all it adds: words.** It reads the same structured
signals the policy read and writes a better sentence than a template can. It
may also lower confidence when the evidence looks thin to it. What it cannot
do is decide: ``recommended`` and ``severity`` arrive already set and are
copied through unchanged, so a model that says "do not use D1" has written a
sentence about D1 and nothing more. The deterministic policy remains
authoritative, the drone is excluded by a database row rather than by prose,
and a test asserts both.

Not a predictive-maintenance model. Nothing is regressed, forecast or learned;
every conclusion is a count against a threshold, and both are in the output.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from app.agents.base import SHARED_RESTRICTIONS, ask, provenance
from app.llm.provider import LLMProvider
from app.maintenance.models import MaintenanceRecommendation

SYSTEM_PROMPT = f"""
You are the fleet reliability specialist for AeroMind, an autonomous drone
operations system. You are shown the maintenance signals gathered for one
drone over a review window, together with the conclusion a deterministic
policy has already reached from them.

You answer one question: how should that conclusion be explained to the
engineer who will act on it?

Your responsibilities:
- Write one or two sentences a maintenance engineer can act on, citing the
  specific counts you were given.
- Say which subsystem the evidence points at, when it points at one.
- Give a calibrated confidence in the evidence — not in your wording.

What you are NOT doing here:
- You are not deciding whether maintenance is required. That decision is
  already made, it is in the payload, and it is not yours to revisit. Do not
  argue with it, do not soften it, and do not escalate it.
- You are not choosing a severity. That too is given.
- You cannot ground a drone, change an assignment, cancel a mission, call a
  tool or write to a database. A drone is excluded from future assignments by
  a persisted maintenance event, never by anything you write.
- You are not predicting a failure. You have counts of things that already
  happened and nothing else; do not estimate a remaining lifetime, a failure
  probability, or a date.

How to judge the evidence:
- Several different kinds of fault on one airframe is a stronger signal than
  the same fault repeating, and worth saying so.
- A count that only just cleared its threshold is weaker than one well over
  it. Say which you are looking at.
- Counts come from concluded incidents only, so the true figure may be
  slightly higher. Do not inflate it to compensate.

{SHARED_RESTRICTIONS}
""".strip()


class MaintenanceVerdict(BaseModel):
    """What the model is entitled to write. Nothing more.

    Note what is absent: no ``recommended``, no ``severity``, no drone id, no
    action. There is no field in which to overturn the policy, which is why
    the boundary holds without anything having to check for it.
    """

    reason: str = Field(
        description="One or two sentences for a maintenance engineer, citing the counts."
    )
    subsystem: Optional[str] = Field(
        default=None,
        description="The subsystem the evidence points at, if it points at one.",
    )
    confidence: float = Field(
        ge=0, le=1, description="How strong the evidence is, 0 to 1."
    )
    reasoning: str = Field(description="One sentence on how you read the evidence.")


class MaintenanceAgent:
    """LLM-backed explanation of a decision that was already made.

    Holds a provider and nothing else. It cannot reach the simulator, the
    repositories or the tools, and a test asserts its instance attributes are
    exactly ``{"provider"}``.
    """

    name = "maintenance"

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def explain(
        self,
        facts: dict[str, Any],
        *,
        recommendation: MaintenanceRecommendation,
    ) -> MaintenanceRecommendation:
        """Return the same recommendation with better prose.

        ``recommended``, ``severity``, ``signals``, ``evidence`` and
        ``incident_ids`` are copied through untouched — they are the
        deterministic policy's and the audit trail's. Only ``reason``,
        ``confidence`` and ``produced_by`` change.

        Confidence may be lowered but never raised: a model is entitled to
        doubt evidence it finds thin, and not entitled to be more certain
        about counts than arithmetic already was.
        """
        verdict = ask(
            self.provider,
            agent=self.name,
            system=SYSTEM_PROMPT,
            facts=facts,
            schema=MaintenanceVerdict,
        )

        explained = recommendation.model_copy(deep=True)
        explained.reason = _with_subsystem(verdict)
        explained.confidence = min(recommendation.confidence, verdict.confidence)
        explained.produced_by = provenance(self.provider)
        return explained


def _with_subsystem(verdict: MaintenanceVerdict) -> str:
    reason = verdict.reason.strip()
    if verdict.subsystem and verdict.subsystem.lower() not in reason.lower():
        return f"{reason} Suspected subsystem: {verdict.subsystem}."
    return reason


def maintenance_facts(recommendation: MaintenanceRecommendation) -> dict[str, Any]:
    """The structured payload the agent reasons over.

    Section 3: no raw database dump reaches a model. This is counts,
    thresholds and the decision already taken — the same numbers the policy
    used, in the same shapes, so the explanation cannot cite a figure that
    did not come from the history.
    """
    return {
        "drone_id": recommendation.drone_id,
        "decision": {
            "maintenance_recommended": recommendation.recommended,
            "severity": recommendation.severity.value,
            "decided_by": "deterministic policy",
            "note": (
                "Already decided. Explain it; do not revisit it. Nothing you "
                "write can change whether this drone is excluded from future "
                "assignments — a persisted maintenance event does that."
            ),
        },
        "signals": [
            {
                "name": signal.name,
                "description": signal.description,
                "observations": signal.observations,
                "threshold": signal.threshold,
                "window_days": signal.window_days,
                "fired": signal.fired,
                "detail": signal.detail,
            }
            for signal in recommendation.signals
        ],
        "evidence": list(recommendation.evidence),
        "incident_ids": list(recommendation.incident_ids),
        "deterministic_confidence": round(recommendation.confidence, 3),
    }
