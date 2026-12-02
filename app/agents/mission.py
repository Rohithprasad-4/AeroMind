"""PHASE 4 — Mission Agent. "What does this mean for the mission?"

In: the mission record, its checkpoints, how much work sits between the last
checkpoint and now, and the raw incident.
Out: the existing :class:`~app.graph.state.MissionAnalysis`.

**The model supplies judgement; the numbers are copied from state.** Progress,
remaining work, remaining minutes, status, priority and the resume point are
all filled from the facts dict in code. The model is asked only for the
outlook, whether a checkpoint is needed now, whether the deadline is at risk,
and its reasoning. Asking a model to restate a figure it was just given is the
single easiest way to end up with a mission that is 70% complete in the
database and 60% complete in the analysis.

This agent runs in the same LangGraph superstep as perception and resource, so
it cannot see their output. It reasons from the *raw* severity, and the
decision node reconciles that with perception's revision afterwards.

It must not select a replacement drone. That is the resource agent's job, and
this agent is given no candidate data with which to do it.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from app.agents.base import SHARED_RESTRICTIONS, ask, provenance
from app.graph.state import MissionAnalysis, MissionOutlook
from app.llm.provider import LLMProvider
from app.simulator.models import MissionPriority, MissionStatus

SYSTEM_PROMPT = f"""
You are the mission-state analyst for AeroMind, an autonomous drone operations
system. You answer one question: what does this incident mean for the mission?

You are given the mission record, its saved checkpoints, and how much work has
been done since the last one.

Your responsibilities:
- Judge the mission's outlook:
    UNAFFECTED     the incident does not threaten completion
    RECOVERABLE    the same drone can most likely finish
    NEEDS_HANDOVER the work remains but another drone will have to do it
    ABANDON        finishing is not worth the risk or the resources
- Say whether a checkpoint must be saved now, before anything else happens.
  Work done since the last checkpoint is work that would be repeated.
- Say whether the deadline is at risk.
- Explain the operational impact in one or two sentences.

Weigh mission priority against remaining work and the severity of the
incident. A HIGH-priority mission at 90% is worth recovering; a LOW-priority
one at 10% with a critical fault usually is not.

Do not restate progress, remaining work or the resume point: those are given
to you and are recorded from live state. Judge them.

Do not select a replacement drone, and do not speculate about which drones
exist. You have not been shown the fleet, and a separate analyst handles it.

{SHARED_RESTRICTIONS}
""".strip()


class MissionVerdict(BaseModel):
    """Judgement only. Every figure comes from state, not from the model."""

    outlook: MissionOutlook = Field(description="UNAFFECTED, RECOVERABLE, NEEDS_HANDOVER or ABANDON.")
    checkpoint_needed: bool = Field(
        description="True when work would be lost unless a checkpoint is saved now."
    )
    deadline_at_risk: bool = Field(default=False, description="True when the deadline is threatened.")
    confidence: float = Field(ge=0, le=1, description="How sure you are, 0 to 1.")
    reasoning: str = Field(description="The operational impact, in one or two sentences.")


class MissionAgent:
    """LLM-backed mission analysis. Composes the existing output contract."""

    name = "mission"

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def analyse(self, facts: dict[str, Any]) -> MissionAnalysis:
        """Run the agent and return a validated ``MissionAnalysis``."""
        mission: Optional[dict] = facts.get("mission")

        if mission is None:
            # No mission, nothing to judge, no reason to spend a call. The
            # cheapest correct answer is the one that does not involve a model.
            return MissionAnalysis(
                outlook=MissionOutlook.UNAFFECTED,
                confidence=1.0,
                reasoning="The drone is not carrying a mission; nothing to recover.",
                produced_by=provenance(self.provider),
            )

        verdict = ask(
            self.provider,
            agent=self.name,
            system=SYSTEM_PROMPT,
            facts=facts,
            schema=MissionVerdict,
        )

        # Figures come from state. The model's opinion of them does not enter.
        return MissionAnalysis(
            mission_id=mission["id"],
            status=MissionStatus(mission["status"]),
            priority=MissionPriority(mission["priority"]),
            progress=mission["progress_percent"],
            remaining_work=mission["remaining_work_percent"],
            remaining_minutes=mission["remaining_minutes"],
            resume_checkpoint=mission["resume_point"],
            outlook=verdict.outlook,
            checkpoint_needed=verdict.checkpoint_needed,
            deadline_at_risk=verdict.deadline_at_risk,
            confidence=verdict.confidence,
            reasoning=verdict.reasoning,
            produced_by=provenance(self.provider),
        )
