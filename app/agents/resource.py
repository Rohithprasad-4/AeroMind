"""PHASE 4 — Resource Agent. "Which drone can help?"

In: the mission's requirements and a candidate list whose every number —
battery, distance, battery on arrival, reachability, conflicts, whether the
drone could finish the work *and* still recover — was computed by
``score_candidate`` from live state.
Out: the existing :class:`~app.graph.state.ResourceAnalysis`.

**The model ranks; it does not measure.** It returns only a recommendation,
reasoning and a confidence. The ``ResourceCandidate`` list attached to the
result is the deterministic one, unchanged. This is the split that keeps the
architecture honest: a model asked to emit a candidate's battery level will
sooner or later emit the wrong one, and nobody downstream would know.

Two guards on the model's answer, both of which raise rather than correct:

* it may not recommend a drone that is not in the candidate list;
* it may not recommend a drone that failed a hard gate.

Hard gates are availability, capability, reachability and the ability to
finish and recover. Those are not trade-offs to be weighed, so they are not
the model's to weigh — which is also the rule in section 6 of the Phase 4
brief: hard safety constraints stay out of the LLM. The safety engine in
Phase 6 re-checks all of it regardless; this guard is about not producing
nonsense in the first place.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from app.agents.base import SHARED_RESTRICTIONS, ask, provenance
from app.graph.state import ResourceAnalysis, ResourceCandidate
from app.llm.provider import LLMProvider, LLMResponseError

SYSTEM_PROMPT = f"""
You are the fleet-resource analyst for AeroMind, an autonomous drone
operations system. You answer one question: which drone is the best candidate
to take over this work?

You are given the mission's requirements and every other drone in the fleet,
each with figures already computed from live state: battery, distance to the
work, battery remaining on arrival, whether it can reach the work at all,
whether it could finish the work and still recover afterwards, its
capabilities, and any mission it is already committed to. A deterministic
suitability score and its factors are included for reference.

Your responsibilities:
- Compare the viable candidates on operational suitability.
- Recommend one, or recommend none if none is suitable.
- Explain the comparison: why this one, and why not the runner-up.
- Give a calibrated confidence.

Weigh several attributes, not one. Highest battery is NOT the rule. A drone
already close to the work with adequate charge will usually finish sooner than
a fuller drone twenty minutes away. Consider margin after the whole job is
done, travel distance, whether taking the drone would strand a mission of
equal or higher priority, and how much work remains.

Any candidate with a "disqualified_because" value failed a hard gate. It is
not selectable. Do not recommend it, and do not argue with the gate.

Do not invent drones, batteries or distances. If no candidate is suitable,
recommend none and say why — that is a useful answer, not a failure.

{SHARED_RESTRICTIONS}
""".strip()


class ResourceVerdict(BaseModel):
    """Judgement only. Candidate figures stay deterministic."""

    recommended_drone: Optional[str] = Field(
        default=None,
        description="The chosen drone's id, or null when none is suitable.",
    )
    ranking: list[str] = Field(
        default_factory=list,
        description="Viable candidate ids, best first. May be empty.",
    )
    confidence: float = Field(ge=0, le=1, description="How sure you are, 0 to 1.")
    reasoning: str = Field(
        description="Why this candidate, and why not the runner-up. One or two sentences."
    )


class ResourceAgent:
    """LLM-backed candidate selection over deterministically-scored candidates."""

    name = "resource"

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def analyse(
        self,
        facts: dict[str, Any],
        *,
        candidates: Sequence[ResourceCandidate],
    ) -> ResourceAnalysis:
        """Run the agent and return a validated ``ResourceAnalysis``.

        With no viable candidate there is nothing to choose between, so no
        call is made. Asking a model to pick from an empty list invites it to
        pick anyway.
        """
        viable = [c for c in candidates if c.is_viable]

        if not viable:
            reasons = {c.drone_id: c.disqualified_because for c in candidates}
            return ResourceAnalysis(
                candidates=list(candidates),
                recommended_drone=None,
                viable_count=0,
                considered_count=len(candidates),
                confidence=1.0,
                reasoning=f"No viable replacement. Disqualifications: {reasons}",
                produced_by=provenance(self.provider),
            )

        verdict = ask(
            self.provider,
            agent=self.name,
            system=SYSTEM_PROMPT,
            facts=facts,
            schema=ResourceVerdict,
        )

        viable_ids = {c.drone_id for c in viable}
        known_ids = {c.drone_id for c in candidates}
        chosen = verdict.recommended_drone

        if chosen is not None:
            if chosen not in known_ids:
                raise LLMResponseError(
                    f"resource agent recommended {chosen!r}, which is not in the fleet. "
                    f"Known candidates: {sorted(known_ids)}."
                )
            if chosen not in viable_ids:
                disqualified = next(c for c in candidates if c.drone_id == chosen)
                raise LLMResponseError(
                    f"resource agent recommended {chosen!r}, which failed a hard gate: "
                    f"{disqualified.disqualified_because}."
                )

        # Ranking is advisory, so an unknown id in it is dropped rather than
        # raised on: a bad ordering is not a safety problem, a bad pick is.
        ranking = [drone_id for drone_id in verdict.ranking if drone_id in viable_ids]

        return ResourceAnalysis(
            candidates=_ordered(candidates, ranking),
            recommended_drone=chosen,
            viable_count=len(viable),
            considered_count=len(candidates),
            confidence=verdict.confidence,
            reasoning=verdict.reasoning,
            produced_by=provenance(self.provider),
        )


def _ordered(
    candidates: Sequence[ResourceCandidate],
    ranking: Sequence[str],
) -> list[ResourceCandidate]:
    """Apply the agent's ordering to the deterministic candidates.

    The objects are the computed ones; only their order reflects the model's
    opinion. Anything the model did not rank keeps its deterministic position
    at the end, so nothing is lost from the record.
    """
    if not ranking:
        return list(candidates)

    position = {drone_id: index for index, drone_id in enumerate(ranking)}
    return sorted(candidates, key=lambda c: (position.get(c.drone_id, len(position)), -c.suitability))
