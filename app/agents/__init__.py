"""PHASE 4 — LLM-backed analysis agents.

Three agents, one question each, and all three produce the Pydantic contracts
defined back in Phase 3:

    PerceptionAgent  "what happened?"                     -> PerceptionOutput
    MissionAgent     "what does it mean for the mission?"  -> MissionAnalysis
    ResourceAgent    "which drone can help?"               -> ResourceAnalysis
    DecisionAgent    "what should we do?"                  -> DecisionOutput

None of them can act. They receive real state assembled by
:mod:`app.graph.facts`, return judgement, and the deterministic layers decide
what to do with it. The decision agent proposes an action; the Phase 6 safety
engine decides whether it is ever carried out.

The maintenance agent is Phase 12 and remains a stub here.
"""

from app.agents.decision import DecisionAgent, DecisionVerdict
from app.agents.mission import MissionAgent, MissionVerdict
from app.agents.perception import PerceptionAgent, PerceptionVerdict
from app.agents.resource import ResourceAgent, ResourceVerdict

__all__ = [
    "DecisionAgent",
    "DecisionVerdict",
    "MissionAgent",
    "MissionVerdict",
    "PerceptionAgent",
    "PerceptionVerdict",
    "ResourceAgent",
    "ResourceVerdict",
]
