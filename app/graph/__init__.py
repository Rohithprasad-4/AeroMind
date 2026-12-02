"""PHASE 3 — LangGraph orchestration.

    from app.graph import build_workflow, run_incident

    ctx, graph = build_workflow(sim)
    final = run_incident(ctx, incident, graph=graph)
    final["decision"].action        # -> ActionType

Agents communicate through the typed state in :mod:`app.graph.state`, never
through natural-language messages.

Pass ``llm=`` to :func:`build_workflow` and all four nodes run their agents
(Phase 4 for the three analyses, Phase 5 for the decision) instead of their
deterministic implementations. Same graph, same state contract, same tests —
only ``produced_by`` differs.
"""

from app.graph import facts
from app.graph.nodes import (
    WorkflowContext,
    build_nodes,
    deterministic_decision,
    deterministic_mission,
    deterministic_perception,
    deterministic_resource,
    score_candidate,
    scored_candidates,
)
from app.graph.state import (
    ActionType,
    AeroMindState,
    DecisionOutput,
    MissionAnalysis,
    MissionOutlook,
    NodeTrace,
    PerceptionOutput,
    ResourceAnalysis,
    ResourceCandidate,
    SafetyVerdict,
    initial_state,
)
from app.graph.workflow import (
    ANALYSIS_NODES,
    DECISION_NODE,
    HUMAN_NODE,
    SAFETY_NODE,
    TOOL_NODE,
    awaiting_human,
    build_graph,
    build_workflow,
    compile_graph,
    resume_with_human,
    run_incident,
    KNOWLEDGE_NODE,
    MEMORY_NODE,
    PLANNER_NODE,
    RECOVERY_NODE,
    thread_config,
)

__all__ = [
    "ANALYSIS_NODES",
    "DECISION_NODE",
    "HUMAN_NODE",
    "SAFETY_NODE",
    "TOOL_NODE",
    "awaiting_human",
    "resume_with_human",
    "KNOWLEDGE_NODE",
    "MEMORY_NODE",
    "PLANNER_NODE",
    "RECOVERY_NODE",
    "thread_config",
    "ActionType",
    "AeroMindState",
    "DecisionOutput",
    "MissionAnalysis",
    "MissionOutlook",
    "NodeTrace",
    "PerceptionOutput",
    "ResourceAnalysis",
    "ResourceCandidate",
    "SafetyVerdict",
    "WorkflowContext",
    "build_graph",
    "deterministic_decision",
    "deterministic_mission",
    "deterministic_perception",
    "deterministic_resource",
    "facts",
    "build_nodes",
    "build_workflow",
    "compile_graph",
    "initial_state",
    "run_incident",
    "score_candidate",
    "scored_candidates",
]
