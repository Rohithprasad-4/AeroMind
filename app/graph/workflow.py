"""PHASES 3-6 — graph assembly.

    START ──┬──▶ perception_agent ──┐
            ├──▶ mission_agent ─────┼──▶ decision_agent ──▶ safety_engine ──┐
            └──▶ resource_agent ────┘                                       │
                                            ┌───────────────────────────────┘
                                            ▼
                                   APPROVED ──────────────▶ tool_executor ──▶ END
                                   HUMAN_REQUIRED ──▶ human_approval ──┬─ yes ─┘
                                   REJECTED ──────────────────────▶ END└─ no ──▶ END

Node names carry an ``_agent`` / ``_engine`` / ``_executor`` suffix because
LangGraph refuses a node whose name collides with a state key, and
``perception``, ``mission``, ``resource`` and ``decision`` are all channels in
:class:`~app.graph.state.AeroMindState`.

Three edges out of ``START`` fan out; three edges into ``decision_agent`` fan
back in, and LangGraph runs the decision **once**, after all three have
finished. Phase 6 added a linear tail behind two conditional edges — the
parallel branch was not touched.

**HITL.** The graph is compiled with ``interrupt_before=["human_approval"]``.
A run that reaches a ``HUMAN_REQUIRED`` verdict stops there and returns; the
checkpointer (compiled in since Phase 3 for exactly this) holds the state.
:func:`resume_with_human` writes the operator's answer and continues the same
thread. Nothing executes in between — that is the property
``tests/test_execution.py`` pins down.

Phase 7 will add a ``recovery`` node after the tool; the state key is already
declared and still unwritten.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app import observability
from app.graph.nodes import (
    WorkflowContext,
    build_nodes,
    make_route_after_decision,
    make_route_after_human,
    make_route_after_recovery,
    make_route_after_safety,
    make_route_after_tool,
)
from app.graph.state import AeroMindState, HumanResponse, initial_state
from app.simulator.models import Incident
from app.simulator.simulator import DroneSimulator

logger = logging.getLogger(__name__)

# Nodes that must all complete before the decision runs. Named so the tests
# can assert the branch without hard-coding strings in three places.
ANALYSIS_NODES = ("perception_agent", "mission_agent", "resource_agent")
# Phase 8. Added to the branch only when a retriever is configured, so a run
# without RAG has exactly the nodes, edges and trace it had in Phase 7.
KNOWLEDGE_NODE = "knowledge_base"
# Phase 9. Added on the same terms: only when a recall component is supplied,
# so a run without memory has exactly the Phase 8 graph.
MEMORY_NODE = "memory_recall"
DECISION_NODE = "decision_agent"
PLANNER_NODE = "recovery_planner"
SAFETY_NODE = "safety_engine"
HUMAN_NODE = "human_approval"
TOOL_NODE = "tool_executor"
RECOVERY_NODE = "recovery"

# One recovery is at most three steps, each costing a safety, tool and
# recovery superstep, on top of the analysis branch. Stated explicitly rather
# than left to LangGraph's default so that the bound on the graph's only cycle
# is visible where the cycle is created.
RECURSION_LIMIT = 40


def build_graph(ctx: WorkflowContext) -> StateGraph:
    """The uncompiled graph, so a caller can inspect or extend it."""
    nodes = build_nodes(ctx)
    builder = StateGraph(AeroMindState)

    for name, function in nodes.items():
        builder.add_node(name, function)

    branch = list(ANALYSIS_NODES)
    if ctx.memory is not None:
        # Retrieval, not reasoning: an indexed lookup on incident type and
        # drone id, which needs only the incident. Running it beside the
        # analyses rather than after them keeps it off the critical path.
        branch.append(MEMORY_NODE)
    if ctx.knowledge is not None:
        # Retrieval is a fourth parallel branch, not a step in front of the
        # decision: its query comes from the incident and live mission state,
        # both available at the start, so it can run alongside the analyses
        # rather than adding its latency to the chain ahead of them.
        branch.append(KNOWLEDGE_NODE)

    for name in branch:
        builder.add_edge(START, name)      # fan out
        builder.add_edge(name, DECISION_NODE)  # fan in

    # Every proposal goes through safety. There is no edge from the decision
    # to a tool, which is the graph-level statement of the architecture.
    #
    # Phase 7 adds one branch before it: a handover that cannot be carried out
    # as a single action has to become a sequence *before* the first step is
    # ruled on. Everything else goes straight to safety exactly as it did, so
    # a run that is not a recovery passes through no Phase 7 node at all.
    builder.add_conditional_edges(
        DECISION_NODE,
        make_route_after_decision(ctx),
        {"plan": PLANNER_NODE, "safety": SAFETY_NODE},
    )
    builder.add_edge(PLANNER_NODE, SAFETY_NODE)

    builder.add_conditional_edges(
        SAFETY_NODE,
        make_route_after_safety(ctx),
        {"execute": TOOL_NODE, "human": HUMAN_NODE, "end": END},
    )
    builder.add_conditional_edges(
        HUMAN_NODE,
        make_route_after_human(ctx),
        {"execute": TOOL_NODE, "end": END},
    )
    # Phase 7: execution is followed by recovery handling, but only when a
    # plan is in flight. The edge back to safety is the graph's only cycle,
    # and it is taken once per remaining step of a plan whose length was fixed
    # before the first step ran.
    builder.add_conditional_edges(
        TOOL_NODE,
        make_route_after_tool(ctx),
        {"recover": RECOVERY_NODE, "end": END},
    )
    builder.add_conditional_edges(
        RECOVERY_NODE,
        make_route_after_recovery(ctx),
        {"continue": SAFETY_NODE, "end": END},
    )
    return builder


def compile_graph(
    ctx: WorkflowContext,
    *,
    checkpointer: Optional[Any] = None,
    interrupt_for_human: bool = True,
):
    """Compile the graph, with an in-memory checkpointer by default.

    ``interrupt_for_human`` is what turns a ``HUMAN_REQUIRED`` verdict into an
    actual pause. Turning it off is only useful in tests that want to observe
    the routing without suspending; a run with it off and no human response
    declines by default, so nothing executes unsupervised either way.

    ``MemorySaver`` is fine while the graph runs inside one process. A durable
    checkpointer would let an escalation survive a restart — PostgreSQL is
    already there to hold it when that becomes worth doing.
    """
    return build_graph(ctx).compile(
        checkpointer=checkpointer or MemorySaver(),
        interrupt_before=[HUMAN_NODE] if interrupt_for_human else None,
    )


def thread_config(
    thread_id: str,
    *,
    ctx: Optional[WorkflowContext] = None,
    run_name: Optional[str] = None,
) -> dict:
    """The invoke config for one thread, with tracing metadata attached.

    ``tags``, ``metadata`` and ``run_name`` are LangGraph's own keys: it hands
    them to its tracer when one is active and ignores them when none is
    (Phase 13, section 5). That is why they can be attached unconditionally —
    a tracing-disabled run gets the same graph, the same state and the same
    result, which the evaluation suite is run both ways to demonstrate.

    ``ctx`` is optional so the existing callers that only have a thread id —
    :func:`awaiting_human`, :func:`resume_with_human` — keep working unchanged.
    """
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }
    config.update(observability.run_config(ctx, run_name=run_name))
    return config


def run_incident(
    ctx: WorkflowContext,
    incident: Incident,
    *,
    graph: Optional[Any] = None,
    thread_id: Optional[str] = None,
) -> AeroMindState:
    """Run one incident through the workflow and return the final state.

    "Final" may mean *suspended*: if the safety engine asked for a human, the
    run stops before the approval node and this returns the state as it stands,
    with ``safety_result.verdict == HUMAN_REQUIRED`` and no ``tool_result``.
    Use :func:`awaiting_human` to tell the two apart, and
    :func:`resume_with_human` to continue.

    ``thread_id`` identifies the conversation with the checkpointer and
    defaults to the incident id, so resuming means passing the same incident
    rather than tracking a separate handle.
    """
    graph = graph or compile_graph(ctx)

    # One correlation context for the whole run (Phase 13, section 4). The
    # run_id is minted here and nowhere else: every log record emitted
    # underneath — including from the modules this phase never touched — is
    # stamped with it by the logging filter, and it goes into the LangSmith
    # metadata through the config below.
    with observability.correlate(**observability.context_for_incident(incident)):
        config = thread_config(
            thread_id or incident.id or str(uuid4()),
            ctx=ctx,
            run_name=f"incident {incident.type.value}",
        )

        observability.event(
            logger,
            "incident.started",
            severity=incident.severity.value,
            execute_actions=ctx.execute_actions,
            decision_mode="agent" if ctx.llm is not None else "deterministic",
        )

        final: AeroMindState = graph.invoke(initial_state(incident), config=config)

        if final.get("errors"):
            logger.warning(
                "incident %s completed with errors: %s", incident.id, final["errors"]
            )
        _store_memory(ctx, graph, config, final)
        _observe_outcome(final, suspended=_is_suspended(graph, config))
        return final


def _is_suspended(graph: Any, config: dict) -> bool:
    try:
        return bool(graph.get_state(config).next)
    except Exception:  # noqa: BLE001 - a checkpointer problem is not fatal here
        return False


def _observe_outcome(final: AeroMindState, *, suspended: bool) -> None:
    """One closing event per run, so a log search finds the ending too.

    The nodes have already described what each of them did; this says how the
    run as a whole came out, which is the line somebody starts from before
    following the run_id backwards.
    """
    try:
        decision = final.get("decision")
        safety = final.get("safety_result")
        tool = final.get("tool_result")
        recovery = final.get("recovery_result")
        errors = final.get("errors") or []

        status = "awaiting_human" if suspended else ("errors" if errors else "completed")
        observability.event(
            logger,
            "incident.finished",
            level=logging.WARNING if (errors or suspended) else logging.INFO,
            status=status,
            action=decision.action.value if decision else None,
            verdict=safety.verdict.value if safety else None,
            tool=tool.tool_name if tool else None,
            tool_status=tool.status if tool else None,
            recovery_status=recovery.status.value if recovery else None,
            error_count=len(errors) or None,
            nodes_run=len(final.get("trace") or []),
            total_node_ms=round(
                sum(t.duration_ms for t in (final.get("trace") or [])), 2
            ),
        )
    except Exception:  # noqa: BLE001 - never fail a run over a log line
        logger.debug("could not emit the run outcome event", exc_info=True)


def _store_memory(ctx: WorkflowContext, graph: Any, config: dict, final: AeroMindState) -> None:
    """Write down how this run ended (Phase 9).

    Here rather than in a node, because "the run is over" is a property of the
    run and not of any one node: four different edges reach END, and a node on
    each of them would be four places to keep in step. It is also the only
    point that can tell a finished run from a suspended one — a run waiting on
    an operator has no outcome yet, and recording one would be recording a
    question as an answer.

    Best-effort and idempotent. A resumed approval thread writes again through
    :func:`resume_with_human`, and the upsert on ``incident_id`` means the two
    writes leave one memory.
    """
    if ctx.persister is None:
        return
    try:
        if graph.get_state(config).next:
            # Interrupted at the human-approval node. Nothing concluded.
            return
    except Exception:  # noqa: BLE001 - a checkpointer problem is not fatal here
        pass

    from app.memory.journal import remember_outcome

    remember_outcome(ctx, final)


def awaiting_human(graph: Any, thread_id: str) -> bool:
    """True when this thread is suspended at the human-approval node."""
    snapshot = graph.get_state(thread_config(thread_id))
    return HUMAN_NODE in (snapshot.next or ())


def resume_with_human(
    graph: Any,
    thread_id: str,
    *,
    approved: bool,
    responder: str = "operator",
    note: str = "",
    ctx: Optional[WorkflowContext] = None,
) -> AeroMindState:
    """Answer a pending escalation and let the run continue.

    Writes the ``HumanResponse`` into the suspended state through the
    checkpointer, then resumes the same thread. An approval authorises the
    action; it does not skip validation — the tool node re-runs the safety
    checks against current state before anything executes.

    ``ctx`` is optional and only needed to store the incident memory
    (Phase 9): the run concludes here rather than in :func:`run_incident`, and
    without the context there is no persister to write through. Passing it is
    harmless when memory is off.
    """
    config = thread_config(thread_id)
    response = HumanResponse(approved=approved, responder=responder, note=note)

    logger.info(
        "human approval: %s %s thread %s",
        responder,
        "approved" if approved else "declined",
        thread_id,
    )
    graph.update_state(config, {"human_response": response}, as_node=None)
    final: AeroMindState = graph.invoke(None, config=config)

    if ctx is not None:
        # The run finished here, so this is where its memory is written. The
        # upsert on incident_id means a run that was written before being
        # suspended is updated rather than duplicated.
        _store_memory(ctx, graph, config, final)
    return final


def build_workflow(
    sim: DroneSimulator,
    *,
    persister: Optional[object] = None,
    llm: Optional[Any] = None,
    interrupt_for_human: bool = True,
    execute_actions: bool = True,
    knowledge: Optional[Any] = None,
    memory: Optional[Any] = None,
    vision: Optional[Any] = None,
    maintenance: Optional[Any] = None,
) -> tuple[WorkflowContext, Any]:
    """Convenience: context plus compiled graph for a simulator.

        ctx, graph = build_workflow(sim)                 # deterministic
        ctx, graph = build_workflow(sim, llm=provider)   # agents
        final = run_incident(ctx, incident, graph=graph)

    ``llm`` is the only switch between the deterministic analysis of Phase 3
    and the agents of Phases 4-5. The graph itself is identical either way —
    same nodes, same edges, same state contract.

    ``execute_actions=False`` is advisory mode: the workflow produces a full
    analysis, decision and safety ruling but never reaches a tool.

    ``knowledge`` is a Phase 8 :class:`~app.rag.retriever.KnowledgeRetriever`.
    Supplying one adds a node to the analysis branch that retrieves the
    procedures bearing on the incident; leaving it out gives the Phase 7 graph
    exactly, node for node and edge for edge.

    ``memory`` is a Phase 9
    :class:`~app.memory.recall.IncidentMemoryRecall`, and behaves the same
    way: it adds a node that retrieves precedents, and nothing at all when it
    is absent.

    ``vision`` is a Phase 10
    :class:`~app.vision.analyst.VisualAnalyst`. It adds no node: visual
    analysis happens inside the perception node, and only for the incidents
    whose gate says a picture would tell us something. Without one, no frame
    is ever read.

    ``maintenance`` is a Phase 11
    :class:`~app.maintenance.constraint.MaintenanceConstraint`. It adds no
    node either — maintenance is a periodic workflow, not part of incident
    response. What it does is disqualify a drone with an open recommendation
    from being chosen as a replacement, deterministically and before any other
    gate is considered.

    Compile once and reuse — building the graph per incident works but wastes
    the work, and Phase 13 runs this thirty times in a row.
    """
    ctx = WorkflowContext(
        sim=sim,
        persister=persister,
        llm=llm,
        execute_actions=execute_actions,
        knowledge=knowledge,
        memory=memory,
        vision=vision,
        maintenance=maintenance,
    )
    return ctx, compile_graph(ctx, interrupt_for_human=interrupt_for_human)
