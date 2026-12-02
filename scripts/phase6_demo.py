"""Decision -> Safety -> Tool -> simulator, across four outcomes.

    python scripts/phase6_demo.py

Four scenarios on the same world, each starting from a fresh copy:

    1  APPROVED        a reachable diversion, executed
    2  REJECTED        the same drone sent to an unreachable dock, blocked
    3  HUMAN_REQUIRED  an escalation approved by an operator, then executed
    4  HUMAN_REQUIRED  the same escalation declined, and nothing happens

No API key and no database needed. Scenarios 2-4 use a scripted provider to
steer the decision, because the point being demonstrated is what the *safety
engine* does with a proposal, not how the proposal was arrived at.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.decision import DecisionVerdict  # noqa: E402
from app.agents.mission import MissionVerdict  # noqa: E402
from app.agents.perception import PerceptionVerdict  # noqa: E402
from app.agents.resource import ResourceVerdict  # noqa: E402
from app.graph import (  # noqa: E402
    awaiting_human,
    build_workflow,
    resume_with_human,
    run_incident,
)
from app.graph.state import ActionType, MissionOutlook  # noqa: E402
from app.llm.fake import ScriptedProvider  # noqa: E402
from app.simulator.events import scan_for_incidents  # noqa: E402
from app.simulator.models import IncidentSeverity, IncidentType  # noqa: E402
from app.simulator.seed import build_default_world  # noqa: E402

SEP = "=" * 78


def rule(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def stranded_world():
    """D1, 40% through the high-priority inspection, unable to reach the dock."""
    sim = build_default_world()
    sim.assign_mission("M001", "D1")
    sim.start_mission("M001")
    sim.advance_mission("M001", 40.0)
    sim.get_drone("D1").battery = 28.0
    return sim, scan_for_incidents(sim)[0]


def analyses() -> dict:
    return {
        "PerceptionVerdict": PerceptionVerdict(
            incident_type=IncidentType.LOW_BATTERY,
            severity=IncidentSeverity.CRITICAL,
            confidence=0.94,
            evidence=["D1 cannot reach the main dock with reserve intact."],
            requires_immediate_action=True,
            reasoning="Above the critical line but unable to get home.",
        ),
        "MissionVerdict": MissionVerdict(
            outlook=MissionOutlook.NEEDS_HANDOVER,
            checkpoint_needed=True,
            confidence=0.87,
            reasoning="60% of a HIGH-priority inspection remains.",
        ),
        "ResourceVerdict": ResourceVerdict(
            recommended_drone="D2",
            ranking=["D2", "D5"],
            confidence=0.83,
            reasoning="D2 carries the thermal payload and lands with the most margin.",
        ),
    }


def scripted(**decision_fields) -> ScriptedProvider:
    base = {
        "action": ActionType.RETURN_TO_SAFE_LOCATION,
        "drone_id": "D1",
        "location_id": "SL-01",
        "confidence": 0.88,
        "reasoning": "SL-01 is the only reachable site and it has charging.",
    }
    return ScriptedProvider(
        {**analyses(), "DecisionVerdict": DecisionVerdict(**{**base, **decision_fields})},
        model="scripted-demo",
    )


def show_proposal(final) -> None:
    decision = final["decision"]
    print(f"  PROPOSED     {decision.action.value}"
          + (f" -> {decision.drone_id}" if decision.drone_id else "")
          + (f" @ {decision.location_id}" if decision.location_id else ""))
    print(f"  produced by  {decision.produced_by}   confidence {decision.confidence:.2f}")
    print(f"  reason       {decision.reasoning}")


def show_safety(final) -> None:
    safety = final.get("safety_result")
    if safety is None:
        print("  no safety ruling")
        return

    print(f"\n  SAFETY       {safety.verdict.value}")
    print(f"  reason       {safety.reason}")
    print("  checks")
    for check in safety.checks:
        mark = "PASS" if check.passed else "FAIL"
        print(f"    [{mark}] {check.name:<28} {check.detail}")
    if safety.failed_checks:
        print(f"  failed       {safety.failed_checks}")
    for warning in safety.warnings:
        print(f"  warning      {warning}")


def show_tool(final) -> None:
    tool = final.get("tool_result")
    print()
    if tool is None:
        print("  TOOL         not reached — nothing was executed")
        return
    print(f"  TOOL         {tool.tool_name} -> {tool.status}")
    if tool.error:
        print(f"  error        {tool.error}")
    if tool.result.get("message"):
        print(f"  message      {tool.result['message']}")


def show_human(final) -> None:
    response = final.get("human_response")
    if response is None:
        return
    verdict = "APPROVED" if response.approved else "DECLINED"
    print(f"\n  HUMAN        {verdict} by {response.responder}"
          + (f" — {response.note}" if response.note else ""))


def show_world(sim, before) -> None:
    drone = sim.get_drone("D1")
    mission = sim.get_mission("M001")
    print()
    print(f"  FINAL STATE  D1 {drone.status.value} at {drone.battery:.1f}%, "
          f"M001 {mission.status.value} on {mission.assigned_drone}")
    print(f"  world changed: {sim.snapshot() != before}")


# ---------------------------------------------------------------------------


def scenario_approved() -> None:
    rule("1. APPROVED  —  a reachable diversion is validated and carried out")
    sim, incident = stranded_world()
    before = sim.snapshot()
    ctx, graph = build_workflow(sim)

    final = run_incident(ctx, incident, graph=graph)

    show_proposal(final)
    show_safety(final)
    show_tool(final)
    show_world(sim, before)


def scenario_rejected() -> None:
    rule("2. REJECTED  —  the decision proposes a dock it cannot reach")
    sim, incident = stranded_world()
    before = sim.snapshot()
    provider = scripted(action=ActionType.RETURN_TO_MAIN_DOCK, location_id=None)
    ctx, graph = build_workflow(sim, llm=provider)

    final = run_incident(ctx, incident, graph=graph)

    show_proposal(final)
    show_safety(final)
    show_tool(final)
    show_world(sim, before)
    print("\n  The proposal was confident and wrong. The engine looked D1 up,")
    print("  costed the trip, applied the reserve, and blocked it. No tool ran.")


def scenario_human_approved() -> None:
    rule("3. HUMAN_REQUIRED  —  escalated, approved, then executed")
    sim, incident = stranded_world()
    before = sim.snapshot()
    ctx, graph = build_workflow(sim, llm=scripted(requires_human=True))

    suspended = run_incident(ctx, incident, graph=graph, thread_id="demo-3")

    show_proposal(suspended)
    show_safety(suspended)
    show_tool(suspended)
    print(f"\n  SUSPENDED    awaiting a human: {awaiting_human(graph, 'demo-3')}")
    print(f"  world changed so far: {sim.snapshot() != before}")

    print("\n  ... operator sam approves ...")
    final = resume_with_human(graph, "demo-3", approved=True, responder="sam")

    show_human(final)
    show_safety(final)
    show_tool(final)
    show_world(sim, before)


def scenario_human_declined() -> None:
    rule("4. HUMAN_REQUIRED  —  escalated and declined; nothing happens")
    sim, incident = stranded_world()
    before = sim.snapshot()
    ctx, graph = build_workflow(sim, llm=scripted(requires_human=True))

    run_incident(ctx, incident, graph=graph, thread_id="demo-4")
    print("  SUSPENDED    awaiting a human")
    print("\n  ... operator sam declines: 'ground crew is already en route' ...")

    final = resume_with_human(
        graph, "demo-4", approved=False, responder="sam", note="ground crew en route"
    )

    show_human(final)
    print("\n  The verdict below is the one recorded before the escalation; the")
    print("  refusal ended the run without re-authorising anything.")
    show_safety(final)
    show_tool(final)
    show_world(sim, before)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)

    print(SEP)
    print("AeroMind Phase 6 — Decision -> Safety Engine -> Tool -> Simulator")
    print(SEP)
    print("  The decision layer proposes. A deterministic engine authorises.")
    print("  Only an approved action reaches a tool, and only a tool touches")
    print("  the simulator. Nothing below is decided by a model.")

    scenario_approved()
    scenario_rejected()
    scenario_human_approved()
    scenario_human_declined()

    rule("Summary")
    print("  APPROVED        -> tool ran, state changed")
    print("  REJECTED        -> no tool, no state change")
    print("  HUMAN_REQUIRED  -> nothing until a person answered")
    print("     approved     -> tool ran")
    print("     declined     -> no tool, no state change")
    print()
    print("  The safety engine calls no model. Its rejections carry the")
    print("  arithmetic behind them, and a tool cannot run without a")
    print("  single-use approval bound to that exact action and arguments.")


if __name__ == "__main__":
    main()
