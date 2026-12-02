"""PHASE 4 — shared agent plumbing.

Every agent does the same four things: build a prompt from real facts, ask the
provider for a structured verdict, log what happened, and let failures
propagate as typed errors. That is all this module holds. Prompts and the
composition of each output contract live with their agent, because those are
the parts that differ.

**Verdicts, not outputs.** Each agent's LLM-facing schema is a small "verdict"
model — the fields the model is genuinely entitled to an opinion about. The
agent then composes the existing ``PerceptionOutput`` / ``MissionAnalysis`` /
``ResourceAnalysis`` contract from that verdict plus deterministic facts.
Derived fields (``severity_changed``) and provenance (``produced_by``) are
filled in code, never by the model. Two reasons:

* A model asked for twelve fields will confidently produce twelve fields,
  including the four it has no basis for. Asking for four gets four good ones.
* The state contract from Phase 3 does not change, so the graph, the decision
  node and all 55 Phase 3 tests are untouched.
"""

from __future__ import annotations

import logging
import time
from typing import Any, TypeVar

from pydantic import BaseModel

from app.graph import facts as facts_module
from app.llm.provider import LLMError, LLMProvider

logger = logging.getLogger(__name__)

V = TypeVar("V", bound=BaseModel)

# Appended to every agent's system prompt. Stated once, because the boundary
# is the same for all three and repeating it in three places is how it ends up
# subtly different in three places.
SHARED_RESTRICTIONS = """
Hard boundaries, in every response:
- You analyse. You do not act. You cannot control a drone, call a tool,
  change mission state, or write to a database.
- You do not make the final recovery decision. A separate deterministic
  component does that, and a safety engine validates it afterwards.
- Every figure you cite must come from the data you were given. Do not
  estimate, extrapolate or invent telemetry, battery levels, positions or
  distances. If something you would need is absent, say so in your reasoning
  and lower your confidence instead of filling the gap.
- Confidence is calibrated, not polite. Use the full range. High confidence
  means the data plainly supports the conclusion; low confidence means it
  does not, and low confidence is a useful answer.
""".strip()


def ask(
    provider: LLMProvider,
    *,
    agent: str,
    system: str,
    facts: dict[str, Any],
    schema: type[V],
) -> V:
    """One structured call, logged, with errors left to propagate.

    Errors are deliberately *not* caught here. The node's ``@traced`` decorator
    records them into ``state["errors"]``, leaves the branch's key ``None``,
    and the decision node escalates to a human. Swallowing an API failure and
    returning something plausible instead is exactly the behaviour that makes
    an autonomous system untrustworthy.
    """
    rendered = facts_module.render(facts)
    started = time.perf_counter()

    logger.info(
        "agent=%s model=%s calling provider (facts=%d chars)",
        agent,
        getattr(provider, "model", "?"),
        len(rendered),
    )
    try:
        verdict = provider.structured(system=system, user=rendered, schema=schema)
    except LLMError as exc:
        logger.error(
            "agent=%s model=%s failed after %.0f ms: %s",
            agent,
            getattr(provider, "model", "?"),
            (time.perf_counter() - started) * 1000,
            exc,
        )
        raise

    logger.info(
        "agent=%s model=%s ok in %.0f ms",
        agent,
        getattr(provider, "model", "?"),
        (time.perf_counter() - started) * 1000,
    )
    return verdict


def provenance(provider: LLMProvider) -> str:
    """What to record in ``produced_by``, so a trace says what produced a field."""
    return f"{getattr(provider, 'name', 'llm')}:{getattr(provider, 'model', 'unknown')}"
