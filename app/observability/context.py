"""PHASE 13 — the correlation identifiers, and where they live.

One question drives this module: *given a log line, how do I find the other
eleven that belong to the same incident?*

The answer is a ``run_id`` minted **once**, at the top of a run, and carried
implicitly from there. Section 4 of the brief is explicit that a new
identifier must not be generated at every layer, and that rules out the
obvious implementation — threading a parameter through twelve node
signatures, the safety engine, the tool layer and the recovery orchestrator.
That would be a change to every one of those interfaces, and Phase 13 is
supposed to be passive.

So the context lives in a :class:`~contextvars.ContextVar`. Set it once in
``run_incident`` and every log record emitted underneath it — including from
modules this phase never edits — can be stamped with the same identifiers by
a logging filter. Nothing has to ask for it and nothing has to pass it on.

    with correlate(incident_id="INC-0001", mission_id="M001", drone_id="D1"):
        ...                      # every log under here carries the same run_id

``contextvars`` rather than a module global because a ``ContextVar`` is
per-thread and per-task: two incidents handled concurrently get their own
context rather than overwriting each other's, and the Phase 14 API will run
them concurrently.

Nothing here decides anything. The context is read by the logger and by the
trace metadata builder, and by nothing else.
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from typing import Any, Iterator, Optional

# The identifier prefix. Short and greppable: a developer pasting RUN-3f2a91c4
# into a log search should find one run and nothing else.
RUN_PREFIX = "RUN"
EVAL_PREFIX = "EVAL"


def new_run_id() -> str:
    """A fresh run identifier.

    Random rather than sequential, because runs are not ordered across
    processes and a counter would collide the moment the Phase 14 API runs two
    workers.
    """
    return f"{RUN_PREFIX}-{uuid.uuid4().hex[:12]}"


def new_evaluation_run_id() -> str:
    """One identifier for a whole evaluation suite run (section 19)."""
    return f"{EVAL_PREFIX}-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class RunContext:
    """What every log line and every trace in one run is stamped with.

    Frozen: a context is replaced, never mutated, so a nested ``correlate``
    cannot rewrite its parent's identifiers on the way out.

    Deliberately small. This is correlation, not a state dump — the fields are
    the ones section 2 asks for and nothing else, because everything added
    here is added to every log line in the process.
    """

    run_id: str
    incident_id: Optional[str] = None
    mission_id: Optional[str] = None
    drone_id: Optional[str] = None
    incident_type: Optional[str] = None
    evaluation_run_id: Optional[str] = None
    scenario_id: Optional[str] = None

    def as_fields(self) -> dict[str, str]:
        """The non-empty identifiers, for a log record or trace metadata."""
        return {
            key: value
            for key, value in (
                ("run_id", self.run_id),
                ("incident_id", self.incident_id),
                ("mission_id", self.mission_id),
                ("drone_id", self.drone_id),
                ("incident_type", self.incident_type),
                ("evaluation_run_id", self.evaluation_run_id),
                ("scenario_id", self.scenario_id),
            )
            if value
        }


_CURRENT: ContextVar[Optional[RunContext]] = ContextVar("aeromind_run_context", default=None)


def current() -> Optional[RunContext]:
    """The context for the work in progress, or None outside a run."""
    return _CURRENT.get()


def current_fields() -> dict[str, str]:
    """Correlation fields for right now. Empty outside a run, never raises."""
    context = _CURRENT.get()
    return context.as_fields() if context is not None else {}


def set_context(context: Optional[RunContext]) -> Token:
    """Install a context directly. Prefer :func:`correlate`."""
    return _CURRENT.set(context)


def reset_context(token: Token) -> None:
    _CURRENT.reset(token)


@contextmanager
def correlate(
    *,
    run_id: Optional[str] = None,
    incident_id: Optional[str] = None,
    mission_id: Optional[str] = None,
    drone_id: Optional[str] = None,
    incident_type: Optional[str] = None,
    evaluation_run_id: Optional[str] = None,
    scenario_id: Optional[str] = None,
    inherit: bool = True,
) -> Iterator[RunContext]:
    """Run a block under a correlation context.

    Nested calls **extend** the enclosing context rather than replacing it, so
    an evaluation suite can set ``evaluation_run_id`` once and each scenario's
    ``run_incident`` adds its own ``run_id`` underneath without either having
    to know about the other. That is what makes section 19's
    scenario-to-trace correlation work without the evaluator and the workflow
    being coupled.

    ``run_id`` is minted here only when there isn't one already: a resumed
    human approval continues the run it is resuming, and giving it a second
    identifier would break exactly the thing this module exists to provide.

    Always restores the previous context, including on an exception, because
    a leaked context would stamp the *next* incident with this one's id.
    """
    parent = _CURRENT.get() if inherit else None

    if parent is not None:
        context = replace(
            parent,
            run_id=run_id or parent.run_id,
            incident_id=incident_id or parent.incident_id,
            mission_id=mission_id or parent.mission_id,
            drone_id=drone_id or parent.drone_id,
            incident_type=incident_type or parent.incident_type,
            evaluation_run_id=evaluation_run_id or parent.evaluation_run_id,
            scenario_id=scenario_id or parent.scenario_id,
        )
    else:
        context = RunContext(
            run_id=run_id or new_run_id(),
            incident_id=incident_id,
            mission_id=mission_id,
            drone_id=drone_id,
            incident_type=incident_type,
            evaluation_run_id=evaluation_run_id,
            scenario_id=scenario_id,
        )

    token = _CURRENT.set(context)
    try:
        yield context
    finally:
        _CURRENT.reset(token)


def context_for_incident(incident: Any, *, run_id: Optional[str] = None) -> dict[str, Any]:
    """Correlation keyword arguments read off an incident.

    Duck-typed on purpose: this is called from the workflow with a real
    ``Incident``, and from tests with anything that has the attributes. An
    observability helper that insists on importing the domain model is an
    observability helper that creates an import cycle.
    """
    return {
        "run_id": run_id,
        "incident_id": getattr(incident, "id", None),
        "mission_id": getattr(incident, "mission_id", None),
        "drone_id": getattr(incident, "drone_id", None),
        "incident_type": getattr(getattr(incident, "type", None), "value", None),
    }
