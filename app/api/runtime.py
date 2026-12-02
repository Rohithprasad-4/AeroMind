"""PHASE 14 — the long-lived pieces the API serves from.

An HTTP process needs something a script does not: one world that survives
between requests. A demo builds a simulator, runs an incident and exits; the
API has to answer ``GET /drones`` twice and give the same fleet both times,
and has to let ``POST /incidents`` change state that the next request sees.

So this module owns exactly three things, built once at startup:

    the simulator      the world every request reads and the workflow mutates
    the compiled graph ``build_workflow`` says to compile once and reuse
    the capabilities   RAG, memory, maintenance — whichever are actually there

and one thing that accumulates: the most recent evaluation run, so
``GET /evaluation/results`` has something to return without a new table
(section 12 is explicit that no database should be introduced for it).

**No business logic lives here.** The runtime hands out the same objects the
demos and the tests use, and the routes hand them to the same functions. What
it adds is lifetime and nothing else.

**Degrading is normal.** PostgreSQL, the knowledge index and the maintenance
constraint are each optional, exactly as they are everywhere else in
AeroMind. A missing one is reported by ``GET /ready`` and removes a capability;
it does not stop the API serving.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import Settings, get_settings
from app.graph import WorkflowContext, build_workflow
from app.observability import event
from app.simulator.seed import build_default_world
from app.simulator.simulator import DroneSimulator

logger = logging.getLogger(__name__)


@dataclass
class Capability:
    """One optional subsystem, and why it is or is not available."""

    name: str
    available: bool
    detail: str = ""


@dataclass
class AeroMindRuntime:
    """The world, the graph and the optional subsystems around them.

    Held on ``app.state`` and handed to routes by a dependency. A dataclass
    rather than a set of module globals so a test can build its own and a
    second instance cannot collide with the first.
    """

    settings: Settings
    sim: DroneSimulator
    ctx: WorkflowContext
    graph: Any
    capabilities: list[Capability] = field(default_factory=list)
    factory: Optional[Any] = None

    # The last evaluation run, kept in memory for GET /evaluation/results.
    # A single slot rather than a history: section 12 says not to add storage
    # for this, and a growing list in a long-lived process is a leak.
    last_evaluation: Optional[tuple[Any, list[Any]]] = None

    # The workflow mutates the simulator, so two concurrent incidents would
    # interleave writes to one world. FastAPI runs sync endpoints in a thread
    # pool, so this is a real possibility rather than a theoretical one.
    # Serialising the mutating paths is the honest fix for a single-process
    # simulation; a real fleet would have per-drone locking and a queue.
    lock: threading.Lock = field(default_factory=threading.Lock)

    def capability(self, name: str) -> Optional[Capability]:
        return next((c for c in self.capabilities if c.name == name), None)

    def has(self, name: str) -> bool:
        capability = self.capability(name)
        return capability is not None and capability.available


def build_runtime(
    settings: Optional[Settings] = None,
    *,
    sim: Optional[DroneSimulator] = None,
    with_database: bool = True,
    with_knowledge: bool = True,
    adopt_persisted: bool = False,
) -> AeroMindRuntime:
    """Assemble the runtime, switching on whatever is actually available.

    ``sim`` is injectable so a test can hand in a world it has already put
    into an interesting state, rather than having to drive the API into that
    state through the API.

    ``adopt_persisted`` is what a *deployed* process wants and a test does not.
    With it, a database that already holds a fleet is loaded instead of being
    overwritten by the seed world, so restarting the container resumes the
    fleet rather than resetting it. It defaults to False because it makes the
    runtime depend on shared state: tests that build a runtime against the same
    database would otherwise see whatever an earlier test left behind. The
    lifespan in ``app.api.main`` turns it on, which is the one place a real
    deployment goes through.
    """
    settings = settings or get_settings()
    if sim is not None:
        # A caller that built its own world means to use it.
        adopt_persisted = False
    sim = sim if sim is not None else build_default_world(settings=settings)

    capabilities: list[Capability] = []
    factory = None
    persister = None
    memory = None
    maintenance = None
    knowledge = None

    if with_database:
        factory, persister, memory, maintenance, database_capabilities, sim = _database(
            settings, sim, adopt_persisted=adopt_persisted
        )
        capabilities.extend(database_capabilities)
    else:
        # Every subsystem is reported in both branches, present or not. A
        # readiness endpoint that lists a capability only when it happens to
        # be available tells an operator nothing about the one that is
        # missing, which is the case they are looking at it for.
        capabilities.extend(
            [
                Capability("database", False, "disabled for this runtime"),
                Capability("memory", False, "needs PostgreSQL"),
                Capability("maintenance", False, "needs PostgreSQL"),
            ]
        )

    if with_knowledge:
        knowledge, capability = _knowledge(settings)
        capabilities.append(capability)
    else:
        capabilities.append(Capability("knowledge", False, "disabled for this runtime"))

    capabilities.append(
        Capability(
            "vision",
            False,
            "no vision provider configured; incidents are handled on telemetry alone",
        )
    )
    capabilities.append(
        Capability(
            "llm",
            False,
            "no model configured; the deterministic policy decides",
        )
    )

    # build_workflow's own docstring: compile once and reuse. The graph is
    # stateless between runs — the checkpointer keys on thread id — so one
    # compiled graph serves every request.
    ctx, graph = build_workflow(
        sim,
        persister=persister,
        knowledge=knowledge,
        memory=memory,
        maintenance=maintenance,
    )

    runtime = AeroMindRuntime(
        settings=settings,
        sim=sim,
        ctx=ctx,
        graph=graph,
        capabilities=capabilities,
        factory=factory,
    )

    event(
        logger,
        "api.runtime.ready",
        drones=len(sim.drones),
        missions=len(sim.missions),
        capabilities={c.name: c.available for c in runtime.capabilities},
    )
    return runtime


def _database(settings: Settings, sim: DroneSimulator, *, adopt_persisted: bool = False):
    """Connect, attach the persister, and build the subsystems that need it.

    One connection attempt, not three: memory, maintenance and persistence all
    want the same session factory, and probing separately would report three
    failures for one unreachable database.

    ``adopt_persisted`` decides what happens when the database already holds a
    fleet. Starting from the seed world and writing it through would overwrite
    that fleet with its opening positions — which is fine on first run and
    destructive on every restart after it, and a container restarts routinely.
    So when it is set and a world is already stored, that world is loaded and
    the seed is discarded.
    """
    try:
        from sqlalchemy import text

        from app.memory.session import UnitOfWork, get_session_factory

        factory = get_session_factory(settings)
        with UnitOfWork(factory) as uow:
            uow.session.execute(text("SELECT 1 FROM incident_memory LIMIT 1"))
            uow.session.execute(text("SELECT 1 FROM maintenance_events LIMIT 1"))
    except Exception as exc:  # noqa: BLE001 - optional, and reported
        logger.warning("api: PostgreSQL is not reachable: %s", exc)
        return (
            None,
            None,
            None,
            None,
            [
                Capability("database", False, f"unreachable: {type(exc).__name__}"),
                Capability("memory", False, "needs PostgreSQL"),
                Capability("maintenance", False, "needs PostgreSQL"),
            ],
            sim,
        )

    from app.maintenance import try_build_constraint
    from app.memory.persistence import StatePersister, load_world
    from app.memory.recall import IncidentMemoryRecall

    stored = 0
    if adopt_persisted:
        with UnitOfWork(factory) as uow:
            stored = uow.drones.count()

    if stored:
        # A restart. Load what the fleet became, and attach without saving:
        # save_now=True here would write the seed world over it in the instant
        # before the loaded one replaced it.
        sim = load_world(settings=settings, factory=factory)
        persister = StatePersister(factory).attach(sim, save_now=False)
        detail = f"PostgreSQL reachable; {stored} drones restored from the database"
    else:
        persister = StatePersister(factory).attach(sim)
        detail = "PostgreSQL reachable; the fleet is persisted"
    memory = IncidentMemoryRecall(factory=factory, settings=settings) if settings.memory_enabled else None
    maintenance = try_build_constraint(factory, settings)

    return (
        factory,
        persister,
        memory,
        maintenance,
        [
            Capability("database", True, detail),
            Capability("memory", memory is not None, "" if memory else "disabled by configuration"),
            Capability(
                "maintenance",
                maintenance is not None,
                "" if maintenance else "disabled by configuration",
            ),
        ],
        sim,
    )


def _knowledge(settings: Settings):
    """The offline retriever: local embeddings, no credentials, no network."""
    try:
        from app.rag.retriever import offline_retriever

        return offline_retriever(settings), Capability(
            "knowledge", True, "operational procedures indexed locally"
        )
    except Exception as exc:  # noqa: BLE001 - optional, and reported
        logger.warning("api: the knowledge index could not be built: %s", exc)
        return None, Capability("knowledge", False, f"unavailable: {type(exc).__name__}")
