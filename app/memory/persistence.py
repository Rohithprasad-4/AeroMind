"""PHASE 2 — the bridge between the simulator and PostgreSQL.

The simulator remains a pure in-memory state machine that knows nothing about
databases. :class:`StatePersister` attaches to it as a listener and writes
every state change through to PostgreSQL. Detach it and Phase 1 behaviour is
exactly what it was.

Two write modes:

* **Write-through** (the default). Each state change commits in its own small
  transaction. Simple, and correct for the incremental changes that make up
  most of a mission: a battery drain, a status move, a progress update.
* **Batched** (:meth:`StatePersister.batch`). Several simulator operations
  collect into one transaction and commit together. This is what a handover
  needs — interrupt the mission, save the checkpoint, reassign the drone,
  record the recovery — because a half-applied handover leaves the database
  claiming a mission belongs to a drone that never took it.

:func:`load_world` is the other half: rebuild a simulator from the database, so
a restart resumes rather than starts over.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.memory.session import UnitOfWork, get_session_factory
from app.simulator.models import (
    Drone,
    Incident,
    LandingSite,
    Mission,
    MissionCheckpoint,
)
from app.simulator.seed import DEFAULT_SEED_PATH, load_seed
from app.simulator.simulator import DEFAULT_EPOCH, DroneSimulator

logger = logging.getLogger(__name__)

INCIDENT_ID_PATTERN = re.compile(r"^INC-(\d+)$")


class _Batch:
    """Changes collected during a batched write.

    Entities are keyed by id, so twenty battery updates to one drone become one
    UPDATE at commit time rather than twenty. Checkpoints and extra operations
    are ordered lists, because their order is meaningful.
    """

    def __init__(self) -> None:
        self.drones: dict[str, Drone] = {}
        self.missions: dict[str, Mission] = {}
        self.incidents: dict[str, Incident] = {}
        self.checkpoints: list[tuple[str, MissionCheckpoint]] = []
        self.operations: list[Any] = []

    def collect(self, event: str, payload: dict[str, Any]) -> None:
        if event == "drone_changed":
            drone: Drone = payload["drone"]
            self.drones[drone.id] = drone
        elif event == "mission_changed":
            mission: Mission = payload["mission"]
            self.missions[mission.id] = mission
        elif event == "checkpoint_saved":
            mission = payload["mission"]
            self.missions[mission.id] = mission
            self.checkpoints.append((mission.id, payload["checkpoint"]))
        elif event in {"incident_recorded", "incident_resolved"}:
            incident: Incident = payload["incident"]
            self.incidents[incident.id] = incident
        elif event == "maintenance_flagged":
            drone = payload["drone"]
            self.drones[drone.id] = drone
            reason = payload.get("reason", "")
            self.operations.append(
                lambda uow, d=drone, r=reason: uow.maintenance.create(
                    drone_id=d.id,
                    reason=r,
                    severity="WARNING",
                    evidence={"battery": d.battery, "status": d.status.value},
                )
            )

    def apply(self, uow: UnitOfWork) -> None:
        """Write everything in foreign-key order.

        Drones first: ``missions.assigned_drone`` references them. Missions
        before checkpoints and incidents for the same reason. Extra operations
        last, since a recovery row may reference any of the above.
        """
        uow.drones.upsert_many(list(self.drones.values()))
        for mission in self.missions.values():
            uow.missions.upsert(mission)
        uow.flush()
        for mission_id, checkpoint in self.checkpoints:
            uow.missions.add_checkpoint(mission_id, checkpoint)
        for incident in self.incidents.values():
            uow.incidents.upsert(incident)
        uow.flush()
        for operation in self.operations:
            operation(uow)


class StatePersister:
    """Mirrors simulator state into PostgreSQL.

        sim = build_default_world()
        persister = StatePersister()
        persister.attach(sim)      # saves the world, then follows every change

    The persister holds no state of its own beyond the current batch; the
    simulator remains the authority on *how* state may change, and PostgreSQL
    becomes the record of what it changed to.
    """

    def __init__(self, factory: Optional[sessionmaker[Session]] = None) -> None:
        self._factory = factory or get_session_factory()
        self._batch: Optional[_Batch] = None
        self._sim: Optional[DroneSimulator] = None

    # -- attachment ---------------------------------------------------------

    def attach(self, sim: DroneSimulator, *, save_now: bool = True) -> "StatePersister":
        """Follow this simulator. Writes a full snapshot first by default."""
        self._sim = sim
        if save_now:
            self.save_world(sim)
        sim.add_listener(self)
        return self

    def detach(self) -> None:
        if self._sim is not None:
            self._sim.remove_listener(self)
            self._sim = None

    # -- the listener itself ------------------------------------------------

    def __call__(self, event: str, payload: dict[str, Any]) -> None:
        """Called by the simulator after every state change."""
        if self._batch is not None:
            self._batch.collect(event, payload)
            return

        batch = _Batch()
        batch.collect(event, payload)
        with UnitOfWork(self._factory) as uow:
            batch.apply(uow)

    # -- batching -----------------------------------------------------------

    @contextmanager
    def batch(self) -> Iterator["BatchHandle"]:
        """Collect several operations into one transaction.

            with persister.batch() as write:
                sim.interrupt_mission("M001", checkpoint_label="ZONE_B_GRID_14")
                sim.handover_mission("M001", "D2")
                sim.resume_mission("M001", "ZONE_B_GRID_14")
                write.recovery(mission_id="M001", failed_drone="D1",
                               replacement_drone="D2", outcome="HANDOVER")

        Everything commits at the end, or nothing does. If the block raises,
        the simulator's in-memory state has still changed — it is not
        transactional — so the caller should treat a failed batch as a reason
        to reload from the database rather than carry on.

        Nested batches are refused rather than silently flattened; a nested
        ``with`` would make the commit boundary ambiguous.
        """
        if self._batch is not None:
            raise RuntimeError("StatePersister.batch() is already open; nesting is not supported.")

        self._batch = _Batch()
        handle = BatchHandle(self._batch)
        try:
            yield handle
            batch, self._batch = self._batch, None
            with UnitOfWork(self._factory) as uow:
                batch.apply(uow)
        except Exception:
            self._batch = None
            raise

    # -- full snapshot ------------------------------------------------------

    def save_world(self, sim: DroneSimulator) -> None:
        """Write every drone, mission, checkpoint and incident in one go.

        Used on attach and after seeding. Checkpoints are replaced rather than
        appended, so saving the same world twice does not duplicate them.
        """
        with UnitOfWork(self._factory) as uow:
            uow.drones.upsert_many(list(sim.drones.values()))
            for mission in sim.missions.values():
                uow.missions.upsert(mission)
            uow.flush()
            for mission in sim.missions.values():
                uow.missions.replace_checkpoints(mission)
            for incident in sim.incidents.values():
                uow.incidents.upsert(incident)

    # -- explicit history writes -------------------------------------------
    #
    # These have no simulator event behind them: the simulator does not know
    # what a "decision" is. Phases 5-7 call them directly.

    def record_decision(self, **kwargs: Any) -> int:
        """Record a decision. Returns its id, for attaching actions to."""
        with UnitOfWork(self._factory) as uow:
            return uow.decisions.create(**kwargs).id

    def record_action(self, **kwargs: Any) -> int:
        with UnitOfWork(self._factory) as uow:
            return uow.actions.create(**kwargs).id

    def record_safety(self, decision_id: int, *, verdict: str, checks: Optional[dict] = None) -> None:
        """Attach the safety engine's ruling to a decision row (Phase 6)."""
        with UnitOfWork(self._factory) as uow:
            uow.decisions.set_safety(decision_id, verdict=verdict, checks=checks)

    def record_memory(self, **kwargs: Any) -> int:
        """Store how one incident concluded (Phase 9). Idempotent by incident id."""
        with UnitOfWork(self._factory) as uow:
            return uow.memory.remember(**kwargs).id

    def record_recovery(self, **kwargs: Any) -> int:
        with UnitOfWork(self._factory) as uow:
            return uow.recovery.record(**kwargs).id

    def record_maintenance(self, **kwargs: Any) -> int:
        with UnitOfWork(self._factory) as uow:
            return uow.maintenance.create(**kwargs).id


class BatchHandle:
    """Adds history rows to an open batch, inside the same transaction."""

    def __init__(self, batch: _Batch) -> None:
        self._batch = batch

    def decision(self, **kwargs: Any) -> None:
        self._batch.operations.append(lambda uow: uow.decisions.create(**kwargs))

    def action(self, **kwargs: Any) -> None:
        self._batch.operations.append(lambda uow: uow.actions.create(**kwargs))

    def recovery(self, **kwargs: Any) -> None:
        self._batch.operations.append(lambda uow: uow.recovery.record(**kwargs))

    def maintenance(self, **kwargs: Any) -> None:
        self._batch.operations.append(lambda uow: uow.maintenance.create(**kwargs))


# ---------------------------------------------------------------------------
# Restoring a world
# ---------------------------------------------------------------------------


def load_world(
    *,
    settings: Optional[Settings] = None,
    factory: Optional[sessionmaker[Session]] = None,
    seed_path: Path | str = DEFAULT_SEED_PATH,
    epoch: datetime = DEFAULT_EPOCH,
) -> DroneSimulator:
    """Rebuild a simulator from the database.

    This is what makes a restart a resume. Drones, missions, checkpoints and
    incidents come from PostgreSQL; landing sites come from the seed file,
    because sites are surveyed infrastructure rather than operational state
    (see ``app/memory/mapping.py``).

    The world clock is restored to the latest timestamp any row carries, so
    the simulator does not resume in its own past — which would make every
    subsequent ``detected_at`` sort before events that already happened.
    """
    factory = factory or get_session_factory(settings)
    sim = DroneSimulator(settings=settings or get_settings(), epoch=epoch)

    for raw in load_seed(seed_path).get("sites", []):
        sim.add_site(LandingSite.model_validate(raw))

    latest = epoch
    highest_incident = 0

    with UnitOfWork(factory) as uow:
        for drone in uow.drones.list():
            sim.add_drone(drone)
            latest = max(latest, drone.last_seen)

        for mission in uow.missions.list():
            sim.add_mission(mission)
            latest = max(latest, mission.created_at)
            if mission.completed_at:
                latest = max(latest, mission.completed_at)

        for incident in uow.incidents.list(limit=10_000):
            sim.record_incident(incident)
            latest = max(latest, incident.detected_at)
            match = INCIDENT_ID_PATTERN.match(incident.id)
            if match:
                highest_incident = max(highest_incident, int(match.group(1)))

    sim.now = latest
    # Continue the sequence rather than restarting it, so a reloaded world
    # cannot mint an id that already exists in the database.
    sim.set_incident_sequence(highest_incident)

    logger.info(
        "loaded world: %d drones, %d missions, %d incidents, clock at %s",
        len(sim.drones),
        len(sim.missions),
        len(sim.incidents),
        sim.now.isoformat(),
    )
    return sim
