"""PHASE 2 — PostgreSQL persistence.

PostgreSQL is the source of truth for current operational state and for
history. The simulator stays the authority on *how* state may change; this
package records what it changed to, and can rebuild a world from those records
after a restart.

    from app.memory import StatePersister, load_world

    sim = build_default_world()
    StatePersister().attach(sim)     # every change from here is persisted
    ...
    sim = load_world()               # after a restart, resume where it stopped
"""

from app.memory.persistence import BatchHandle, StatePersister, load_world
from app.memory.repository import (
    ActionRepository,
    DecisionRepository,
    DroneRepository,
    IncidentRepository,
    MaintenanceRepository,
    MissionRepository,
    RecoveryRepository,
    clear_all,
)
from app.memory.session import (
    UnitOfWork,
    build_engine,
    check_connection,
    get_engine,
    get_session_factory,
    reset_engine,
    session_scope,
)

__all__ = [
    "ActionRepository",
    "BatchHandle",
    "DecisionRepository",
    "DroneRepository",
    "IncidentRepository",
    "MaintenanceRepository",
    "MissionRepository",
    "RecoveryRepository",
    "StatePersister",
    "UnitOfWork",
    "build_engine",
    "check_connection",
    "clear_all",
    "get_engine",
    "get_session_factory",
    "load_world",
    "reset_engine",
    "session_scope",
]
