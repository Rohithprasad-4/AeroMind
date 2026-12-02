"""PHASE 2 — engine, sessions and the unit of work.

One engine per process, one session per logical operation. Nothing here knows
about drones; it knows about transactions.

The ``UnitOfWork`` is the piece worth reading. Section "TRANSACTIONS" of the
Phase 2 brief asks that a mission handover — interrupt, checkpoint, reassign,
record recovery — either completes consistently or fails safely. That is
exactly what a unit of work is for: several repository calls share one session,
one commit, one rollback. No distributed transactions, no two-phase commit, no
saga. A single PostgreSQL transaction covers every multi-statement operation
AeroMind has.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker[Session]] = None


def build_engine(settings: Optional[Settings] = None, *, url: Optional[str] = None) -> Engine:
    """Create a new engine. Prefer :func:`get_engine` unless you need isolation.

    ``pool_pre_ping`` is on because the container running PostgreSQL may be
    restarted independently of the application; without it, the first query
    after a restart fails on a stale connection instead of transparently
    reconnecting.
    """
    settings = settings or get_settings()
    return create_engine(
        url or settings.database_url,
        echo=settings.db_echo,
        pool_size=settings.db_pool_size,
        pool_pre_ping=True,
        future=True,
    )


def get_engine(settings: Optional[Settings] = None) -> Engine:
    """The process-wide engine, created on first use."""
    global _engine
    if _engine is None:
        _engine = build_engine(settings)
    return _engine


def get_session_factory(settings: Optional[Settings] = None) -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(settings),
            expire_on_commit=False,
            future=True,
        )
    return _session_factory


def reset_engine() -> None:
    """Drop the cached engine and session factory.

    Used by tests that point at a different database, and after a settings
    change. Disposes the pool rather than leaking connections.
    """
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None


@contextmanager
def session_scope(
    factory: Optional[sessionmaker[Session]] = None,
) -> Iterator[Session]:
    """A session that commits on success and rolls back on any exception.

    The rollback is unconditional on failure: a half-applied handover is worse
    than a failed one, because the fleet would then disagree with its own
    records about which drone owns a mission.
    """
    factory = factory or get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


class UnitOfWork:
    """Several repository calls under one transaction.

        with UnitOfWork() as uow:
            uow.drones.upsert(d1)
            uow.drones.upsert(d2)
            uow.missions.upsert(mission)
            uow.recovery.record(...)
        # one COMMIT here, or one ROLLBACK if anything raised

    Repositories are attached lazily so importing this module does not drag in
    the whole mapping layer.
    """

    def __init__(self, factory: Optional[sessionmaker[Session]] = None) -> None:
        self._factory = factory or get_session_factory()
        self.session: Optional[Session] = None

    def __enter__(self) -> "UnitOfWork":
        from app.memory.repository import (
            ActionRepository,
            DecisionRepository,
            DroneRepository,
            IncidentMemoryRepository,
            IncidentRepository,
            MaintenanceRepository,
            MissionRepository,
            RecoveryRepository,
        )

        self.session = self._factory()
        self.drones = DroneRepository(self.session)
        self.missions = MissionRepository(self.session)
        self.incidents = IncidentRepository(self.session)
        self.memory = IncidentMemoryRepository(self.session)
        self.decisions = DecisionRepository(self.session)
        self.actions = ActionRepository(self.session)
        self.recovery = RecoveryRepository(self.session)
        self.maintenance = MaintenanceRepository(self.session)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        assert self.session is not None
        try:
            if exc_type is None:
                self.session.commit()
            else:
                self.session.rollback()
                logger.warning("unit of work rolled back: %s", exc)
        finally:
            self.session.close()
            self.session = None

    def flush(self) -> None:
        """Push pending statements without committing.

        Needed when a later statement in the same transaction depends on a
        server-generated id — an action row referencing the decision row
        created moments earlier, for example.
        """
        assert self.session is not None
        self.session.flush()


def check_connection(settings: Optional[Settings] = None) -> bool:
    """True when the configured database answers.

    Used by the tests to skip with a clear reason rather than fail obscurely,
    and by ``scripts/init_db.py`` to give a useful message when the container
    has not finished starting.
    """
    try:
        with get_engine(settings).connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception as exc:  # pragma: no cover - depends on the environment
        logger.debug("database unreachable: %s", exc)
        return False
