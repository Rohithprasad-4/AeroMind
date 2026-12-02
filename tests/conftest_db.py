"""Phase 2 database fixtures.

Imported by ``tests/conftest.py`` so that the Phase 1 suite stays free of any
database import — running ``pytest -m phase1`` must not require PostgreSQL.

How these tests get a schema: **by running the Alembic migrations**, not
``metadata.create_all``. If the migrations are broken, the Phase 2 suite fails
to start, which is the point. A test suite that builds its own schema would
pass happily while ``alembic upgrade head`` was broken in production.

If no database is reachable the tests **skip with a reason**. They never pass
quietly — a green run that touched no database would be worse than a red one.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.memory.orm import ALL_TABLES
from app.memory.persistence import StatePersister
from app.memory.session import build_engine
from app.simulator.seed import build_default_world
from app.simulator.simulator import DroneSimulator

ROOT = Path(__file__).resolve().parents[1]

SKIP_REASON = (
    "No PostgreSQL reachable at AEROMIND_TEST_DATABASE_URL (or the configured "
    "test_database_url). Start one with `docker compose up -d postgres` and create "
    "the aeromind_test database. Phase 2 tests are integration tests by design "
    "and are skipped rather than faked."
)


def _test_database_url() -> str:
    return os.getenv("AEROMIND_TEST_DATABASE_URL") or Settings().test_database_url


@pytest.fixture(scope="session")
def db_url() -> str:
    return _test_database_url()


@pytest.fixture(scope="session")
def db_engine(db_url: str):
    """A session-wide engine, with the schema built by Alembic.

    Skips the whole Phase 2 suite if the database cannot be reached.
    """
    engine = build_engine(url=db_url)
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        engine.dispose()
        pytest.skip(f"{SKIP_REASON}\nUnderlying error: {exc}", allow_module_level=True)

    from alembic import command
    from alembic.config import Config

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    # env.py reads this, so the migrations run against the TEST database and
    # never against whatever DATABASE_URL happens to point at.
    os.environ["AEROMIND_ALEMBIC_URL"] = db_url
    command.downgrade(config, "base")
    command.upgrade(config, "head")

    yield engine
    engine.dispose()


@pytest.fixture
def db_factory(db_engine) -> sessionmaker[Session]:
    """Session factory bound to the test database, with the tables emptied.

    Truncating between tests rather than wrapping each one in a rolled-back
    transaction, because the code under test commits — and a test that cannot
    observe a real COMMIT is not testing persistence.
    """
    table_names = ", ".join(table.name for table in ALL_TABLES)
    with db_engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {table_names} RESTART IDENTITY CASCADE"))
    return sessionmaker(bind=db_engine, expire_on_commit=False, future=True)


@pytest.fixture
def db_session(db_factory) -> Session:
    """A plain session for tests that poke at the database directly."""
    session = db_factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture
def persisted_sim(db_factory, settings: Settings) -> tuple[DroneSimulator, StatePersister]:
    """A seeded world with persistence attached and the fleet already saved."""
    sim = build_default_world(settings=settings)
    persister = StatePersister(db_factory).attach(sim)
    return sim, persister
