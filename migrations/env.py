"""Alembic environment.

The database URL comes from ``app.config.Settings`` — that is, from the
environment — not from ``alembic.ini``. One source of truth for the connection
string, and no chance of committing a password in a config file.

Tests override it by setting ``AEROMIND_ALEMBIC_URL`` before running
``alembic upgrade head``, which is how the integration suite builds its schema
against the test database using the real migrations rather than
``metadata.create_all``. Running the migrations is the only way to prove they
work.
"""

from __future__ import annotations

import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.memory.orm import Base  # noqa: E402

config = context.config

if config.config_file_name is not None:
    # disable_existing_loggers=False is not optional here, despite being the
    # stdlib default. fileConfig otherwise sets ``disabled = True`` on every
    # logger that already exists, which in this process means all eighty-odd
    # ``app.*`` loggers — so anything that runs a migration and then does work
    # (scripts/init_db.py, an API that migrates on startup) would spend the
    # rest of its life unable to log. Alembic's own logging configuration is
    # still applied; only the silencing of everyone else's is turned off.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def get_url() -> str:
    return os.getenv("AEROMIND_ALEMBIC_URL") or get_settings().database_url


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting."""
    context.configure(
        url=get_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = get_url()
    connectable = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            # Without these, autogenerate misses a column whose type changed
            # and a server default that was added or removed.
            compare_type=True,
            compare_server_default=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
