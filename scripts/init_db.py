"""Create the schema and, optionally, seed the fleet.

    python scripts/init_db.py                 # migrate only
    python scripts/init_db.py --seed          # migrate, then load the seed world
    python scripts/init_db.py --reset --seed  # delete every row first

``--reset`` deletes all data. It is guarded by an explicit flag and prints what
it is about to do, because pointing it at the wrong ``DATABASE_URL`` would wipe
a live fleet's history.

The schema itself is created by Alembic, not by ``metadata.create_all``. Using
the migrations here means the path this script exercises is the same one a
deployment uses — a migration that only ever runs in production is a migration
nobody has tested.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.memory import (  # noqa: E402
    StatePersister,
    UnitOfWork,
    check_connection,
    clear_all,
)
from app.simulator.seed import build_default_world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def redacted(url: str) -> str:
    """The URL with the password removed, for printing."""
    if "@" not in url or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    credentials, host = rest.split("@", 1)
    user = credentials.split(":", 1)[0]
    return f"{scheme}://{user}:***@{host}"


def migrate() -> None:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    command.upgrade(config, "head")


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialise the AeroMind database.")
    parser.add_argument("--seed", action="store_true", help="load data/world_seed.json")
    parser.add_argument(
        "--seed-if-empty",
        action="store_true",
        help="load data/world_seed.json only when no drones exist yet",
    )
    parser.add_argument("--reset", action="store_true", help="DELETE every row first")
    args = parser.parse_args()

    settings = get_settings()
    print(f"database: {redacted(settings.database_url)}")

    if not check_connection(settings):
        print(
            "\nCannot reach the database.\n"
            "  Start it with:  docker compose up -d postgres\n"
            "  Then check DATABASE_URL in your .env.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    print("running migrations...")
    migrate()
    print("schema is at head")

    if args.reset:
        print("deleting all rows...")
        with UnitOfWork() as uow:
            assert uow.session is not None
            clear_all(uow.session)

    seed = args.seed
    if args.seed_if_empty and not seed:
        # The container startup path. Seeding unconditionally on every restart
        # would overwrite the fleet with its opening positions, which is
        # exactly the state the database volume exists to preserve.
        with UnitOfWork() as uow:
            existing = uow.drones.count()
        if existing:
            print(f"database already holds {existing} drones; not seeding")
        else:
            seed = True

    if seed:
        sim = build_default_world()
        StatePersister().save_world(sim)
        print(
            f"seeded {len(sim.drones)} drones, {len(sim.missions)} missions "
            f"from data/world_seed.json"
        )

    with UnitOfWork() as uow:
        print(f"drones in database: {uow.drones.count()}")


if __name__ == "__main__":
    main()
