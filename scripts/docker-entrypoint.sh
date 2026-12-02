#!/usr/bin/env sh
# ---------------------------------------------------------------------------
# Bring the schema to head, then start whatever the image was asked to run.
#
# The migration itself is not reimplemented here. scripts/init_db.py already
# runs `alembic upgrade head` against the configured DATABASE_URL, and it is
# the path a developer uses by hand, so this is the same code on both sides of
# the container boundary. A migration that only ever runs in a deployment is a
# migration nobody has tested.
#
# Seeding is the part that needs care. `--seed` overwrites the world with
# data/world_seed.json, which on a restart would destroy the state the volume
# exists to keep. `--seed-if-empty` writes the seed only when there are no
# drones, so the first `docker compose up` gets a fleet and every restart after
# it gets whatever the fleet has become.
#
# Waiting for PostgreSQL is not done here: compose holds this container until
# the postgres healthcheck passes (depends_on / service_healthy), which is a
# real readiness signal rather than a sleep.
# ---------------------------------------------------------------------------
set -e

if [ "${AEROMIND_SEED_ON_EMPTY:-true}" = "true" ]; then
    python scripts/init_db.py --seed-if-empty
else
    python scripts/init_db.py
fi

# The evaluation harness truncates whatever database it is given and writes its
# own scenario worlds — which is why the API hands it this one and never the
# operational database. It needs the schema but no seed: every scenario builds
# its own fleet. A failure here is not fatal; the scenarios that need a
# database are then reported as skipped, which is visible, rather than run
# against the live fleet, which would not be.
if [ -n "${AEROMIND_TEST_DATABASE_URL:-}" ]; then
    DATABASE_URL="${AEROMIND_TEST_DATABASE_URL}" python scripts/init_db.py \
        || echo "entrypoint: the evaluation database could not be migrated;" \
                "database-backed scenarios will be skipped"
fi

exec "$@"
