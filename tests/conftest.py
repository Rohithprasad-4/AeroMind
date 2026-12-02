"""Shared fixtures.

Every test gets a freshly seeded world built from the same fixed epoch, so a
failure is always reproducible from the test name alone.

Phase 2's database fixtures live in ``conftest_db.py`` and are re-exported
here. They are lazy: importing them costs nothing, and the Phase 2 suite skips
with a clear reason when no PostgreSQL is reachable.
"""

from __future__ import annotations

import pytest

from tests.conftest_db import (  # noqa: F401  (re-exported as fixtures)
    db_engine,
    db_factory,
    db_session,
    db_url,
    persisted_sim,
)

from app.config import Settings
from app.simulator.seed import build_default_world
from app.simulator.simulator import DroneSimulator


@pytest.fixture
def settings() -> Settings:
    """Explicit settings rather than the cached singleton.

    Tests must not depend on whatever happens to be in a developer's ``.env``.
    """
    return Settings(
        battery_percent_per_km=4.0,
        battery_percent_per_minute_hover=0.8,
        battery_safety_reserve=15.0,
        battery_critical_threshold=20.0,
        battery_warning_threshold=35.0,
    )


@pytest.fixture
def sim(settings: Settings) -> DroneSimulator:
    """A seeded five-drone world at a fixed clock."""
    return build_default_world(settings=settings)
