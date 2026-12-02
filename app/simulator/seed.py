"""Building a world to simulate.

Kept separate from :mod:`app.simulator.simulator` so the simulator stays a pure
state machine with no opinion about which drones exist. Phase 12 leans on this:
each evaluation scenario loads a seed file, mutates a couple of fields, and
runs — without any scenario being able to reach into simulator internals.

Not part of the file list in section 22 of the specification; added because
hard-coding a fleet inside the simulator would have made the evaluation
harness awkward. See the README section on deviations.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from app.config import Settings
from app.simulator.models import Drone, LandingSite, Mission
from app.simulator.simulator import DEFAULT_EPOCH, DroneSimulator

# Repository root -> data/world_seed.json
DEFAULT_SEED_PATH = Path(__file__).resolve().parents[2] / "data" / "world_seed.json"


def load_seed(path: Path | str = DEFAULT_SEED_PATH) -> dict[str, Any]:
    """Read a seed file into a plain dict."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_world(
    seed: Optional[dict[str, Any]] = None,
    *,
    settings: Optional[Settings] = None,
    epoch: datetime = DEFAULT_EPOCH,
) -> DroneSimulator:
    """Construct a simulator from seed data.

    Validation happens here, through the Pydantic models: a seed file with a
    latitude of 200 or an unknown capability fails at load rather than halfway
    through a scenario.
    """
    data = seed if seed is not None else load_seed()
    sim = DroneSimulator(settings=settings, epoch=epoch)

    for raw in data.get("sites", []):
        sim.add_site(LandingSite.model_validate(raw))
    for raw in data.get("drones", []):
        drone = Drone.model_validate(raw)
        drone.last_seen = sim.now
        sim.add_drone(drone)
    for raw in data.get("missions", []):
        mission = Mission.model_validate(raw)
        mission.created_at = sim.now
        sim.add_mission(mission)

    # Fail fast on a world that cannot support the recovery logic at all.
    sim.main_dock
    return sim


def build_default_world(**kwargs: Any) -> DroneSimulator:
    """The five-drone demo world used by the tests and the Phase 1 demo."""
    return build_world(load_seed(), **kwargs)
