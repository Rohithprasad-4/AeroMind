"""PHASE 10 — which incidents are worth looking at, and what to look at.

The gate that keeps this phase from becoming expensive. A vision model is the
slowest and costliest thing in the pipeline, and for most incidents it has
nothing to add: a battery at 18% is a number, not a picture, and no photograph
of the airframe will change what that number means.

So the rule is event-driven and deterministic — a set membership and a file
lookup, no model involved in deciding whether to call a model::

    incident -> requires_visual_analysis() -> select_frame() -> VLM
                        |
                        no -> nothing happens at all

There is no continuous inference here, no video, and no frame-by-frame
anything. One incident, at most one frame, and only when a picture could
carry information the telemetry does not.

The frames themselves are five small committed PNGs of one simulated site.
They exist so the pipeline can be exercised end to end without a camera; they
are fixtures, not a dataset, and nothing is trained on them.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from app.simulator.models import Incident, IncidentType

logger = logging.getLogger(__name__)

FRAMES_DIR = Path(__file__).resolve().parent / "frames"

# The incident types where a picture can carry something telemetry cannot.
#
# UNUSUAL_ACTIVITY is the clearest case: the raw event is a motion cue with no
# idea what moved. OBSTACLE_DETECTED and EQUIPMENT_DAMAGE are the same shape of
# problem — a sensor says "something", and what that something *is* decides
# whether it matters.
#
# Everything absent from this set is deliberately absent. A low battery, a GNSS
# dropout, a lost command link and an airframe fault are all fully described by
# their telemetry, and pointing a camera at them would spend an inference to
# learn nothing.
VISUAL_INCIDENT_TYPES = frozenset(
    {
        IncidentType.UNUSUAL_ACTIVITY,
        IncidentType.OBSTACLE_DETECTED,
        IncidentType.EQUIPMENT_DAMAGE,
    }
)

# Which fixture stands in for which kind of incident, when the simulator did
# not attach a specific frame. A plain mapping rather than anything clever:
# frame selection has to be reproducible, because a test that sometimes picks a
# different picture is a test that sometimes fails.
DEFAULT_FRAMES = {
    IncidentType.UNUSUAL_ACTIVITY: "unusual_activity.png",
    IncidentType.OBSTACLE_DETECTED: "obstacle.png",
    IncidentType.EQUIPMENT_DAMAGE: "infrastructure_damage.png",
}

# Every fixture, including the ones no incident type maps to. ``normal_yard``
# is the control — the frame that should produce an unremarkable observation —
# and ``smoke_plume`` is available to a caller that knows it has a fire cue.
FIXTURES = (
    "normal_yard.png",
    "unusual_activity.png",
    "obstacle.png",
    "infrastructure_damage.png",
    "smoke_plume.png",
)

MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

# A frame larger than this is refused rather than sent. A vision API bills by
# the image, and an accidental 50MB upload is a bill and a timeout, not a
# better observation.
MAX_FRAME_BYTES = 4 * 1024 * 1024


class FrameError(ValueError):
    """The frame could not be read, or is not something to send to a model."""


class ImageFrame(BaseModel):
    """One image on its way to a vision model.

    Holds the bytes, not a path, because the provider needs the content and
    because a path that resolves differently on two machines is a bug waiting
    for a deployment. ``path`` is kept alongside for the trace and the
    citation — an observation nobody can trace back to a frame is not evidence.
    """

    path: str
    media_type: str = "image/png"
    content: bytes = Field(repr=False)

    @property
    def size_bytes(self) -> int:
        return len(self.content)

    @property
    def name(self) -> str:
        return Path(self.path).name


def load_frame(path: Path | str) -> ImageFrame:
    """Read one frame off disk. Raises rather than returning something empty."""
    path = Path(path)
    if not path.is_file():
        raise FrameError(f"{path} is not a readable frame.")

    media_type = MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise FrameError(
            f"{path.name} is a {path.suffix or 'extensionless'} file; "
            f"expected one of {sorted(MEDIA_TYPES)}."
        )

    content = path.read_bytes()
    if not content:
        raise FrameError(f"{path.name} is empty.")
    if len(content) > MAX_FRAME_BYTES:
        raise FrameError(
            f"{path.name} is {len(content)} bytes, over the {MAX_FRAME_BYTES} limit."
        )

    return ImageFrame(path=str(path), media_type=media_type, content=content)


def fixture_path(name: str) -> Path:
    """The path to one of the bundled fixtures."""
    return FRAMES_DIR / name


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def requires_visual_analysis(incident: Incident) -> bool:
    """Would a picture tell us something the telemetry does not?

    Two ways to be true, and both are facts about the incident rather than
    guesses about it:

    * the simulator attached a frame to this incident, which is the camera
      saying "this is why I fired"; or
    * the incident is of a kind whose whole question is *what is out there*.

    Deterministic, cheap, and it calls nothing. Deciding whether to spend an
    inference must not itself cost an inference.
    """
    if incident.image_path:
        return True
    return incident.type in VISUAL_INCIDENT_TYPES


def select_frame(incident: Incident) -> Optional[ImageFrame]:
    """The one frame worth looking at for this incident, or ``None``.

    An incident that carries its own ``image_path`` uses it — that is the
    association the simulator already made, and second-guessing it would mean
    analysing a different picture from the one that raised the event.
    Otherwise a fixture stands in for the incident type.

    Returns ``None`` rather than raising when there is nothing to look at: no
    frame is an ordinary outcome, not a failure. A frame that exists but
    cannot be read *is* a failure, and raises.
    """
    if not requires_visual_analysis(incident):
        logger.debug(
            "vision: %s (%s) needs no visual analysis", incident.id, incident.type.value
        )
        return None

    if incident.image_path:
        candidate = Path(incident.image_path)
        if not candidate.is_absolute() and not candidate.exists():
            # A bare name is taken as one of the bundled fixtures, which is how
            # the simulator refers to them.
            candidate = fixture_path(candidate.name)
        frame = load_frame(candidate)
        logger.info("vision: %s -> %s (from the incident)", incident.id, frame.name)
        return frame

    name = DEFAULT_FRAMES.get(incident.type)
    if name is None:  # pragma: no cover - every visual type has a default
        return None

    frame = load_frame(fixture_path(name))
    logger.info("vision: %s -> %s (by incident type)", incident.id, frame.name)
    return frame
