"""PHASE 10 — selective visual perception.

A vision model, used only where a picture carries something telemetry does not.

    frames.py     which incidents are worth looking at, and what to look at
    provider.py   the model, behind one interface; no SDK escapes this module
    fake.py       scripted and failing doubles, for tests and offline demos
    analyst.py    one frame in, one structured observation out

The shape of the phase in one line: **the VLM observes, the perception agent
interprets, the decision agent decides, the safety engine authorises.** Nothing
in this package can move a drone, call a tool or change a mission — it holds a
provider and returns a model, and the schema it fills has no field for an
action.

Event-driven by construction. Most incidents never reach this package at all:
a battery reading is a number, and no photograph of the airframe changes what
it means. There is no continuous inference here, and no video.
"""

from app.vision.analyst import (
    SYSTEM_PROMPT,
    VisualAnalyst,
    VisualVerdict,
    try_build_analyst,
)
from app.vision.fake import FailingVision, ScriptedVision
from app.vision.frames import (
    DEFAULT_FRAMES,
    FIXTURES,
    FRAMES_DIR,
    VISUAL_INCIDENT_TYPES,
    FrameError,
    ImageFrame,
    fixture_path,
    load_frame,
    requires_visual_analysis,
    select_frame,
)
from app.vision.provider import (
    GeminiVision,
    VisionCallError,
    VisionConfigurationError,
    VisionError,
    VisionProvider,
    VisionResponseError,
    build_vision_provider,
    try_build_vision_provider,
)

__all__ = [
    "DEFAULT_FRAMES",
    "FIXTURES",
    "FRAMES_DIR",
    "FailingVision",
    "FrameError",
    "GeminiVision",
    "ImageFrame",
    "SYSTEM_PROMPT",
    "ScriptedVision",
    "VISUAL_INCIDENT_TYPES",
    "VisionCallError",
    "VisionConfigurationError",
    "VisionError",
    "VisionProvider",
    "VisionResponseError",
    "VisualAnalyst",
    "VisualVerdict",
    "build_vision_provider",
    "fixture_path",
    "load_frame",
    "requires_visual_analysis",
    "select_frame",
    "try_build_analyst",
    "try_build_vision_provider",
]
