"""PHASE 10 — looking at one frame, and saying only what is in it.

The analyst sits between the frame selector and the perception agent. It asks
the vision model one question — *what is visible?* — and returns a structured
:class:`~app.graph.state.VisualObservation`.

Three boundaries, and all three are structural rather than advisory:

**It observes; it does not conclude.** The schema the model fills has no
severity field, no action field and no drone id. There is nowhere for "dispatch
two drones" to go. If the model writes that in its scene description it is a
sentence in a string, and the perception agent reads it as a sentence in a
string — the decision layer proposes actions, and the safety engine authorises
them, exactly as before.

**It cannot act.** The analyst holds a provider and nothing else: no simulator,
no repository, no tools. The most it can do is return a model.

**It never invents.** Every failure — no provider, no frame, a call that timed
out, an answer that did not validate — produces an observation with
``available=False`` and the reason attached. A blank observation is a correct
answer; a fabricated one would be the worst output this system could produce,
because everything downstream would treat it as evidence.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.graph.state import VisualObservation
from app.simulator.models import Incident
from app.vision.frames import (
    FrameError,
    ImageFrame,
    requires_visual_analysis,
    select_frame,
)
from app.vision.provider import VisionError, VisionProvider

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are the visual observation component of AeroMind, an autonomous drone
operations system. You are shown one still frame from a drone camera and you
answer one question: what can be seen?

You report observations. You do not draw operational conclusions.

Rules, in every response:
- Describe what is visible. Do not classify the incident, do not assess
  severity, and do not recommend or name any action. Other components do those
  things, and they are not yours to do.
- Name objects as what they look like, not as what they might mean. "Two
  upright shapes near the fence" is an observation. "Two intruders" is a
  conclusion, and usually a wrong one.
- State your uncertainty explicitly. Say what the image does NOT establish —
  poor light, distance, occlusion, an ambiguous shape. This field is required.
  If an image genuinely leaves nothing in doubt, say so, but that is rare in a
  low-resolution frame from altitude.
- Calibrate your confidence to what the image actually supports. A blurred
  shape at dusk is not a confident observation, whatever it resembles.
- If the frame shows nothing relevant, say that. An unremarkable scene is a
  useful answer and you should give it plainly.
- Report only what is in this frame. You have no telemetry, no fleet state and
  no history, and you must not guess at any of them.
""".strip()


class VisualVerdict(BaseModel):
    """What the vision model is entitled to report. Nothing more.

    Note what is absent: no severity, no incident type, no drone, no action,
    no confidence *about the incident*. The model can describe a scene and say
    how sure it is of the description, and that is the whole of its authority.
    A field it does not have is a conclusion it cannot reach.
    """

    observed_objects: list[str] = Field(
        default_factory=list,
        description="What is visible, as plain noun phrases. No interpretation.",
    )
    scene_description: str = Field(
        description="One or two sentences describing the frame."
    )
    relevant_evidence: list[str] = Field(
        default_factory=list,
        description="The observations that bear on why this frame was requested.",
    )
    confidence: float = Field(ge=0, le=1, description="How sure you are of the description.")
    uncertainty: str = Field(
        description="What this image does NOT establish. Required; never leave it blank."
    )


def _prompt_for(incident: Incident) -> str:
    """What to ask about this frame.

    Deliberately short, and deliberately about the picture. The incident type
    and the operator's note are given as *why the frame was requested*, not as
    an answer to confirm — a model told "this is suspicious activity" and asked
    what it sees will find suspicious activity.
    """
    note = incident.evidence.get("note") if isinstance(incident.evidence, dict) else None
    lines = [
        "A drone camera frame was flagged for review.",
        f"Reason it was flagged: {incident.type.value.replace('_', ' ').lower()}"
        + (f" — {note}" if note else "") + ".",
        "",
        "Describe what is actually visible in the frame. Do not assume the "
        "reason above is correct: if the frame does not support it, say so.",
    ]
    return "\n".join(lines)


class VisualAnalyst:
    """Runs the vision model over one frame. Holds a provider and nothing else.

        analyst = VisualAnalyst(provider)
        observation = analyst.for_incident(incident)

    ``for_incident`` is the whole interface. It applies the event-driven gate
    first, so an incident that needs no picture costs nothing at all — not a
    call, not a file read.
    """

    def __init__(
        self,
        provider: Optional[VisionProvider] = None,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        self.provider = provider
        self.settings = settings or get_settings()

    # -- the interface ------------------------------------------------------

    def for_incident(self, incident: Incident) -> Optional[VisualObservation]:
        """Look at this incident's frame, if looking at one is worth doing.

        Returns ``None`` when the incident needs no visual analysis — which is
        most of them. That is different from an observation that came back
        empty: ``None`` means nobody looked, and nothing was spent.
        """
        if not self.settings.vision_enabled:
            return None
        if not requires_visual_analysis(incident):
            return None

        try:
            frame = select_frame(incident)
        except FrameError as exc:
            # The incident said there was a frame and there was not, or it
            # could not be read. That is worth recording: something upstream
            # is wrong, and perception should know it is working blind.
            logger.warning("vision: no usable frame for %s — %s", incident.id, exc)
            return VisualObservation(available=False, error=f"Frame unavailable: {exc}")

        if frame is None:  # pragma: no cover - the gate above already returned
            return None

        if self.provider is None:
            logger.info(
                "vision: %s would be analysed, but no vision model is configured",
                incident.id,
            )
            return VisualObservation(
                available=False,
                frame_path=frame.path,
                error="No vision model is configured.",
            )

        return self.observe(frame, incident=incident)

    def observe(self, frame: ImageFrame, *, incident: Incident) -> VisualObservation:
        """One call, timed and logged, with every failure contained.

        Nothing here re-raises. A vision failure must not fail the run: the
        incident still has its telemetry, perception still has a job, and the
        decision layer still has to decide something. What it must not do is
        proceed believing it saw something.
        """
        assert self.provider is not None  # for_incident checks
        started = time.perf_counter()

        logger.info(
            "vision: analysing %s for %s (%d bytes, %s)",
            frame.name,
            incident.id,
            frame.size_bytes,
            getattr(self.provider, "model", "?"),
        )

        try:
            verdict = self.provider.observe(
                system=SYSTEM_PROMPT,
                user=_prompt_for(incident),
                frame=frame,
                schema=VisualVerdict,
            )
        except VisionError as exc:
            elapsed = (time.perf_counter() - started) * 1000
            logger.error(
                "vision: %s failed after %.0f ms: %s", frame.name, elapsed, exc
            )
            return VisualObservation(
                available=False,
                frame_path=frame.path,
                error=f"{type(exc).__name__}: {exc}",
                produced_by=_provenance(self.provider),
            )
        except Exception as exc:  # noqa: BLE001 - a provider that raised something else
            elapsed = (time.perf_counter() - started) * 1000
            logger.exception("vision: %s raised after %.0f ms", frame.name, elapsed)
            return VisualObservation(
                available=False,
                frame_path=frame.path,
                error=f"{type(exc).__name__}: {exc}",
                produced_by=_provenance(self.provider),
            )

        elapsed = (time.perf_counter() - started) * 1000
        logger.info(
            "vision: %s -> %d objects, confidence %.2f in %.0f ms",
            frame.name,
            len(verdict.observed_objects),
            verdict.confidence,
            elapsed,
        )

        return VisualObservation(
            available=True,
            frame_path=frame.path,
            observed_objects=list(verdict.observed_objects),
            scene_description=verdict.scene_description,
            relevant_evidence=list(verdict.relevant_evidence),
            confidence=verdict.confidence,
            uncertainty=verdict.uncertainty,
            produced_by=_provenance(self.provider),
        )


def _provenance(provider: VisionProvider) -> str:
    """Which model looked, so a trace never has to guess."""
    return f"{getattr(provider, 'name', 'vision')}:{getattr(provider, 'model', '?')}"


def try_build_analyst(settings: Optional[Settings] = None) -> Optional[VisualAnalyst]:
    """An analyst, or ``None`` when visual analysis is switched off.

    ``None`` means the perception node does not look at frames at all, and the
    workflow behaves exactly as it did in Phase 9.
    """
    from app.vision.provider import try_build_vision_provider

    settings = settings or get_settings()
    if not settings.vision_enabled:
        return None
    provider = try_build_vision_provider(settings)
    if provider is None:
        return None
    return VisualAnalyst(provider, settings=settings)
