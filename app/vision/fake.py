"""Fake vision providers, for tests and offline demos. Never for production.

The same two shapes as :mod:`app.llm.fake`, and for the same reasons.

:class:`ScriptedVision` returns answers you hand it — as ready-made models, or
as dicts that go through real Pydantic validation, which is how a malformed
response is simulated without inventing a second error path.
:class:`FailingVision` raises whatever you hand it, because the failure paths
are the ones worth testing: a system that quietly makes something up when the
camera is unavailable is worse than one that says it could not see.

Both record every call, including which frame they were shown, so a test can
assert that the *right* picture was analysed — and, more often, that no call
was made at all.

Kept in ``app/`` rather than ``tests/`` so the demo can use them, and named
``fake`` so nobody mistakes one for a real provider in a stack trace.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional, TypeVar, Union

from pydantic import BaseModel, ValidationError

from app.vision.frames import ImageFrame
from app.vision.provider import VisionResponseError

T = TypeVar("T", bound=BaseModel)

Answer = Union[BaseModel, dict, Callable[[str, ImageFrame, type], Union[BaseModel, dict]]]


class ScriptedVision:
    """Returns answers you script, either by frame name or in order.

        # by frame — use this when several incidents share one provider
        ScriptedVision({"unusual_activity.png": observation})

        # in order — fine for a single analysis under test
        ScriptedVision([observation])

    Keyed by frame rather than by schema, because the frame is what varies
    between calls here and it keeps a test honest: script an answer for the
    obstacle frame and it cannot be returned for the yard.
    """

    name = "scripted"

    def __init__(
        self,
        answers: Union[Iterable[Answer], dict[str, Answer], None] = None,
        *,
        model: str = "scripted-vision-1",
    ) -> None:
        self.model = model
        self._by_frame: dict[str, Answer] = {}
        self._queue: list[Answer] = []

        if isinstance(answers, dict):
            self._by_frame = dict(answers)
        elif answers is not None:
            self._queue = list(answers)

        self.calls: list[dict] = []

    def queue(self, answer: Answer) -> "ScriptedVision":
        self._queue.append(answer)
        return self

    def observe(self, *, system: str, user: str, frame: ImageFrame, schema: type[T]) -> T:
        self.calls.append(
            {"system": system, "user": user, "frame": frame.name, "schema": schema.__name__}
        )

        answer: Optional[Answer]
        if self._by_frame:
            answer = self._by_frame.get(frame.name)
            if answer is None:
                raise VisionResponseError(
                    f"ScriptedVision has no answer for {frame.name}."
                )
        elif self._queue:
            answer = self._queue.pop(0)
        else:
            raise VisionResponseError(
                f"ScriptedVision has no answer queued for {schema.__name__}."
            )

        if callable(answer) and not isinstance(answer, BaseModel):
            answer = answer(user, frame, schema)

        if isinstance(answer, BaseModel):
            return answer

        try:
            return schema.model_validate(answer)
        except ValidationError as exc:
            # Exactly what a real provider does with a malformed answer, so the
            # test exercises the real handling rather than a special case.
            raise VisionResponseError(f"vision response failed validation: {exc}") from exc

    @property
    def frames_seen(self) -> list[str]:
        return [call["frame"] for call in self.calls]

    @property
    def called(self) -> bool:
        return bool(self.calls)


class FailingVision:
    """Raises whatever you hand it, on every call.

        FailingVision(VisionCallError("gateway timeout", attempts=2))
    """

    name = "failing"

    def __init__(self, error: Exception, *, model: str = "failing-vision-1") -> None:
        self.model = model
        self._error = error
        self.calls: list[dict] = []

    def observe(self, *, system: str, user: str, frame: ImageFrame, schema: type[T]) -> T:
        self.calls.append({"system": system, "user": user, "frame": frame.name})
        raise self._error

    @property
    def called(self) -> bool:
        return bool(self.calls)
