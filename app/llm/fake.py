"""Fake providers for tests and offline demos. Never for production.

Two of them, and the difference matters:

* :class:`ScriptedProvider` returns answers you hand it. Deterministic, no
  network, no key. This is what the Phase 4 test suite uses, and what
  ``scripts/phase4_demo.py --fake`` uses so the demo runs anywhere.
* :class:`FailingProvider` raises whatever you hand it. Testing the failure
  paths matters more than testing the happy path here: an agent that quietly
  degrades when the API is down is worse than one that stops.

Kept in ``app/`` rather than ``tests/`` so the demo can use it too, and named
``fake`` so nobody mistakes it for a real provider in a stack trace.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional, TypeVar, Union

from pydantic import BaseModel, ValidationError

from app.llm.provider import LLMResponseError

T = TypeVar("T", bound=BaseModel)

# What a scripted answer can be: a ready-made model, a dict to validate
# against the schema (which is how a malformed response is simulated), or a
# callable for when the answer should depend on the prompt.
Answer = Union[BaseModel, dict, Callable[[str, str, type], Union[BaseModel, dict]]]


class ScriptedProvider:
    """Returns answers you script, either by schema or in order.

        # by schema — use this when several agents share one provider
        ScriptedProvider({"PerceptionVerdict": verdict, "MissionVerdict": ...})

        # in order — fine for a single agent under test
        ScriptedProvider([PerceptionVerdict(...)])

    Prefer the mapping form inside the graph. The three analysis nodes run in
    one LangGraph superstep and the order they happen to execute in is not a
    contract; a positional queue would make a test depend on it.

    Records every call in :attr:`calls`, so a test can assert what the agent
    actually put in the prompt — which is how "the LLM was given real state"
    is verified rather than assumed.
    """

    name = "scripted"

    def __init__(
        self,
        answers: Optional[Union[Iterable[Answer], dict[str, Answer]]] = None,
        *,
        model: str = "scripted-1",
    ) -> None:
        self.model = model
        self._by_schema: dict[str, Answer] = {}
        self._answers: list[Answer] = []
        if isinstance(answers, dict):
            self._by_schema = dict(answers)
        else:
            self._answers = list(answers or [])
        self.calls: list[dict] = []

    def queue(self, answer: Answer) -> "ScriptedProvider":
        self._answers.append(answer)
        return self

    def structured(self, *, system: str, user: str, schema: type[T]) -> T:
        self.calls.append({"system": system, "user": user, "schema": schema.__name__})

        if self._by_schema:
            if schema.__name__ not in self._by_schema:
                raise LLMResponseError(
                    f"ScriptedProvider has no answer queued for {schema.__name__}."
                )
            answer = self._by_schema[schema.__name__]
        elif not self._answers:
            raise LLMResponseError(
                f"ScriptedProvider has no answer queued for {schema.__name__}."
            )
        else:
            answer = self._answers[0] if len(self._answers) == 1 else self._answers.pop(0)

        if callable(answer) and not isinstance(answer, BaseModel):
            answer = answer(system, user, schema)

        if isinstance(answer, BaseModel):
            return answer

        # A dict goes through real validation, so a test can queue a malformed
        # payload and get the same LLMResponseError the Gemini path raises.
        try:
            return schema.model_validate(answer)
        except ValidationError as exc:
            raise LLMResponseError(
                f"scripted response failed {schema.__name__} validation: {exc}"
            ) from exc

    @property
    def last_prompt(self) -> str:
        return self.calls[-1]["user"] if self.calls else ""


class FailingProvider:
    """Raises on every call. For the error paths."""

    name = "failing"

    def __init__(self, error: Exception, *, model: str = "failing-1") -> None:
        self.model = model
        self.error = error
        self.calls = 0

    def structured(self, *, system: str, user: str, schema: type[T]) -> T:
        self.calls += 1
        raise self.error
