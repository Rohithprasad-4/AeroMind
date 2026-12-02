"""PHASE 15 — the dashboard's only way to reach AeroMind.

    client = AeroMindClient()
    fleet = client.get_drones()

Every panel in the dashboard goes through this module, and this module speaks
HTTP to the Phase 14 API. That is the whole architecture:

    Streamlit -> FastAPI -> AeroMind

Not to PostgreSQL, not to LangGraph, not to an agent. The dashboard is a
client, and keeping it one is what stops the operator view and the API from
drifting into disagreeing about the state of the world — and what keeps a
second copy of the domain logic from growing in a Streamlit script.

**Failures are values, not stack traces.** A dashboard whose API is down
should say so, not show a traceback to an operator. So every transport and
protocol failure becomes one of the exceptions below, each carrying a sentence
a person can read, and the views turn them into ``st.error``. The one thing
that never happens is an unhandled exception reaching the browser.

**No domain logic.** There is no retry policy that decides an incident is
unimportant, no client-side filtering that hides a drone, no default that
invents a field. What the API said is what the dashboard shows.

``httpx`` rather than ``requests`` because it is already a dependency of this
project, and because its ``MockTransport`` lets the tests exercise this client
against real HTTP semantics without a running server.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import httpx

# Where the API lives. Overridden by AEROMIND_API_URL; the default is the port
# `uvicorn app.api.main:app` serves on locally. No production host is
# hard-coded anywhere (section 3).
DEFAULT_API_URL = "http://localhost:8000"
ENV_API_URL = "AEROMIND_API_URL"

# Generous, because an evaluation run is the slowest thing the dashboard asks
# for and it is synchronous by design. Section 28 of Phase 14 warns against a
# short timeout killing a valid run, and that applies to the client too.
DEFAULT_TIMEOUT = 15.0
EVALUATION_TIMEOUT = 300.0


# ---------------------------------------------------------------------------
# Failures the dashboard knows how to show
# ---------------------------------------------------------------------------


class ApiError(Exception):
    """Base for anything that stopped a call from returning data."""

    def __init__(self, message: str, *, detail: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class ApiUnavailable(ApiError):
    """Nothing answered. The API is not running, or not at that address."""


class ApiTimeout(ApiError):
    """Something answered too slowly, or not at all before the deadline."""


class ApiMalformedResponse(ApiError):
    """A response arrived that was not the JSON the contract promises."""


@dataclass
class ApiStatusError(ApiError):
    """The API refused, and said why in its own error shape.

    Carries the status and the API's ``error`` code so a view can distinguish
    "no evaluation has been run yet" (404, expected, worth an ``st.info``)
    from "that mission has no drone" (409, worth an ``st.warning``).
    """

    status_code: int
    error: str
    detail: str

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        self.status_code = status_code
        self.error = error
        self.detail = detail
        super().__init__(f"{status_code} {error}", detail=detail)

    @property
    def not_found(self) -> bool:
        return self.status_code == 404

    @property
    def conflict(self) -> bool:
        return self.status_code == 409

    @property
    def invalid(self) -> bool:
        return self.status_code in (400, 422)


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


def resolve_base_url(explicit: Optional[str] = None) -> str:
    """The API address: an explicit argument, then the environment, then local."""
    url = explicit or os.environ.get(ENV_API_URL) or DEFAULT_API_URL
    return url.rstrip("/")


class AeroMindClient:
    """A thin, typed wrapper over the Phase 14 endpoints.

    One method per endpoint, named after it, returning the parsed JSON. No
    reshaping happens here — the transformations the charts need live in
    :mod:`dashboard.transform`, so they can be tested without HTTP and this
    can be tested without them.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.base_url = resolve_base_url(base_url)
        self.timeout = timeout
        self._transport = transport

    # -- plumbing -----------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Optional[dict] = None,
        params: Optional[dict] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """One call, with every failure turned into something showable."""
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=timeout or self.timeout,
                transport=self._transport,
            ) as client:
                response = client.request(method, path, json=json, params=params)
        except httpx.TimeoutException as exc:
            raise ApiTimeout(
                f"The API did not respond within {timeout or self.timeout:.0f}s.",
                detail=str(exc),
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiUnavailable(
                f"Could not reach the AeroMind API at {self.base_url}.",
                detail=str(exc),
            ) from exc

        if response.status_code >= 400:
            raise _status_error(response)

        if not response.content:
            # A 2xx with no body is not something any endpoint promises, so it
            # is a contract violation rather than an empty result.
            raise ApiMalformedResponse(
                f"{method} {path} returned {response.status_code} with an empty body."
            )

        try:
            return response.json()
        except ValueError as exc:
            raise ApiMalformedResponse(
                f"{method} {path} did not return JSON.",
                detail=response.text[:200],
            ) from exc

    # -- health -------------------------------------------------------------

    def get_health(self) -> dict:
        return self._request("GET", "/health", timeout=5.0)

    def get_ready(self) -> dict:
        return self._request("GET", "/ready", timeout=5.0)

    def is_up(self) -> bool:
        """Whether the API answers at all. Never raises — it is the status light."""
        try:
            self.get_health()
            return True
        except ApiError:
            return False

    # -- fleet --------------------------------------------------------------

    def get_drones(self, *, assignable_only: bool = False) -> dict:
        params = {"assignable_only": "true"} if assignable_only else None
        return self._request("GET", "/drones", params=params)

    def get_drone(self, drone_id: str) -> dict:
        return self._request("GET", f"/drones/{drone_id}")

    # -- missions -----------------------------------------------------------

    def get_missions(self) -> dict:
        return self._request("GET", "/missions")

    def get_mission(self, mission_id: str) -> dict:
        return self._request("GET", f"/missions/{mission_id}")

    def get_timeline(self, mission_id: str) -> dict:
        return self._request("GET", f"/missions/{mission_id}/timeline")

    def recover_mission(
        self,
        mission_id: str,
        *,
        incident_type: str = "DRONE_FAILURE",
        severity: Optional[str] = None,
        details: Optional[dict] = None,
        execute_actions: bool = True,
    ) -> dict:
        """Ask the workflow to handle a mission's trouble.

        Note what is not a parameter: the replacement drone. The API does not
        accept one, because choosing it belongs to the planner and the safety
        engine — and a dashboard that offered the choice would be putting
        resource selection in an operator's hands by the back door.
        """
        body: dict[str, Any] = {
            "incident_type": incident_type,
            "details": details or {},
            "execute_actions": execute_actions,
        }
        if severity:
            body["severity"] = severity
        return self._request(
            "POST", f"/missions/{mission_id}/recover", json=body, timeout=60.0
        )

    # -- incidents ----------------------------------------------------------

    def submit_incident(
        self,
        *,
        incident_type: str,
        drone_id: str,
        severity: Optional[str] = None,
        details: Optional[dict] = None,
        execute_actions: bool = True,
    ) -> dict:
        body: dict[str, Any] = {
            "incident_type": incident_type,
            "drone_id": drone_id,
            "details": details or {},
            "execute_actions": execute_actions,
        }
        if severity:
            body["severity"] = severity
        return self._request("POST", "/incidents", json=body, timeout=60.0)

    def get_incident(self, incident_id: str) -> dict:
        return self._request("GET", f"/incidents/{incident_id}")

    # -- evaluation ---------------------------------------------------------

    def get_scenarios(self) -> dict:
        return self._request("GET", "/evaluation/scenarios")

    def run_evaluation(
        self,
        *,
        scenario_ids: Optional[list[str]] = None,
        categories: Optional[list[str]] = None,
    ) -> dict:
        body: dict[str, Any] = {}
        if scenario_ids:
            body["scenario_ids"] = scenario_ids
        if categories:
            body["categories"] = categories
        return self._request(
            "POST", "/evaluation/run", json=body, timeout=EVALUATION_TIMEOUT
        )

    def get_evaluation_results(self) -> dict:
        return self._request("GET", "/evaluation/results")


def _status_error(response: httpx.Response) -> ApiStatusError:
    """Read the API's own error shape, falling back when it is not there.

    Every Phase 14 failure returns ``{error, detail, request_id}``. Anything
    else — a proxy's HTML 502, say — still has to become a showable message
    rather than an exception about parsing.
    """
    error = f"http_{response.status_code}"
    detail = response.text[:200] if response.text else response.reason_phrase

    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get("error", error)
            detail = body.get("detail", detail)
    except ValueError:
        pass

    return ApiStatusError(response.status_code, error, detail)
