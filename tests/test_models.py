"""Phase 1: the domain models and the battery arithmetic they carry."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.simulator.models import (
    Coordinates,
    Drone,
    DroneCapability,
    DroneStatus,
    LandingSite,
    Mission,
    MissionPriority,
    SiteKind,
    SiteOperationalStatus,
    SiteSafetyStatus,
)

pytestmark = pytest.mark.phase1

DOCK = Coordinates(latitude=17.45, longitude=78.38)


def _drone(**overrides) -> Drone:
    base = {
        "id": "DX",
        "name": "Test",
        "battery": 100.0,
        "coordinates": DOCK,
        "capabilities": [DroneCapability.RGB_CAMERA],
    }
    return Drone(**{**base, **overrides})


def _site(**overrides) -> LandingSite:
    base = {
        "id": "SX",
        "name": "Test pad",
        "kind": SiteKind.SAFE_LANDING,
        "coordinates": Coordinates(latitude=17.47, longitude=78.39),
        "approach_battery_cost": 2.0,
    }
    return LandingSite(**{**base, **overrides})


class TestCoordinates:
    def test_distance_to_self_is_zero(self) -> None:
        assert DOCK.distance_km(DOCK) == pytest.approx(0.0, abs=1e-9)

    def test_distance_is_symmetric(self) -> None:
        other = Coordinates(latitude=17.47, longitude=78.41)
        assert DOCK.distance_km(other) == pytest.approx(other.distance_km(DOCK))

    def test_known_separation(self) -> None:
        """One degree of latitude is about 111 km anywhere on the globe."""
        north = Coordinates(latitude=18.45, longitude=78.38)
        assert DOCK.distance_km(north) == pytest.approx(111.2, rel=0.01)

    def test_rejects_impossible_latitude(self) -> None:
        with pytest.raises(ValidationError):
            Coordinates(latitude=200.0, longitude=0.0)


class TestDroneCapabilities:
    def test_has_capabilities_is_a_subset_check(self) -> None:
        drone = _drone(capabilities=[DroneCapability.RGB_CAMERA, DroneCapability.THERMAL_CAMERA])
        assert drone.has_capabilities([DroneCapability.THERMAL_CAMERA])
        assert not drone.has_capabilities([DroneCapability.LIDAR])

    def test_empty_requirement_is_always_satisfied(self) -> None:
        assert _drone().has_capabilities([])

    def test_duplicates_are_collapsed(self) -> None:
        drone = _drone(capabilities=[DroneCapability.RGB_CAMERA, DroneCapability.RGB_CAMERA])
        assert drone.capabilities == [DroneCapability.RGB_CAMERA]


class TestAssignability:
    @pytest.mark.parametrize(
        "status,expected",
        [
            (DroneStatus.AVAILABLE, True),
            (DroneStatus.CHARGING, True),
            (DroneStatus.ACTIVE, False),
            (DroneStatus.RETURNING, False),
            (DroneStatus.MAINTENANCE_REQUIRED, False),
        ],
    )
    def test_status_drives_assignability(self, status: DroneStatus, expected: bool) -> None:
        assert _drone(status=status).is_assignable is expected

    def test_flat_battery_is_never_assignable(self) -> None:
        assert not _drone(battery=0.0).is_assignable


class TestBatteryFeasibility:
    """The calculation the whole recovery design rests on."""

    def test_reachable_trip_reports_arrival_margin(self) -> None:
        drone = _drone(battery=80.0)
        estimate = drone.can_reach(_site(), percent_per_km=4.0, reserve=15.0)

        assert estimate.feasible
        assert estimate.battery_on_arrival == pytest.approx(
            80.0 - estimate.battery_required
        )
        assert estimate.battery_on_arrival > estimate.reserve_required

    def test_reserve_is_what_makes_a_marginal_trip_infeasible(self) -> None:
        """Same trip, same battery — only the reserve changes the verdict.

        This is the test that pins down why AeroMind does not use a flat
        'battery < 20%' rule: feasibility is a function of distance, cost and
        reserve, not of battery alone.
        """
        drone = _drone(battery=18.0)
        site = _site(coordinates=Coordinates(latitude=17.46, longitude=78.385))

        generous = drone.can_reach(site, percent_per_km=4.0, reserve=2.0)
        strict = drone.can_reach(site, percent_per_km=4.0, reserve=15.0)

        assert generous.feasible
        assert not strict.feasible
        assert generous.battery_required == pytest.approx(strict.battery_required)

    def test_approach_cost_is_charged_on_top_of_travel(self) -> None:
        drone = _drone(battery=60.0)
        cheap = _site(approach_battery_cost=0.0)
        expensive = _site(approach_battery_cost=6.0)

        delta = (
            drone.can_reach(expensive, percent_per_km=4.0, reserve=15.0).battery_required
            - drone.can_reach(cheap, percent_per_km=4.0, reserve=15.0).battery_required
        )
        assert delta == pytest.approx(6.0)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"operational_status": SiteOperationalStatus.OFFLINE},
            {"operational_status": SiteOperationalStatus.OCCUPIED},
            {"safety_status": SiteSafetyStatus.RESTRICTED},
            {"safety_status": SiteSafetyStatus.UNSAFE},
        ],
    )
    def test_unusable_sites_are_infeasible_whatever_the_battery(self, overrides: dict) -> None:
        drone = _drone(battery=100.0)
        estimate = drone.can_reach(_site(**overrides), percent_per_km=4.0, reserve=15.0)

        assert not estimate.feasible
        assert "not usable" in estimate.reason

    def test_reason_is_human_readable_on_failure(self) -> None:
        drone = _drone(battery=5.0)
        estimate = drone.can_reach(_site(), percent_per_km=4.0, reserve=15.0)

        assert not estimate.feasible
        assert "short by" in estimate.reason


class TestMission:
    def test_remaining_work_tracks_progress(self) -> None:
        mission = Mission(
            id="M9",
            name="test",
            target=DOCK,
            progress=35.0,
            estimated_duration_minutes=60.0,
        )
        assert mission.remaining_work == pytest.approx(65.0)
        assert mission.remaining_minutes == pytest.approx(39.0)

    def test_priority_defaults_to_normal(self) -> None:
        assert Mission(id="M9", name="test", target=DOCK).priority is MissionPriority.NORMAL

    def test_progress_cannot_exceed_one_hundred(self) -> None:
        with pytest.raises(ValidationError):
            Mission(id="M9", name="test", target=DOCK, progress=120.0)
