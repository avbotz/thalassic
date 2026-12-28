import math

import pytest

from sub_vision.floor import FEWEST_SAMPLES, LEAST_EXTENT, MIN_SAMPLE_DISTANCE, MOST_SAMPLES, Floor

EACH = 1.2 * MIN_SAMPLE_DISTANCE  # [m]


def go(floor: Floor, start: float, way: float, altitude: float, side: float = 0.0) -> float:
    """``way`` [m] ahead, 1 m deep. Returns where that ends."""
    steps = round(way / EACH)
    for i in range(steps):
        floor.measure((start + EACH * i, side, -1.0), 1.0, altitude)
    return start + EACH * steps


def test_the_floor_is_known_once_the_vehicle_went_a_way():
    floor = Floor()
    for _ in range(1000):
        floor.measure((0.0, 0.0, -1.0), 1.0, 1.15)
    go(floor, EACH, LEAST_EXTENT - EACH, 1.15)
    assert floor.z is None
    go(floor, LEAST_EXTENT, 2.0 * EACH, 1.15)
    assert floor.z == pytest.approx(-2.15)
    few = Floor()
    for i in range(FEWEST_SAMPLES - 1):
        few.measure((5.0 * i, 0.0, -1.0), 1.0, 1.15)
    assert few.z is None


def work(floor: Floor, x: float, seconds: int) -> None:
    for i in range(10 * seconds):
        ahead, aside = 0.8 * math.sin(0.11 * i), 0.8 * math.sin(0.017 * i)
        over = max(abs(ahead), abs(aside)) < 0.33
        floor.measure((x + ahead, aside, -1.0), 1.0, 0.36 if over else 1.15)


def test_minutes_over_the_table_are_not_the_floor():
    floor = Floor()
    x = go(floor, 0.0, 5.0, 1.15)
    for i in range(1200):
        floor.measure((x + 0.03 * math.sin(0.1 * i), 0.0, -1.0), 1.0, 0.36)
        assert floor.z == pytest.approx(-2.15)
    work(floor, x + 1.0, 480)
    assert floor.z == pytest.approx(-2.15)


def test_who_begins_over_the_table_does_not_take_it_for_the_floor():
    floor = Floor()
    for i in range(1200):
        floor.measure((0.3 * math.sin(0.11 * i), 0.3 * math.sin(0.017 * i), -1.0), 1.0, 0.36)
        assert floor.z is None
    go(floor, 0.35, LEAST_EXTENT + 1.0, 1.15)
    assert floor.z == pytest.approx(-2.15)


def test_echoes_from_too_deep_are_not_the_floor():
    floor = Floor()
    x = go(floor, 0.0, 6.0, 1.15)
    go(floor, x, 0.6, 9.0)
    assert floor.z == pytest.approx(-2.15)


def test_banked_the_floor_is_farther_along_the_dvls_axis():
    floor = Floor()
    for i in range(FEWEST_SAMPLES):
        floor.measure((i, 0.0, -1.0), (-1) ** i * math.cos(0.3), 1.15 / math.cos(0.3))
    assert floor.z == pytest.approx(-2.15)


def test_it_follows_a_pool_that_gets_shallower():
    floor = Floor()
    x = go(floor, 0.0, MOST_SAMPLES * EACH, 1.15)
    go(floor, x, MOST_SAMPLES * EACH, 0.85)
    assert floor.z == pytest.approx(-1.85)
