import math

import pytest

from sub_description.floor import FEWEST, MOST, STEP, Floor


def go(floor: Floor, start: float, steps: int, altitude: float, step: float = 1.2 * STEP) -> float:
    """That many altitudes from 1 m deep, one every ``step``. Returns where the vehicle is then."""
    for i in range(steps):
        floor.measure((start + step * i, 0.0, -1.0), 1.0, altitude)
    return start + step * steps


def test_the_floor_is_known_once_the_vehicle_went_a_way():
    floor = Floor()
    go(floor, 0.0, 1000, 1.15, step=0.0)  # in one place it may be over anything
    assert floor.z is None
    go(floor, STEP, FEWEST - 2, 1.15)
    assert floor.z is None
    go(floor, 100.0, 1, 1.15)
    assert floor.z == pytest.approx(-2.15)


def test_minutes_over_the_table_are_not_the_floor():
    """2 minutes at 10 Hz, after 5 m of floor. By time that is all there is, and it was the floor."""
    floor = Floor()
    x = go(floor, 0.0, round(5.0 / (1.2 * STEP)), 1.15)
    for i in range(1200):  # holding its place to 3 cm
        floor.measure((x + 0.03 * math.sin(0.1 * i), 0.0, -1.0), 1.0, 0.4)
    assert floor.z == pytest.approx(-2.15)


def test_echoes_from_too_deep_are_not_the_floor():
    floor = Floor()
    x = go(floor, 0.0, 50, 1.15)
    go(floor, x, 5, 9.0)
    assert floor.z == pytest.approx(-2.15)


def test_banked_the_floor_is_farther_along_the_dvls_axis():
    floor = Floor()
    for i in range(FEWEST):  # which points up or down
        floor.measure((i, 0.0, -1.0), (-1) ** i * math.cos(0.3), 1.15 / math.cos(0.3))
    assert floor.z == pytest.approx(-2.15)


def test_it_follows_a_pool_that_gets_shallower():
    floor = Floor()
    x = go(floor, 0.0, MOST, 1.15)
    go(floor, x, MOST, 0.85)
    assert floor.z == pytest.approx(-1.85)
