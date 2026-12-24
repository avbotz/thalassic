"""How far off sub_vision takes the vehicle's sensors to be, beside how far off they are in the
simulator's pool: what it says of how well a prop's place is known is right for these."""

import math

import pytest

pytest.importorskip("jinja2")

from sub_sim.conditions import Conditions
from sub_vision import drift, perception


def test_the_pool_is_off_by_what_sub_vision_allows_for():
    """Once they were measured on the vehicle, both are to be changed."""
    pool = Conditions.load("pool")
    assert drift.GYRO_SCALE == pytest.approx(pool.gyro.scale)
    assert math.degrees(drift.GYRO_DRIFT) * 60.0 == pytest.approx(pool.gyro.drift)
    assert drift.WAY_SCALE == pytest.approx(pool.dvl.scale)
    assert math.degrees(drift.WAY_TURN) == pytest.approx(pool.dvl.turn)
    assert math.degrees(perception.MOUNT) * math.sqrt(3.0) == pytest.approx(pool.cameras.turn)
