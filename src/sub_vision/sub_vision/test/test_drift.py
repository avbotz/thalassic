"""What odometry's errors do to a prop that was seen, against dead reckoning that makes them."""

from itertools import pairwise

import numpy as np
import pytest

from sub_vision import drift
from sub_vision.drift import Fix, Moment
from sub_vision.pose import relative, rot_z, wrap

ERRORS = "GYRO_SCALE", "GYRO_DRIFT", "WAY_SCALE", "WAY_TURN"
PROP = np.array([6.0, -4.0, -1.2, 0.4])
LEVEL = [0, 1, 3]
EVERY = 0.5  # [s] a place on the way


def way(seconds=300) -> np.ndarray:
    """x, y and yaw: ahead at 0.4 m/s with slow turns, and now and then a spin on the spot."""
    spins = np.arange(int(seconds / EVERY)) % 160 > 135
    rate = np.where(spins, 1.0, 0.15 * np.sin(0.1 * np.arange(len(spins))))
    yaw = np.cumsum(rate) * EVERY
    steps = 0.4 * EVERY * np.where(spins, 0.0, 1.0)[:, None] * np.c_[np.cos(yaw), np.sin(yaw)]
    return np.c_[np.cumsum(steps, axis=0), yaw]


def reckoned(true: np.ndarray, **errors: float) -> np.ndarray:
    """The way as odometry has it that is off by these ERRORS."""
    scale, rate, along, across = (errors.get(name, 0.0) for name in ERRORS)
    off = scale * (true[:, 2] - true[0, 2]) + rate * EVERY * np.arange(len(true))
    places = [true[0, :2]]
    for i, step in enumerate(np.diff(true[:, :2], axis=0)):
        turn = rot_z((off[i] + off[i + 1]) / 2.0 + across)[:2, :2]
        places.append(places[-1] + (1.0 + along) * turn @ step)
    return np.c_[places, true[:, 2] + off]


def moments(way: np.ndarray) -> list[Moment]:
    found = [Moment(100.0, *way[0, :2])]
    for before, (x, y, yaw) in pairwise(way):
        found.append(found[-1].then(found[-1].stamp + EVERY, x, y, yaw - before[2]))
    return found


def seen(true: np.ndarray, believed: np.ndarray, i: int) -> np.ndarray:
    """Where PROP is in odom by a look from the i-th place."""
    turned = believed[i, 2] - true[i, 2]
    at = rot_z(turned)[:2, :2] @ (PROP[:2] - true[i, :2]) + believed[i, :2]
    return np.array([*at, PROP[2], wrap(PROP[3] + turned)])


def without(monkeypatch, *errors) -> None:
    monkeypatch.setattr(drift, "WANDER", np.zeros(4))
    for name in errors:
        monkeypatch.setattr(drift, name, 0.0)


@pytest.mark.parametrize("error", ERRORS)
@pytest.mark.parametrize("since", [0, 250, 450])
def test_an_error_moves_a_prop_by_what_is_said(monkeypatch, error, since):
    """Its limit is the root of three sigmas."""
    without(monkeypatch, *(name for name in ERRORS if name != error))
    true = way()
    believed = reckoned(true, **{error: getattr(drift, error)})
    first, last = (seen(true, believed, i) for i in (since, -1))
    off, on_the_way = (last - first)[LEVEL], moments(believed)
    assert np.hypot(*off[:2]) > 0.02
    said = 3.0 * on_the_way[-1].drift(on_the_way[since], first)[np.ix_(LEVEL, LEVEL)]
    np.testing.assert_allclose(said, np.outer(off, off), atol=0.12 * off @ off)


def test_only_a_share_of_the_net_turn_counts(monkeypatch):
    """Turned there and back a gyro's scale has cancelled out."""
    without(monkeypatch, "GYRO_DRIFT")
    start = Moment(0.0, 0.0, 0.0)
    there = start.then(10.0, 0.0, 0.0, 6.0)
    assert there.drift(start, PROP)[0, 0] > 0.0
    assert not there.then(20.0, 0.0, 0.0, -6.0).drift(start, PROP).any()


def test_while_the_dvl_is_silent_the_way_is_a_guess():
    before, prop = Moment(0.0, 0.0, 0.0), np.zeros(4)
    measured, guessed = (before.then(3.0, 1.0, 0.0, 0.0, seconds) for seconds in (0.0, 1.5))
    more = guessed.drift(before, prop) - measured.drift(before, prop)
    np.testing.assert_allclose(np.sqrt(np.diag(more)), [0.25, 0.25, 0.0, 0.0], atol=0.02)
    # But not to what is seen after it
    after = [moment.then(9.0, 2.0, 0.0).drift(moment, prop) for moment in (measured, guessed)]
    np.testing.assert_allclose(*after)


def test_it_is_the_same_in_another_frame():
    """As when the pose is re-zeroed during a run."""
    then, now = (moments(way())[i] for i in (100, -1))
    now = now.then(now.stamp + 2.0, now.x, now.y, 0.0, 2.0)
    origin, turn = (3.0, -2.0, 0.7), np.eye(4)
    turn[:3, :3] = rot_z(-0.7)
    there = now.rebased(origin).drift(then.rebased(origin), relative(PROP, origin))
    np.testing.assert_allclose(there, turn @ now.drift(then, PROP) @ turn.T, atol=1e-9)


@pytest.mark.parametrize("gate_seen, prop_seen", [(50, 120), (400, 120)])
def test_from_the_gate_only_the_drift_between_the_two_counts(gate_seen, prop_seen):
    """What a run's course map is made of: however long ago both were seen."""
    path, rng = moments(way()), np.random.default_rng(0)
    there = np.array([4.0, 1.0, -0.3, 0.8])
    gate = Fix(there, np.diag([0.02, 0.01, 0.01, 0.03]) ** 2, path[gate_seen])
    prop = Fix(PROP, np.diag([0.05, 0.03, 0.02, 0.04]) ** 2, path[prop_seen])
    pose, covariance = prop.seen_from(gate)
    np.testing.assert_allclose(pose, relative(PROP, gate.pose[LEVEL]))
    # Against what they may be off by, the one seen first by the drift as well
    earlier, later = sorted((gate, prop), key=lambda fix: fix.moment.stamp)
    drifted = {id(earlier): later.moment.drift(earlier.moment, earlier.pose), id(later): 0.0}
    draws = [
        rng.multivariate_normal(fix.pose, fix.covariance + drifted[id(fix)], 20000)
        for fix in (prop, gate)
    ]
    off = np.array([relative(p, g[LEVEL]) for p, g in zip(*draws, strict=True)]) - pose
    np.testing.assert_allclose(covariance, np.cov(off.T), atol=0.06 * covariance.max())
