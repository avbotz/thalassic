"""Rows made of poles that stand where they should, or not quite."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from bench import GAME

from sub_vision.drift import Moment
from sub_vision.pose import rot_z, wrap
from sub_vision.slalom import SURE, red_ones, row

SPACING = GAME.props["slalom"]["spacing"]
ROW = np.array([4.0, 1.0, 0.3])  # x, y, yaw


def pole(across, ahead=0.0, sigma=0.03, at=ROW, red=0.0):
    """A track of a pole ``across`` [m] to the left of the red one and ``ahead`` of the row, with
    ``red`` more votes for that than for white."""
    x, y = rot_z(at[2])[:2, :2] @ (ahead, across) + at[:2]
    return SimpleNamespace(
        id=object(),
        mean=np.array([x, y, -1.2, 0.0]),
        moment=Moment(0.0, 0.0, 0.0),
        covariance=lambda _: np.eye(4) * sigma**2,
        votes=Counter({"red_pole": max(0.0, red), "white_pole": max(0.0, -red)}),
    )


def check(found, within=1e-6):
    np.testing.assert_allclose(found.pose[:2], ROW[:2], atol=within)
    assert abs(wrap(found.pose[3] - ROW[2])) < within


@pytest.mark.parametrize("sides", [(1,), (-1,), (1, -1)], ids=["left", "right", "both"])
def test_white_poles_turn_the_row(sides):
    found = row(pole(0.0), [pole(s * SPACING) for s in sides], (ROW[2], 0.5), SPACING)
    assert found.whites == len(sides)
    check(found)
    assert found.fix.covariance[3, 3] < 0.05**2
    # Expected otherwise it is still where the poles say, but for what the expectation weighs
    check(row(pole(0.0), [pole(s * SPACING) for s in sides], (ROW[2] + 0.4, 0.5), SPACING), 0.01)


def test_a_row_without_white_poles_is_as_expected():
    found = row(pole(0.0), [], (0.5, 0.4), SPACING)
    assert found.whites == 0
    np.testing.assert_allclose(found.pose, [*ROW[:2], -1.2, 0.5])
    assert found.fix.covariance[3, 3] == pytest.approx(0.4**2)


@pytest.mark.parametrize("stagger", [-1.4, -1.0, -0.6, -0.3, 0.3, 0.6, 1.0, 1.4])
def test_the_next_rows_poles_are_not_this_ones(stagger):
    """2 m on and up to 1.4 m to the side, as measured in 2026."""
    red, left = pole(0.0), pole(SPACING)
    following = [pole(stagger + s * SPACING, ahead=2.0) for s in (1, 0, -1)]
    found = row(red, [left, *following], (ROW[2], 0.5), SPACING)
    assert found.whites == 1
    check(found)


def test_a_white_pole_seen_long_after_the_red_one_may_be_another():
    """Odometry may have drifted from one to the next by then, and the row is no surer for it."""
    for later, whites in ((20.0, 1), (900.0, 0)):
        red, white = pole(0.0), pole(SPACING)
        white.moment = Moment(later, 0.0, 0.0)
        found = row(red, [white], (ROW[2], 0.5), SPACING)
        assert found.whites == whites
        assert found.fix.moment is (white.moment if whites else red.moment)


def test_the_covariance_is_the_scatter():
    """All three are as far off, and in the same direction, as they are if the focal length is."""
    rng, poses = np.random.default_rng(0), []
    for _ in range(300):
        poles, off = [pole(y) for y in (0.0, SPACING, -SPACING)], rng.normal(size=2) * 0.03
        for p in poles:
            p.mean[:2] += off
        for white in poles[1:]:
            white.mean[:2] += rng.normal(size=2) * 0.05  # how well a row keeps its spacing
        found = row(poles[0], poles[1:], (ROW[2], 1.0), SPACING)
        poses.append(found.pose[[0, 1, 3]])
    claimed = np.sqrt(np.diag(found.fix.covariance))[[0, 1, 3]]
    np.testing.assert_allclose(np.std(poses, axis=0), claimed, rtol=0.15)


def test_the_middle_one_of_three_is_red_whatever_they_are_called():
    """And the next row's do not count as this one's."""
    called = [pole(0.0, red=-3.0), pole(SPACING, red=9.0), pole(-SPACING, red=2.0)]
    following = [
        pole(1.0 + s * SPACING, ahead=2.0, red=r) for s, r in ((1, 7.0), (0, 1.0), (-1, 0))
    ]
    assert red_ones(called + following, ROW[2] + 0.5, SPACING) == [called[0], following[1]]


@pytest.mark.parametrize("beside", [None, -5.0, 0.0, 3.0])
def test_a_pole_is_only_red_once_it_was_called_so_for_long(beside):
    """A network may take a white one for red for two seconds: that is eight votes at the most."""
    needed = SURE + max(0.0, beside or 0.0)
    for votes, red in ((needed - 0.5, False), (needed + 0.5, True)):
        one = pole(0.0, red=votes)
        others = [] if beside is None else [pole(SPACING, red=beside)]
        assert (one in red_ones([one, *others], ROW[2], SPACING)) == red
    # But it is not given up as soon as that wavers
    assert red_ones([pole_ := pole(0.0, red=3.0)], ROW[2], SPACING, {pole_.id}) == [pole_]


def test_three_poles_that_are_not_in_line_are_no_row():
    """From afar the next row's white pole seemed to stand a spacing from this one's, and made a red
    one of that."""
    red, white = pole(0.0, red=8.0), pole(-SPACING, red=-9.0)
    next_rows = pole(-SPACING - 1.3, ahead=1.2, red=-3.0)
    assert red_ones([red, white, next_rows], ROW[2], SPACING) == [red]


def test_the_middle_one_is_not_red_if_everything_else_says_so():
    called = [pole(0.0, red=-9.0), pole(SPACING, red=8.0), pole(-SPACING, red=-2.0)]
    assert red_ones(called, ROW[2], SPACING) == [called[1]]


def test_two_reds_never_stand_side_by_side():
    four = [pole(i * SPACING, red=2.0 - i) for i in range(4)]
    [red] = red_ones(four, ROW[2], SPACING)
    assert red is four[1]


def test_a_row_says_that_its_red_pole_may_be_a_white_one():
    """Then it stands a spacing to the side. Lined up on that the vehicle runs into a pole."""

    def aside(found) -> float:
        across = rot_z(found.pose[3])[:2, 1]
        return np.sqrt(across @ found.fix.covariance[:2, :2] @ across)

    way = ROW[2], 0.5
    alone = [aside(row(pole(0.0, red=votes), [], way, SPACING)) for votes in (6.0, 12.0, 40.0)]
    assert alone[0] > 0.4 > 0.2 > alone[1] > 0.1 > 0.05 > alone[2]
    both = [pole(SPACING), pole(-SPACING)]
    assert aside(row(pole(0.0, red=0.0), both, way, SPACING)) < 0.05
