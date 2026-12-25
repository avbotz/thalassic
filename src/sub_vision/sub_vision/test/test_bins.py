"""The four crates, placed by the pictures seen in them: they stand nearly in a square."""

import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from bench import GAME

from sub_vision.bins import Bins
from sub_vision.pose import rot_z

FLOOR = (-2.1, 0.04)
PIPELINE = np.array([5.0, 2.0, FLOOR[0], 0.7])
OTHER = {"fire": "blood", "blood": "fire"}


def picture(i, votes=12.0, seen=20, off=(0.0, 0.0, 0.0), called=None, sigma=(0.02, 0.05)):
    """A track of the picture in crate ``i``."""
    crate = GAME.crates[i]
    at = rot_z(PIPELINE[3]) @ (*crate.at, crate.picture) + PIPELINE[:3] + off
    return SimpleNamespace(
        id=100 + i,
        mean=np.array([*at, 0.0]),
        covariance=lambda _: np.diag([sigma[0] ** 2, sigma[0] ** 2, sigma[1] ** 2, 0.1]),
        times_seen=seen,
        votes=Counter({called or crate.art: votes}),
        settled=None,
        confirmed=False,
    )


@pytest.fixture
def bins():
    return Bins(GAME.crates, iter(range(1, 100)))


def off(placed) -> float:
    """The farthest that a rim is from its crate's."""
    return max(
        np.linalg.norm(rot_z(PIPELINE[3]) @ (*p.crate.at, p.crate.rim) + PIPELINE[:3] - p.pose[:3])
        for p in placed
    )


@pytest.mark.parametrize("some", [(0, 1, 2, 3), (0, 1, 2), (1, 2, 3), (0, 1)])
def test_two_pictures_at_other_heights_place_all_four(bins, some):
    placed, _ = bins.place([picture(i) for i in some], FLOOR)
    assert len(placed) == 4 and off(placed) < 0.03
    assert [p.track is not None for p in placed] == [i in some for i in range(4)]
    for p in placed:
        assert np.linalg.eigvalsh(p.covariance).min() >= 0.0


@pytest.mark.parametrize("some", [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
def test_the_maps_yaw_tells_two_crates_apart_whose_heights_nobody_knows(bins, some):
    """From one place their heights are a guess, and two crates are two or four ways round."""
    seen = [picture(i, 6.0, 6, sigma=(0.03, 0.2)) for i in some]
    assert not bins.place(seen, FLOOR)[0]
    # Nor does the line on which they lie tell, if the map does not know its ends apart
    assert not bins.place(seen, FLOOR, yaw=(PIPELINE[3], 0.2, math.pi))[0]
    for wrong in (-0.3, 0.3):
        placed, _ = bins.place(seen, FLOOR, yaw=(PIPELINE[3] + wrong, 0.2, math.tau))
        assert len(placed) == 4 and off(placed) < 0.12
    # A map that has them the other way round is overruled once their heights are known
    seen = [picture(i) for i in (0, 1, 2, 3)]
    placed, _ = bins.place(seen, FLOOR, yaw=(PIPELINE[3] + math.pi, 0.2, math.tau))
    assert len(placed) == 4 and off(placed) < 0.03


def test_a_new_picture_that_is_off_does_not_turn_the_others(bins):
    """A quarter turn on, crates are again where the pictures are, but every one shows the other."""
    seen = [picture(i) for i in (0, 2, 3)]
    assert off(bins.place(seen, FLOOR)[0]) < 0.03
    placed, _ = bins.place([*seen, picture(1, 2.0, 2, (0.08, 0.09, -0.12))], FLOOR)
    assert len(placed) == 4 and off(placed) < 0.03


@pytest.mark.parametrize("votes", [4.0, 8.0])
def test_how_far_apart_they_are_finds_out_a_misread_picture(bins, votes):
    """The two that show the same are the farthest from each other."""
    misread = picture(2, votes, 8, called="fire")
    placed, shown = bins.place([*(picture(i) for i in (0, 1, 3)), misread], FLOOR)
    assert GAME.crates[2].art == shown[misread.id] == "blood"
    assert len(placed) == 4 and off(placed) < 0.03
    # Of two alone it does not say which, and then neither is named
    alone = Bins(GAME.crates, iter(range(1, 100)))
    placed, shown = alone.place([picture(0, 5.0), picture(2, 5.0, called="fire")], FLOOR)
    assert not placed and set(shown.values()) == {None}


def test_a_picture_that_belongs_to_no_crate_is_left_out(bins):
    ghost = picture(0, off=(0.5, 0.35, 0.0), seen=6)
    ghost.id = 7
    placed, _ = bins.place([*(picture(i) for i in range(4)), ghost], FLOOR)
    assert len(placed) == 4 and off(placed) < 0.03
    assert ghost not in [p.track for p in placed]


def test_four_that_were_seen_a_few_times_each_place_each_other(bins):
    """Two of them were taken to be false, each being cheap to leave out, and none was placed."""
    seen = [
        picture(0, 7.0, 12, (0.01, 0.01, 0.07), sigma=(0.025, 0.05)),
        picture(1, 2.5, 4, (-0.04, -0.06, -0.07), sigma=(0.05, 0.09)),
        picture(2, 2.0, 3, (0.0, -0.05, 0.15), sigma=(0.025, 0.11)),
        picture(3, 3.5, 5, (0.01, 0.0, 0.07), sigma=(0.015, 0.04)),
    ]
    placed, _ = bins.place(seen, FLOOR)
    assert len(placed) == 4 and off(placed) < 0.12


@pytest.mark.parametrize("pushed", range(4))
def test_a_crate_that_was_pushed_aside_is_where_its_picture_is(bins, pushed):
    """A vehicle ran into it: a marker has to go where it is, not where it should be."""
    aside = np.array([0.2, -0.15, 0.0])
    seen = [picture(i, off=aside * (i == pushed)) for i in range(4)]
    seen[pushed].confirmed = True
    placed, _ = bins.place(seen, FLOOR)
    assert [p.track for p in placed] == seen
    for i, p in enumerate(placed):
        np.testing.assert_allclose(p.pose[:2], seen[i].mean[:2])
        assert abs(p.pose[2] - (PIPELINE[2] + p.crate.rim)) < 0.05
    # It keeps its role too, but a picture that was always called otherwise is not that crate's
    seen[pushed].votes = Counter({OTHER[GAME.crates[pushed].art]: 12.0})
    assert [p.track for p in bins.place(seen, FLOOR)[0]] == seen
    seen[pushed].settled = None
    placed, _ = Bins(GAME.crates, iter(range(1, 100))).place(seen, FLOOR)
    assert placed[pushed].track is None


@pytest.mark.parametrize("reset", [False, True])
def test_the_crates_stay_though_a_picture_strays(bins, reset):
    """Its track has taken in something else, half a metre on, and a new one begins where the crate
    is. With two pictures there is then another way to place them that is as good."""
    seen = [picture(i, 6.0, 9, sigma=(0.03, 0.2)) for i in (0, 1)]
    yaw = PIPELINE[3], 0.2, math.tau
    assert off(bins.place(seen, FLOOR, yaw=yaw)[0]) < 0.12
    if reset:  # and back, as if odom had been elsewhere in between
        bins.rebase((1.0, -2.0, 0.5))
        x, y = -(rot_z(-0.5)[:2, :2] @ (1.0, -2.0))
        bins.rebase((x, y, -0.5))
    strayed, again = seen[1], picture(1, 6.0, 9, sigma=(0.03, 0.2))
    strayed.mean = strayed.mean + np.array([0.3, -0.4, 0.0, 0.0])
    again.id = 200
    placed, _ = bins.place([seen[0], strayed, again], FLOOR, yaw=(PIPELINE[3], 3.0, math.tau))
    assert len(placed) == 4 and off(placed) < 0.12


def test_nothing_is_placed_by_a_glance(bins):
    placed, _ = bins.place([picture(0, 1.0, 2), picture(1, 1.0, 2)], FLOOR)
    assert not placed


def test_a_crate_keeps_its_role_whatever_is_called_later(bins):
    seen = [picture(i) for i in range(4)]
    bins.place(seen, FLOOR)
    for track in seen:
        track.votes = Counter({OTHER[track.settled]: 50.0})
    placed, _ = bins.place(seen, FLOOR)
    assert off(placed) < 0.03
    assert abs(math.remainder(placed[0].pose[3] - PIPELINE[3], math.tau)) < 0.05
