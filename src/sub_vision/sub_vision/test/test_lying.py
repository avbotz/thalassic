"""What lies below the camera and is not seen whole."""

import numpy as np
import pytest
from bench import GAME, SIZE, around, looking, pixels

from sub_vision.detection import Detection, View
from sub_vision.frame import Frame
from sub_vision.lying import Crates, Paths
from sub_vision.pose import rot_z

FLOOR = -2.15
MARKER = np.array([3.0, 0.5, FLOOR + 0.463, 0.3])
LENGTH, WIDTH = GAME.props["path"]["length"], GAME.props["path"]["width"]


def test_a_corner_that_is_not_in_the_image_says_nothing_of_where_it_is():
    """A network, unlike marker.py, may put it at the image's border wherever it is beyond: here at
    the corner of the image, for both corners of the far end."""
    paths = Paths(GAME)

    def ahead(stamp: float, x: float, y: float) -> tuple[Frame, int]:
        """From the front, with the marker lying across the way."""
        seen_from = looking("front", stamp, MARKER[:3] - (x, -y, -1.0))
        corners = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)]) * (LENGTH / 2, WIDTH / 2)
        there = np.c_[corners, np.zeros(4)] @ rot_z(MARKER[3] + 1.0).T + MARKER[:3]
        found = pixels(there, seen_from)
        inside = ((found > 0) & (found < SIZE["front"])).all(axis=1)
        found = np.clip(found, 0, SIZE["front"])
        scored = np.c_[found, np.where(inside, 0.9, 0.05)]
        found = Detection("path", 0.8, around(found), scored)
        return Frame(seen_from, [found], period=0.2, floor=FLOOR), int(inside.sum())

    for i in range(10):
        paths.process(ahead(0.2 * i, 3.6 - 0.02 * i, 0.0)[0])
    [track] = paths.tracks
    before, cut = track.mean.copy(), 0
    for i in range(6):
        frame, inside = ahead(4.0 + 0.2 * i, 2.45, 1.45 + 0.02 * i)
        cut += inside == 2
        paths.process(frame)
        assert np.hypot(*(track.mean - before)[:2]) < 0.06
    assert cut == 6 and track.times_seen == 16


CRATE = np.array([2.0, 0.0, FLOOR + 0.03])


def behind_its_wall(v: View, picture: float, rim: float) -> Detection:
    """A picture that fills the bottom of a crate, as far as the rim lets the camera see it."""
    bins = GAME.props["bins"]
    below, above = CRATE[2] + picture - v.position[2], CRATE[2] + rim - v.position[2]
    half = bins["image"] * 0.71 / 2.0
    low, high = CRATE[:2] - v.position[:2] - half, CRATE[:2] - v.position[:2] + half
    # What is seen through the rim, where the bottom is
    middle, opening = CRATE[:2] - v.position[:2], bins["opening"] / 2.0
    low = np.maximum(low, (middle - opening) * below / above)
    high = np.minimum(high, (middle + opening) * below / above)
    corners = np.array([(x, y, below) for x in (low[0], high[0]) for y in (low[1], high[1])])
    return Detection("fire", 0.8, around(pixels(corners + v.position, v)))


def test_a_crates_wall_does_not_seem_to_raise_the_pictures():
    """It hides more of the near side the farther aside the camera is, and what is left moves as if
    it were nearer. How high a picture is tells which crate it is in."""
    higher = []
    for crate in GAME.crates:
        for beside in (0.1, 0.3):
            crates = Crates(GAME)
            for i in range(14):
                above = looking("down", 0.25 * i, (1.35 + 0.1 * i, beside, -0.7))
                found = behind_its_wall(above, crate.picture, crate.rim)
                crates.process(Frame(above, [found], period=0.25, floor=FLOOR))
            [track] = crates.tracks
            off = track.mean[:3] - CRATE - (0, 0, crate.picture)
            assert np.hypot(*off[:2]) < 0.03
            assert abs(off[2]) < 2.0 * np.sqrt(track.covariance()[2, 2])
            higher.append(off[2])
    assert abs(np.mean(higher)) < 0.02


def picture(v: View, aside=0.0, size=1.0) -> Detection:
    """A crate's whole picture, ``aside`` [m] of its place and so many times as large."""
    half = 0.71 / 2.0 * GAME.props["bins"]["image"] * size
    middle = CRATE + np.array([0.0, aside, GAME.crates[0].picture])
    ends = np.array([(-half, -half, 0.0), (half, half, 0.0)]) + middle
    return Detection("fire", 0.8, around(pixels(ends, v)))


def over_the_crate(stamp: float, beside: float, high: float) -> View:
    return looking("down", stamp, CRATE + np.array([0.0, beside, GAME.crates[0].picture + high]))


@pytest.mark.parametrize("size", [0.2, 0.5, 1.0, 2.0, 4.0])
def test_what_is_not_as_large_as_it_should_be_is_something_else(size):
    """How far away a picture is its height tells: a box of 30 pixels in the middle of the image
    would be one on the pool's floor, metres below the floor."""
    crates, above = Crates(GAME), over_the_crate(0.0, 0.0, 0.8)
    crates.process(Frame(above, [picture(above, size=size)], floor=FLOOR))
    assert len(crates.tracks) == (0.3 < size < 3.0)
    crates = Crates(GAME)
    for i in range(6):
        above = over_the_crate(0.25 * i, 0.05 * i, 0.8)
        crates.process(Frame(above, [picture(above)], period=0.25, floor=FLOOR))
    [track] = crates.tracks
    above = over_the_crate(2.0, 0.1, 0.8)
    crates.process(Frame(above, [picture(above, size=size)], floor=FLOOR))
    assert track.times_seen == (7 if 0.3 < size < 3.0 else 6)


def test_no_single_sighting_settles_where_a_prop_is():
    """One in ten may be of something else. Odometry had drifted, and from close by a false picture was
    the first one: the real ones after it did not fit any more."""
    crates = Crates(GAME)

    def look(stamp: float, high: float, aside: float) -> float:
        above = over_the_crate(stamp, 0.0, high)
        crates.process(Frame(above, [picture(above, aside)], period=0.2, floor=FLOOR))
        return float(np.sqrt(track.covariance()[1, 1]))

    for i in range(8):
        above = over_the_crate(0.25 * i, 0.05 * i, 0.9)
        crates.process(Frame(above, [picture(above)], period=0.25, floor=FLOOR))
        [track] = crates.tracks
    settled = np.sqrt(track.covariance()[1, 1])
    track.estimates[0].covariance += np.diag([0.3**2, 0.3**2, 0.0, 0.0])
    assert look(3.0, 0.7, 0.25) > 2.0 * settled
    assert abs(track.mean[1] - 0.25) < 0.05
    for i in range(3):
        sigma = look(3.2 + 0.2 * i, 0.7, 0.0)
    assert track.times_seen == 12 and abs(track.mean[1] - CRATE[1]) < 0.05
    assert sigma < 2.0 * settled
