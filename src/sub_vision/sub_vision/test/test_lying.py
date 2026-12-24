"""What lies below the camera and is not seen whole: a path marker from close above, where the image
cuts its ends, and the picture in a crate, behind its wall."""

import numpy as np
import pytest
from bench import FOCAL, GAME, MATRIX, SIZE

from sub_vision.detection import Detection, View
from sub_vision.frame import Frame
from sub_vision.lying import Crates, Paths
from sub_vision.pose import rot_z, wrap

FLOOR = -2.15
MARKER = np.array([3.0, 0.5, FLOOR + 0.463, 0.3])
LENGTH, WIDTH = GAME.props["path"]["length"], GAME.props["path"]["width"]
DOWN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # up in the image is ahead


def view(stamp, u, v, height, yaw=0.0) -> View:
    """From ``u``, ``v`` in the marker's frame, ``height`` above it and turned by ``yaw``."""
    at = MARKER[:3] + rot_z(MARKER[3]) @ (u, v, height)
    turn = rot_z(MARKER[3] + yaw) @ DOWN
    return View("down", stamp, turn, at, MATRIX["down"], np.zeros(5), SIZE["down"])


def seen(v: View, rng) -> Detection:
    """As marker.py has it: where the image cuts the marker it has a corner that scores nothing."""
    corners = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)]) * (LENGTH / 2, WIDTH / 2)
    there = np.c_[corners, np.zeros(4)] @ rot_z(MARKER[3]).T + MARKER[:3]
    ahead = (there - v.position) @ v.rotation
    pixels = ahead[:, :2] / ahead[:, 2:] * FOCAL["down"] + np.array(SIZE["down"]) / 2
    scores = np.ones(4)
    k = int(np.ptp(pixels[:, 1]) > np.ptp(pixels[:, 0]))  # the way it runs in the image
    whole = pixels.copy()
    for end, other in ((0, 3), (1, 2), (2, 1), (3, 0)):
        a, b = whole[end], whole[other]
        if not 1.0 < a[k] < SIZE["down"][k] - 1.0:
            border = 1.0 if a[k] < 1.0 else SIZE["down"][k] - 1.0
            pixels[end] = a + (b - a) * (border - a[k]) / (b[k] - a[k])
            scores[end] = 0.0
    pixels += rng.normal(0, 1.5, (4, 2))
    box = np.array([*pixels.min(axis=0), *pixels.max(axis=0)])
    return Detection("path", 0.8, box, np.c_[pixels, scores])


@pytest.mark.parametrize("yaw", [0.0, -0.25, np.pi / 2])
def test_a_marker_cut_at_both_ends_still_tells_where_it_is_across(yaw):
    paths, rng = Paths(GAME), np.random.default_rng(0)
    for i in range(12):
        above = view(0.2 * i, -0.2 + 0.03 * i, 0.05, 1.25, yaw)
        paths.process(Frame(above, [seen(above, rng)], period=0.2, floor=FLOOR))
    [track] = paths.tracks
    assert track.confirmed
    # Odometry drifted meanwhile
    best, away = track.estimates[0], rot_z(MARKER[3])[:2, :2] @ (0.0, 0.06)
    best.mean[:2] += away
    best.mean[3] = wrap(best.mean[3] + np.radians(4.0))
    best.covariance += np.diag([0.08**2, 0.08**2, 0.0, np.radians(5.0) ** 2])

    def spread() -> np.ndarray:
        """Sigmas along the marker and across it."""
        turn = rot_z(MARKER[3])[:2, :2]
        return np.sqrt(np.diag(turn.T @ track.covariance()[:2, :2] @ turn))

    before = spread()
    for i in range(15):
        above = view(3.0 + 0.2 * i, -0.1 + 0.02 * i, 0.05, 0.6, yaw)
        found = seen(above, rng)
        assert not found.keypoints[:, 2].any()
        paths.process(Frame(above, [found], period=0.2, floor=FLOOR))
    across = (rot_z(-MARKER[3]) @ (track.mean - MARKER)[:3])[1]
    assert abs(across) < 0.015 and abs(wrap(track.mean[3] - MARKER[3])) % np.pi < np.radians(1.5)
    # And nothing of where it is along
    assert spread()[1] < 0.035 and spread()[0] > 0.8 * before[0]


def test_a_corner_that_is_not_in_the_image_says_nothing_of_where_it_is():
    """A network, unlike marker.py, may put it at the image's border wherever it is beyond: here at
    the corner of the image, for both corners of the far end."""
    paths = Paths(GAME)

    def ahead(stamp: float, x: float, y: float) -> tuple[Frame, int]:
        """From the front, with the marker lying across the way."""
        at = MARKER[:3] + np.array([-x, y, 1.0])
        turn = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        seen_from = View("front", stamp, turn, at, MATRIX["front"], np.zeros(5), SIZE["front"])
        corners = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)]) * (LENGTH / 2, WIDTH / 2)
        there = np.c_[corners, np.zeros(4)] @ rot_z(MARKER[3] + 1.0).T + MARKER[:3] - at
        rays = there @ turn
        pixels = rays[:, :2] / rays[:, 2:] * FOCAL["front"] + np.array(SIZE["front"]) / 2
        inside = ((pixels > 0) & (pixels < SIZE["front"])).all(axis=1)
        pixels = np.clip(pixels, 0, SIZE["front"])
        box = np.array([*pixels.min(axis=0), *pixels.max(axis=0)])
        found = Detection("path", 0.8, box, np.c_[pixels, np.where(inside, 0.9, 0.05)])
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
    ahead = corners @ v.rotation
    pixels = ahead[:, :2] / ahead[:, 2:] * FOCAL["down"] + np.array(SIZE["down"]) / 2
    return Detection("fire", 0.8, np.array([*pixels.min(axis=0), *pixels.max(axis=0)]))


def test_a_crates_wall_does_not_seem_to_raise_the_pictures():
    """It hides more of the near side the farther aside the camera is, and what is left moves as if
    it were nearer. How high a picture is tells which crate it is in."""
    higher = []
    for crate in GAME.crates:
        for beside in (0.1, 0.3):
            crates = Crates(GAME)
            for i in range(14):
                at = np.array([1.35 + 0.1 * i, beside, -0.7])
                above = View("down", 0.25 * i, DOWN, at, MATRIX["down"], np.zeros(5), SIZE["down"])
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
    ends = np.array([(-half, -half, 0.0), (half, half, 0.0)]) + middle - v.position
    pixels = (ends @ v.rotation)[:, :2] / (ends @ v.rotation)[:, 2:] * FOCAL["down"]
    pixels = np.sort(pixels, axis=0) + np.array(SIZE["down"]) / 2
    return Detection("fire", 0.8, pixels.ravel())


def over_the_crate(stamp: float, beside: float, high: float) -> View:
    at = CRATE + np.array([0.0, beside, GAME.crates[0].picture + high])
    return View("down", stamp, DOWN, at, MATRIX["down"], np.zeros(5), SIZE["down"])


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
