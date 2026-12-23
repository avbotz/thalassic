"""The octagon's hanging pictures, seen from below and from aside, and the middle they hang around."""

from types import SimpleNamespace

import numpy as np
import pytest
from bench import FOCAL, GAME, MATRIX, SIZE, TEMPLATES

from sub_vision.detection import Detection, View
from sub_vision.frame import Frame
from sub_vision.gate import Gates
from sub_vision.octagon import Hangings, fit_octagon
from sub_vision.pose import rot_z

AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
SPEC = GAME.props["octagon"]
RADIUS = SPEC["radius"]
PICTURE = np.array([14.0, 0.0, SPEC["picture"]["z"]])


def look(turned: float, square: bool, towards=0.0, start=9.0) -> tuple[Hangings, list[View]]:
    """Drives 2 m towards the picture, which is ``turned`` from facing the camera."""
    right, up, width, height = (x * SPEC["picture"]["size"] for x in GAME.art["octagon"]["buoy"])
    a = np.arange(16) * np.pi / 8
    y, z = (np.sign(np.cos(a)), np.sign(np.sin(a))) if square else (np.cos(a), np.sin(a))
    outline = np.c_[0.0 * a, y * width / 2 - right, z * height / 2 + up]
    images, views = Hangings(GAME, Gates(GAME, TEMPLATES)), []
    for i in range(20):
        at = np.array([start + 0.1 * i, towards * i / 20.0, -0.95])
        view = View("front", 0.2 * i, AHEAD, at, MATRIX["front"], np.zeros(5), SIZE["front"])
        points = (outline @ rot_z(turned).T + PICTURE - at) @ AHEAD
        pixels = points[:, :2] / points[:, 2:] * FOCAL["front"] + np.array(SIZE["front"]) / 2
        box = np.array([*pixels.min(axis=0), *pixels.max(axis=0)])
        images.process(Frame(view, [Detection("buoy", 0.9, box)], period=0.2))
        views.append(view)
    return images, views


@pytest.mark.parametrize("square", [True, False], ids=["square", "round"])
@pytest.mark.parametrize("turned", [0.0, 0.8, -0.8])
def test_a_picture_turned_aside_is_as_far_away_as_it_is(turned, square):
    """Above the camera a square one's near side reaches higher and its far side lower, and it seemed
    a fifth nearer for being larger."""
    images, _ = look(turned, square)
    [track] = images.tracks
    off, covariance = track.mean[:2] - PICTURE[:2], track.covariance(track.stamp)[:2, :2]
    assert np.hypot(*off) < 0.22 and off @ np.linalg.solve(covariance, off) < 4.0


def middle(turned: float) -> np.ndarray:
    """Of an octagon that a picture turned so hangs from."""
    return PICTURE[:2] - RADIUS * np.array([np.cos(turned), np.sin(turned)])


@pytest.mark.parametrize("turned", [0.0, 0.8, -0.8])
def test_one_picture_does_not_hide_which_way_it_may_face(turned):
    """How narrow it looks tells how far it is turned but not to which side, until it is seen from
    elsewhere."""
    shape = [Hangings(GAME, Gates(GAME, TEMPLATES)).shapes["buoy"]]
    [track] = look(turned, False)[0].tracks
    at, covariance = fit_octagon([track], shape, None, RADIUS)
    off = at - middle(turned)
    assert off @ np.linalg.solve(covariance, off) < 5.0
    assert (np.sqrt(np.linalg.eigvalsh(covariance)[-1]) > 0.6) == (turned != 0.0)
    if turned:
        [track] = look(turned, False, towards=2.5 * np.sign(turned), start=10.5)[0].tracks
        at, covariance = fit_octagon([track], shape, None, RADIUS)
        assert np.hypot(*(at - middle(turned))) < 0.35


def test_two_pictures_and_the_table_find_the_middle():
    def hanging(turn):
        at = np.array([5.0, 2.0]) + RADIUS * np.array([np.cos(turn), np.sin(turn)])
        return SimpleNamespace(
            mean=np.array([*at, -0.2, 0.0]),
            covariance=lambda _: np.diag([0.03**2] * 4),
            stamp=0.0,
            views=[],
            seen_from=np.array([5.0, 2.0, -0.5]) - (0.4 * np.cos(turn), 0.4 * np.sin(turn), 0.0),
        )

    two = [hanging(0.3), hanging(0.3 + np.pi / 2)]
    at, covariance = fit_octagon(two, [1.0, 1.0], None, RADIUS)
    np.testing.assert_allclose(at, [5.0, 2.0], atol=0.03)
    assert 0.03 < np.sqrt(covariance[0, 0]) < 0.12
    table = np.array([5.1, 2.0, -1.35, 0.0]), np.diag([0.02**2] * 4)
    at, covariance = fit_octagon([], [], table, RADIUS)
    assert np.allclose(at, table[0][:2]) and covariance[0, 0] > 0.2**2
    assert fit_octagon([], [], None, RADIUS) is None
