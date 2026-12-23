"""The path marker's corners on drawn floors, in the tints and views that water and cameras give."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from sub_vision import marker
from sub_vision.detection import View
from sub_vision.pose import rot_z

LENGTH, WIDTH = 1.217, 0.175
TOP = -1.7
DOWN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
# Blue, green, red of the marker, the floor and its brightest caustics
ORANGE, FLOOR, LIGHT = (30.0, 110.0, 230.0), (190.0, 170.0, 120.0), (235.0, 235.0, 215.0)
CLEAR, BLUE, GREEN = (1.0, 1.0, 1.0), (1.0, 0.7, 0.25), (0.6, 1.0, 0.3)


def camera(name, height=1.0, tilt=0.0) -> View:
    """``height`` above the marker."""
    focal, size = (931.0, (1280, 1024)) if name == "down" else (1361.0, (1920, 1080))
    matrix = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])
    c, s = np.cos(tilt), np.sin(tilt)
    lean = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    rotation = lean @ (DOWN if name == "down" else AHEAD)
    at = np.array([0.0, 0.0, TOP + height])
    return View(name, 0.0, rotation, at, matrix, np.array([0.05, -0.1, 0.001, 0.0, 0.0]), size)


def project(view: View, points) -> np.ndarray:
    in_camera = (np.atleast_2d(points) - view.position) @ view.rotation
    pixels, _ = cv2.projectPoints(in_camera, np.zeros(3), np.zeros(3), view.matrix, view.distortion)
    return pixels[:, 0]


def rectangle(at, yaw, length=LENGTH, width=WIDTH) -> np.ndarray:
    x, y = length / 2, width / 2
    corners = np.array([(x, y, 0), (x, -y, 0), (-x, -y, 0), (-x, y, 0)])
    return corners @ rot_z(yaw).T + (*at, TOP)


def draw(view: View, outline: np.ndarray, colour=ORANGE, tint=CLEAR) -> np.ndarray:
    width, height = view.size
    waves = np.random.default_rng(3).random((24, 32), np.float32)
    waves = cv2.resize(waves, (width, height), interpolation=cv2.INTER_CUBIC)
    image = np.empty((height, width, 3), np.uint8)
    image[:] = FLOOR
    image[abs(waves - 0.5) < 0.05] = LIGHT
    if view.camera == "down":  # a lane line on the floor
        line = [(x, y, TOP - 0.4) for x, y in ((-0.4, -3), (-0.4, 3), (-0.6, 3), (-0.6, -3))]
        cv2.fillConvexPoly(image, project(view, line).round().astype(np.int32), (90, 50, 25))
    pixels = (project(view, outline) * 16).round().astype(np.int32)
    cv2.fillConvexPoly(image, pixels, colour, cv2.LINE_AA, 4)
    image = cv2.convertScaleAbs(cv2.multiply(cv2.GaussianBlur(image, (0, 0), 1.0), (*tint, 0.0)))
    noise = np.empty_like(image, np.int16)
    cv2.setRNGSeed(3)
    cv2.randn(noise, 0, 4)
    return cv2.add(image, noise, dtype=cv2.CV_8U)


def find(view, image, outline, scale=1, top=TOP, legs=0.0):
    pixels = project(view, outline)
    box = np.r_[pixels.min(axis=0), pixels.max(axis=0)] + np.array([0.0, 0.0, 0.0, legs])
    box = np.clip(box, 0, (*view.size, *view.size))
    return marker.corners(image, scale, box, view, (LENGTH, WIDTH), top)


def errors(corners, view, outline) -> np.ndarray:
    """Of the four corners, either way round [px]."""
    truth = project(view, outline)
    ways = (truth, np.roll(truth, 2, axis=0))
    return min((np.linalg.norm(corners[:, :2] - way, axis=1) for way in ways), key=np.sum)


@pytest.mark.parametrize("tint", [CLEAR, BLUE, GREEN], ids=["clear", "blue", "green"])
@pytest.mark.parametrize("yaw", [0.0, 0.6, 1.5708, -1.0])
def test_from_above(yaw, tint):
    view = camera("down", height=1.7, tilt=0.08)
    outline = rectangle((0.05, -0.1), yaw)
    corners = find(view, draw(view, outline, tint=tint), outline)
    assert corners[:, 2].all()
    assert errors(corners, view, outline).max() < 5.0


@pytest.mark.parametrize("distance", [3.0, 4.0, 5.0])
def test_ahead_where_perspective_makes_it_a_trapezoid(distance):
    view = camera("front", height=0.8)
    outline = rectangle((distance, 0.4), 0.3)
    corners = find(view, draw(view, outline, tint=BLUE), outline, legs=60.0)
    assert corners[:, 2].all()
    assert errors(corners, view, outline).max() < 6.0


def test_a_shrunk_image_gives_the_cameras_pixels():
    view = camera("front", height=0.8)
    outline = rectangle((3.0, -0.3), -0.2)
    image = cv2.resize(draw(view, outline), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    assert errors(find(view, image, outline, scale=2), view, outline).max() < 6.0


def test_corners_go_round_as_the_contract_says():
    view = camera("down", height=1.7)
    outline = rectangle((0.0, 0.0), 0.3)
    p = find(view, draw(view, outline), outline)[:, :2]
    assert p[:2, 1].mean() < p[2:, 1].mean()  # the upper end first
    assert p[0, 0] < p[1, 0] and p[3, 0] < p[2, 0]  # each from the left
    assert np.linalg.norm(p[1] - p[0]) < np.linalg.norm(p[2] - p[1]) / 4  # ends, not sides


def test_the_end_that_runs_out_of_the_image_does_not_count():
    view = camera("down", height=0.8)
    outline = rectangle((0.45, 0.1), 0.2)
    corners = find(view, draw(view, outline), outline)
    assert corners[:, 2].tolist() == [0.0, 0.0, 1.0, 1.0]
    truth = project(view, outline)
    assert np.linalg.norm(corners[2:, :2] - truth[2:], axis=1).max() < 5.0


def entering(height, yaw, inside) -> tuple[View, np.ndarray]:
    """The down camera ``height`` above the marker, in line with it (``yaw`` 0) or across, with
    ``inside`` [m] of it in the image."""
    view = replace(camera("down", height), distortion=np.zeros(5))
    edge = view.size[0 if yaw else 1] / 2 / view.matrix[0, 0] * height
    middle = edge - inside + LENGTH / 2
    return view, rectangle((0.02, middle) if yaw else (middle, 0.02), yaw)


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2])
@pytest.mark.parametrize("height, inside", [(0.4, 0.3), (0.6, 0.3), (0.6, 0.6), (0.95, 0.5)])
def test_a_marker_that_fills_its_box(height, inside, yaw):
    """As the vehicle comes over it in line, there is more marker than floor around the end."""
    view, outline = entering(height, yaw, inside)
    corners = find(view, draw(view, outline, tint=BLUE), outline)
    seen = corners[:, 2] > 0
    assert seen.sum() == 2
    truth = project(view, outline)
    ways = (truth, np.roll(truth, 2, axis=0))
    assert min(np.abs(corners[seen, :2] - way[seen]).max() for way in ways) < 6.0


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2])
@pytest.mark.parametrize("inside", [0.06, 0.1, 0.15])
def test_a_stub_of_it_is_no_marker_that_lies_across(inside, yaw):
    view, outline = entering(0.95, yaw, inside)
    assert find(view, draw(view, outline), outline) is None


@pytest.mark.parametrize("yaw", [-0.35, 0.05, 0.2, 0.35, 0.8])
def test_where_the_image_cuts_it_is_no_corner(yaw):
    """Straight above, with both of its ends out of the image."""
    view = replace(camera("down", 0.45), distortion=np.zeros(5))
    outline = rectangle((0.0, 0.03), yaw)
    assert not find(view, draw(view, outline), outline)[:, 2].any()


def test_nor_is_what_ends_a_little_before_the_images_edge():
    """With a shadow there. It is 360 px wide, and 15 px short."""
    view = replace(camera("down", 0.45), distortion=np.zeros(5))
    end = (512 - 15) / 931 * 0.45
    outline = rectangle((end - LENGTH / 2, 0.0), 0.0)
    assert not find(view, draw(view, outline), outline)[:, 2].any()


def test_other_orange_things_are_not_the_marker():
    view = camera("down", height=1.3)
    stick, square = rectangle((0, 0), 0.7, 0.18, 0.034), rectangle((0, 0), 0.7, 0.2, 0.2)
    for outline in (stick, square):
        assert find(view, draw(view, outline), outline) is None
    # Nor is a marker of another size, unless the height above it is not known
    toy = rectangle((0, 0), 0.7, LENGTH / 3, WIDTH / 3)
    assert find(view, draw(view, toy), toy) is None
    assert find(view, draw(view, toy), toy, top=None) is not None


def test_a_box_around_nothing():
    view = camera("down", height=1.3)
    outline = rectangle((0, 0), 0.7)
    empty = draw(view, outline, colour=FLOOR)
    assert find(view, empty, outline) is None
    assert find(view, np.zeros_like(empty), outline) is None
    size = (LENGTH, WIDTH)
    for box in (
        (10.0, 10.0, 12.0, 12.0),
        (2000.0, 10.0, 2100.0, 60.0),
        (-50.0, -50.0, -10.0, -10.0),
    ):
        assert marker.corners(empty, 1, np.array(box), view, size, TOP) is None


def test_a_box_that_reaches_above_the_horizon():
    view = camera("front", height=0.8)
    image = np.full((1080, 1920, 3), 160, np.uint8)
    image[300:600, 900:950] = (20, 80, 200)
    assert (
        marker.corners(image, 1, np.array([880.0, 290.0, 970.0, 610.0]), view, (LENGTH, WIDTH))
        is None
    )
