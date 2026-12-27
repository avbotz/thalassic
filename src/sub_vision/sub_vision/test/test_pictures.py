"""What is read off the pictures themselves: the prints on the gate and on the torpedo board, and
the corners of the path's marker."""

from functools import cache
from pathlib import Path

import cv2
import numpy as np
import pytest
from pool import (
    FLOOR,
    FRONT,
    GAME,
    PLACES,
    Camera,
    Course,
    Errors,
    box_of,
    hanging,
    on,
    paint,
    pixels,
)
from swim import Swim

from sub_description.game import lying
from sub_vision import marker

STRAIGHT, CURVED = (0.0,) * 5, (-0.2, 0.05, 0.001, -0.001, 0.0)


TEMPLATES = Path(__file__).parents[1] / "templates"


def prints(name: str) -> np.ndarray:
    return cv2.imread(str(TEMPLATES / f"{name}.png"))


@cache
def grain(size: tuple[int, int]) -> np.ndarray:
    """The noise of a camera's chip."""
    cv2.setRNGSeed(1)
    return cv2.randn(np.empty((*size[::-1], 3), np.int16), (0, 0, 0), (6, 6, 6))


@cache
def sand(size: tuple[int, int]) -> np.ndarray:
    """A floor with caustics on it."""
    waves = np.random.default_rng(3).random((24, 32), np.float32)
    waves = cv2.resize(waves, size, interpolation=cv2.INTER_CUBIC)
    image = np.full((*size[::-1], 3), SAND, np.uint8)
    image[abs(waves - 0.5) < 0.05] = LIGHT
    return image


def swim_reading(course: Course, prop: str, label: str, hung: list, distortion) -> dict[str, str]:
    """Only things of ``label`` are found on the way to the prop, and its pictures are ``hung``
    between corners of it. Returns what is read off them."""
    swim = Swim(course, errors=Errors(false=0.0), distortion=distortion)
    swim.report = lambda _, found: [d for d in found if d.label == label]

    def picture(view):
        image = np.full((*view.size[::-1], 3), (150, 120, 20), np.uint8)
        for corners, printed in hung:
            paint(image, view, on(course.poses[prop], corners), printed)
        return cv2.add(image, grain(view.size), dtype=cv2.CV_8U)

    swim.picture = picture
    way = [course.near(prop, -3.8, 0.5, 0.3, -1.2), course.near(prop, -2.4, 0.1, 0.3, -1.2)]
    swim.swim(*way, rate=3.0, cameras=[FRONT])
    assert prop in swim.seen()
    return swim.props[prop].labels


NOISE = cv2.resize(np.random.default_rng(1).integers(0, 256, (12, 12, 3), np.uint8), (240, 240))


@pytest.mark.parametrize(
    ("shown", "distortion"),
    [("v1", CURVED), ("v2", STRAIGHT), ("upside down", STRAIGHT), ("noise", CURVED)],
)
def test_the_boards_layout_is_read_off_its_sheet(shown, distortion):
    """Through a straight or a curved lens, and not off anything else."""
    layout = shown if shown in GAME.layouts else "v1"
    sheet = {"noise": NOISE, "upside down": prints("torpedo_board_v1")[::-1, ::-1]}.get(shown)
    sheet = prints(f"torpedo_board_{layout}") if sheet is None else sheet
    size = GAME.props["torpedo_board"]["size"]
    course = Course({"torpedo_board": PLACES["torpedo_board"]}, layout=layout)
    hung = [(hanging((0, 0, 0), size, size), sheet)]
    read = swim_reading(course, "torpedo_board", "opening", hung, distortion)
    assert read == ({"layout": layout} if shown == layout else {})


@pytest.mark.parametrize("shown", [("SURVEY", "SEARCH"), ("SEARCH", "SURVEY"), ()])
def test_whose_panels_hang_on_which_side_of_the_gate_is_read_off_them(shown):
    points = GAME.gate_keypoints
    hung = [
        (
            np.array([at for name, at in points.items() if name.startswith(side)]),
            prints(f"gate_{role.lower()}"),
        )
        for side, role in zip(("left", "right"), shown, strict=False)
    ]  # fmt: skip
    course = Course({"gate": PLACES["gate"]})
    read = swim_reading(course, "gate", "gate", hung, STRAIGHT)
    assert read == dict(zip(("left_panel", "right_panel"), shown, strict=False))


# --- The marker

PATH = GAME.props["path"]
SIZE = PATH["length"], PATH["width"]
TOP = FLOOR + PATH["height"]
# Blue, green, red of the marker, of the floor and of its brightest caustics; and what water leaves
ORANGE, SAND, LIGHT = (30.0, 110.0, 230.0), (190.0, 170.0, 120.0), (235.0, 235.0, 215.0)
TINTS = (1.0, 1.0, 1.0), (1.0, 0.7, 0.25), (0.6, 1.0, 0.3)


def draw(view, outline: np.ndarray, tint=TINTS[0]) -> np.ndarray:
    """Something orange on it."""
    image = sand(view.size).copy()
    corners = (pixels(outline, view)[0] * 16).round().astype(np.int32)
    cv2.fillConvexPoly(image, corners, ORANGE, cv2.LINE_AA, 4)
    image = cv2.multiply(cv2.GaussianBlur(image, (3, 3), 0), (*tint, 0.0))
    return cv2.add(image, grain(view.size), dtype=cv2.CV_8U)


def corners_of(view, image, outline, top=TOP):
    box = np.clip(box_of(pixels(outline, view)[0]), 0, np.tile(view.size, 2))
    return marker.corners(image, box, view, SIZE, top)


@pytest.mark.parametrize(("name", "ahead", "count"), [("down", 0.23, 36), ("front", 4.0, 16)])
def test_the_markers_corners_are_found_however_it_lies(name, ahead, count):
    """In any water, the end that is higher in the picture first. If it is not whole they may be
    none, and those that are out of the picture say so."""
    random, camera = np.random.default_rng(2), Camera(name, (0.05, 0.0, 0.001, 0.0, 0.0))
    whole, off = 0, []
    for _ in range(count):
        at = (*random.uniform((ahead - 0.4, -0.4), (ahead + 0.4, 0.4)), TOP, random.uniform(-3, 3))
        outline = on(np.array(at), lying((0, 0, 0), SIZE[1], SIZE[0]))
        above = np.array([0.0, 0.0, TOP + random.uniform(0.9, 2.2), 0.0])
        view = camera.view(above, lean=random.normal(0, 0.05, 2))
        truth, _ = pixels(outline, view)
        inside = ((truth > 25) & (truth < np.array(view.size) - 25)).all(axis=1)
        whole += inside.all()
        corners = corners_of(view, draw(view, outline, TINTS[random.integers(3)]), outline)
        if corners is None:
            assert not inside.all()
            continue
        seen = corners[:, 2] > 0
        assert seen.all() or not inside.all()
        assert corners[:2, 1].mean() < corners[2:, 1].mean()
        ways = (np.roll(truth, i, axis=0) - corners[:, :2] for i in (0, 2))
        off.append(min(np.linalg.norm(way[seen], axis=1).max(initial=0.0) for way in ways))
    assert whole > count / 6 and np.percentile(off, 90) < 6.0


def test_other_orange_things_are_not_the_marker():
    view = Camera("down").view(np.array([0.0, 0.0, TOP + 1.4, 0.0]))

    def is_marker(length: float, width: float, top=TOP) -> bool:
        outline = on(np.array([0.23, 0.0, TOP, 0.7]), lying((0, 0, 0), width, length))
        return corners_of(view, draw(view, outline), outline, top) is not None

    assert is_marker(*SIZE)
    assert not is_marker(0.18, 0.034) and not is_marker(0.2, 0.2)
    third = SIZE[0] / 3, SIZE[1] / 3
    assert not is_marker(*third) and is_marker(
        *third, top=None
    )  # unless nobody knows how far it is
    nothing = np.full((*view.size[::-1], 3), SAND, np.uint8)
    for box in ((300, 300, 700, 700), (10, 10, 12, 12), (2000, 10, 2100, 60), (-50, -50, -10, -10)):
        assert marker.corners(nothing, np.array(box, dtype=float), view, SIZE, TOP) is None
