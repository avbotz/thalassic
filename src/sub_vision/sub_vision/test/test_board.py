"""Which of its layouts a torpedo board has, off the image: the released models find little but its
openings."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from bench import COURSE, GAME, TEMPLATES, Bench, Course, error, near, print_on

from sub_vision import prints
from sub_vision.perception import Perception

SHEETS = {layout: prints.load(TEMPLATES / f"torpedo_board_{layout}.png") for layout in GAME.layouts}
# With the board to the right in the image, where a lens is most curved
APPROACH = [near("torpedo_board", -3.8, 0.5, 0.3), near("torpedo_board", -2.4, 0.1, 0.3)]


def approach(course: Course, sheet: np.ndarray, distortion=(0.0,) * 5) -> Perception:
    """Only openings are found, and the image shows ``sheet`` where the board is."""
    perception, rng = Perception(GAME), np.random.default_rng(0)
    board = course.props["torpedo_board"]
    half = GAME.props["torpedo_board"]["size"] / 2
    corners = board.world([(0, half, half), (0, -half, half), (0, -half, -half), (0, half, -half)])
    for view, detections, _ in Bench([course]).drive(APPROACH, rate=5.0, speed=0.4):
        view = replace(view, distortion=np.array(distortion))
        image = np.full((view.size[1], view.size[0], 3), (150, 120, 20), np.uint8)
        print_on(image, view, corners, sheet)
        noise = rng.normal(0, 8, (*image.shape[:2], 1)).astype(np.int8)
        image = cv2.add(image, np.repeat(noise, 3, axis=2), dtype=cv2.CV_8U)
        openings = []
        for d in detections:
            if d.label == "opening":
                # As the lens moves it
                box = (d.box.reshape(2, 2) - view.matrix[:2, 2]) / view.matrix[0, 0]
                box = cv2.projectPoints(
                    np.c_[box, np.ones(2)], np.zeros(3), np.zeros(3), view.matrix, view.distortion
                )[0]
                openings.append(replace(d, box=box.ravel()))
        perception.process(view, openings, image)
    return perception


@pytest.mark.parametrize(
    "distortion", [(0.0,) * 5, (-0.2, 0.05, 0.001, -0.001, 0.0)], ids=["straight", "curved"]
)
@pytest.mark.parametrize("layout", GAME.layouts)
def test_the_layout_is_read_off_the_image(layout, distortion):
    course = Course({"torpedo_board": COURSE["torpedo_board"]}, layout=layout)
    props = {p.name: p for p in approach(course, SHEETS[layout], distortion).props()}
    assert props["torpedo_board"].labels["layout"] == layout
    for opening in GAME.openings(layout):
        name = f"opening_{opening.role}_{opening.size}"
        assert np.linalg.norm(error(props[name].pose, course.props[name].pose)[1:3]) < 0.05, name


@pytest.mark.parametrize("shown", ["nothing", "noise", "upside down"])
def test_no_layout_is_read_off_anything_else(shown):
    course, rng = Course({"torpedo_board": COURSE["torpedo_board"]}), np.random.default_rng(1)
    sheet = {
        "nothing": np.full((240, 240, 3), 255, np.uint8),
        "noise": cv2.resize(rng.integers(0, 256, (12, 12, 3), np.uint8), (240, 240)),
        "upside down": SHEETS["v1"][::-1, ::-1].copy(),
    }[shown]
    [board] = approach(course, sheet).props()
    assert board.name == "torpedo_board" and "layout" not in board.labels


def test_a_print_that_is_missing_is_named(tmp_path):
    with pytest.raises(ValueError, match=r"torpedo_board_v1\.png"):
        prints.load(tmp_path / "torpedo_board_v1.png")
