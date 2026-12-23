from itertools import pairwise

import numpy as np
import pytest

from sub_vision.crops import Region, close_ups, merge, sweep, whole
from sub_vision.detection import Detection, View
from sub_vision.pose import rot_z

SIZE, INPUT = (1920, 1080), (640, 640)
MATRIX = np.array([[1361.0, 0.0, 960.0], [0.0, 1361.0, 540.0], [0.0, 0.0, 1.0]])
AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # of a level camera
SURE, UNSURE = np.eye(3) * 0.05**2, np.eye(3) * 2.5**2


def camera(pitch=0.0, yaw=0.0) -> View:
    c, s = np.cos(pitch), np.sin(pitch)  # up is positive
    tilt = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return View(
        "front",
        0.0,
        rot_z(yaw) @ tilt @ AHEAD,
        np.array([0.0, 0.0, -1.0]),
        MATRIX,
        np.zeros(5),
        SIZE,
    )


def looks(position, covariance=SURE, span=1.6, zoom=1.0, view=None):
    known = {"torpedo_board": (np.array(position), covariance)}
    return close_ups(view or camera(), known, {"torpedo_board": span}, zoom, INPUT)


def test_a_distant_prop_gets_the_cameras_own_pixels():
    regions, lost = looks((10.0, 1.0, -1.0))
    region = regions["torpedo_board"]
    assert (region.width, region.height) == INPUT and not lost
    # 1 m left of the middle at 10 m
    assert region.x + 320 == pytest.approx(960 - 136, abs=1) and region.y + 320 == 540


def test_a_magnifying_look_shows_just_the_span():
    region = looks((6.0, 0.0, -1.0), zoom=2.0)[0]["torpedo_board"]
    assert region.width == pytest.approx((1.6 + 4 * 0.05) * 1361 / 6, abs=1)
    assert looks((19.0, 0.0, -1.0), zoom=2.0)[0]["torpedo_board"].width == 320  # and no more


def test_a_near_prop_needs_none_nor_one_out_of_view():
    assert looks((1.0, 0.0, -1.0)) == ({}, False)
    assert looks((10.0, 12.0, -1.0)) == ({}, False)
    assert looks((-10.0, 0.0, -1.0)) == ({}, False)
    assert looks((25.0, 0.0, -1.0)) == ({}, False)


def test_an_unknown_prop_is_searched_for():
    assert looks((8.0, 0.0, -1.0), UNSURE) == ({}, True)
    assert close_ups(camera(), {}, {"gate": 7.0}, 1.0, INPUT) == ({}, True)


def test_a_region_stays_inside_the_image():
    region = looks((10.0, 6.9, 2.5))[0]["torpedo_board"]
    assert (region.x, region.y) == (0, 0)


@pytest.mark.parametrize("pitch", [-0.1, 0.0, 0.1])
def test_a_sweep_covers_the_horizon(pitch):
    parts = sweep(camera(pitch), INPUT)
    assert parts[0].x == 0 and parts[-1].x + parts[-1].width == SIZE[0]
    assert all(b.x - a.x <= INPUT[0] / 2 for a, b in pairwise(parts))
    horizon = 540 + 1361 * np.tan(pitch)
    assert all(abs(part.y + part.height / 2 - horizon) < 2 for part in parts)


def test_nothing_to_sweep_looking_down_or_at_a_small_image():
    down = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    view = camera()
    assert sweep(View("down", 0.0, down, view.position, MATRIX, view.distortion, SIZE), INPUT) == []
    small = View("front", 0.0, view.rotation, view.position, MATRIX, view.distortion, (640, 480))
    assert sweep(small, INPUT) == []


def found(label, box, score=0.9, keypoints=None) -> Detection:
    return Detection(label, score, np.array(box, dtype=float), keypoints)


def test_what_a_crop_cuts_is_not_reported():
    region = Region(0, 200, 640, 640)
    inside, cut, at_the_images_edge = (
        found("fire", (100, 300, 200, 400)),
        found("fire", (600, 300, 640, 400)),
        found("fire", (0, 300, 50, 400)),
    )
    assert whole([inside, cut, at_the_images_edge], region, camera(), 1.0) == [
        inside,
        at_the_images_edge,
    ]


def test_the_sharper_look_gives_the_box():
    frame, crop = found("fire", (100, 100, 160, 160), 0.9), found("fire", (104, 102, 158, 157), 0.7)
    [merged] = merge([(frame, 3.0), (crop, 1.0)])
    assert merged.score == 0.9
    np.testing.assert_array_equal(merged.box, crop.box)


def test_keypoints_are_kept_over_a_sharper_box():
    keypoints = np.zeros((12, 3))
    gate = found("gate", (100, 100, 400, 300), 0.8, keypoints)
    [merged] = merge([(gate, 3.0), (found("gate", (102, 101, 399, 300)), 1.0)])
    assert merged.keypoints is keypoints and merged.score == 0.9


def test_a_poles_two_boxes_are_one_though_they_hardly_overlap():
    coarse, sharp = found("red_pole", (500, 300, 509, 550)), found("red_pole", (506, 302, 511, 548))
    assert len(merge([(coarse, 3.0), (sharp, 1.0)])) == 1
    assert len(merge([(coarse, 3.0), (found("red_pole", (540, 302, 547, 548)), 1.0)])) == 2


def test_the_likelier_of_two_labels_wins():
    """bins_fire takes blood for fire now and then."""
    box = (100, 100, 200, 220)
    [merged] = merge([(found("fire", box, 0.6), 2.0), (found("blood", box, 0.98), 2.0)])
    assert merged.label == "blood"


def test_different_things_stay_apart():
    fire, ring = found("fire", (100, 100, 150, 160)), found("opening", (100, 170, 150, 220))
    gate = found("gate", (0, 0, 900, 500))
    assert len(merge([(fire, 1.0), (ring, 1.0), (gate, 3.0)])) == 3


def test_merging_compares_with_what_was_kept():
    """Of a chain in which each is the same as the next, those a step apart from the surest go."""
    boxes = [(100 + 25 * i, 100, 200 + 25 * i, 200) for i in range(4)]
    chain = [(found("fire", box, 0.9 - 0.1 * i), 1.0) for i, box in enumerate(boxes)]
    assert [d.box[0] for d in merge(chain)] == [100, 150]
    sharp = [(d, 1.0 if i == 1 else 3.0) for i, (d, _) in enumerate(chain)]
    # The second one's box is taken for the first, and it is that which the third is compared with
    assert [(d.box[0], d.score) for d in merge(sharp)] == [(125, 0.9), (175, pytest.approx(0.6))]


def test_nothing_merges_to_nothing():
    assert merge([]) == []
