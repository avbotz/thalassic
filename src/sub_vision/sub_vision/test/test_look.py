import cv2
import numpy as np
import pytest

from sub_description.game import load_game
from sub_vision import look
from sub_vision.crops import Region
from sub_vision.detection import Detection, View
from sub_vision.detector import Class
from sub_vision.models import Spec
from sub_vision.schedule import Look

GAME = load_game()
MATRIX = np.array([[931.0, 0.0, 640.0], [0.0, 931.0, 512.0], [0.0, 0.0, 1.0]])
DOWN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
VIEW = View("down", 0.0, DOWN, np.array([0.0, 0.0, -0.4]), MATRIX, np.zeros(5), (1280, 1024))
FLOOR = -2.15
LABELS = frozenset({"fire", "blood", "path"})


class FakeNetwork:
    """Finds ``boxes`` of its labels in the camera's image, wherever it is made to look."""

    def __init__(self, boxes, labels=None, error=None):
        self.boxes, self.error, self.calls = boxes, error, []
        labels = labels or [label for label, _ in boxes]
        classes = tuple(Class(label, label, 0.5) for label in labels)
        self.spec = Spec("fake.onnx", ("down",), classes)
        self.input_size = (640, 640)

    def infer(self, picture):
        image, offset, scale = picture._image, picture._offset, picture._scale
        self.calls.append((image.shape[:2], offset, scale))
        if self.error:
            raise self.error
        x, y = offset
        height, width = (side * scale for side in image.shape[:2])
        inside = [x, y, x + width, y + height]
        found = []
        for label, box in self.boxes:
            box = np.array(box, dtype=float)
            cut = np.r_[np.maximum(box[:2], inside[:2]), np.minimum(box[2:], inside[2:])]
            if (cut[2:] > cut[:2]).all():
                found.append(Detection(label, 0.9, cut))
        return found


def detect(looks, image=None, scale=1, labels=LABELS, floor=FLOOR):
    image = np.zeros((1024 // scale, 1280 // scale, 3), np.uint8) if image is None else image
    return look.detect(VIEW, image, scale, looks, labels, GAME, floor)


def test_what_several_networks_find_is_one_list():
    fire, blood = ("fire", (100, 100, 200, 220)), ("blood", (600, 300, 700, 420))
    detections, looked_for, errors = detect(
        [Look(FakeNetwork([fire, blood])), Look(FakeNetwork([fire]))]
    )
    assert sorted(d.label for d in detections) == ["blood", "fire"]
    assert looked_for == {"fire", "blood"} and not errors


def test_only_looks_at_the_whole_frame_count_as_looking_for_something():
    network = FakeNetwork([("fire", (700, 500, 760, 560))])
    region = Region(500, 300, 640, 640)
    detections, looked_for, _ = detect([Look(network, region, "bin_SURVEY_1")])
    assert network.calls == [((640, 640), (500, 300), 1.0)]
    np.testing.assert_array_equal(detections[0].box, [700, 500, 760, 560])
    assert not looked_for


def test_a_thing_that_the_crop_cuts_comes_from_the_whole_frame():
    network = FakeNetwork([("fire", (450, 500, 560, 620))])
    detections, *_ = detect(
        [Look(network), Look(network, Region(500, 300, 640, 640), "bin_SURVEY_1")]
    )
    [found] = detections
    np.testing.assert_array_equal(found.box, [450, 500, 560, 620])


def test_labels_that_mean_nothing_to_the_camera_are_left_out():
    network = FakeNetwork([("compass", (100, 100, 200, 200))], ["compass", "fire"])
    detections, looked_for, _ = detect([Look(network)])
    assert detections == [] and looked_for == {"fire"}


def test_a_network_that_fails_does_not_stop_the_others():
    broken = FakeNetwork([], ["blood"], RuntimeError("CUDA error 999"))
    detections, looked_for, errors = detect(
        [Look(broken), Look(FakeNetwork([("fire", (100, 100, 200, 220))]))]
    )
    assert [d.label for d in detections] == ["fire"]
    assert looked_for == {"fire"} and [str(e) for e in errors] == ["CUDA error 999"]


def test_a_network_that_sees_it_everywhere_does_not_drown_the_rest():
    corners = [(x, y) for x in range(0, 1200, 60) for y in range(0, 960, 60)]
    everywhere = FakeNetwork([("fire", (x, y, x + 40, y + 40)) for x, y in corners])
    detections, looked_for, _ = detect(
        [Look(everywhere), Look(FakeNetwork([("blood", (1210, 100, 1270, 160))]))]
    )
    assert [d.label for d in detections].count("fire") == look.MOST
    assert "blood" in [d.label for d in detections]
    assert looked_for == {"blood"}  # which fires are missing nobody can say


def draw(length, width, colour, scale=1):
    """A bar 0.4 m above the floor, across the down camera's image."""
    image = np.full((1024, 1280, 3), (190, 170, 110), np.uint8)
    pixels = np.array([length, width]) * 931 / (-0.4 - FLOOR - 0.44)
    middle, half = np.array([640, 512]), pixels / 2
    corners = np.array([middle - half, middle + half]).round().astype(int)
    cv2.rectangle(image, tuple(map(int, corners[0])), tuple(map(int, corners[1])), colour, -1)
    if scale > 1:
        image = cv2.resize(image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
    return image, corners.ravel().astype(float)


@pytest.mark.parametrize("scale", [1, 2])
def test_a_path_gets_its_corners(scale):
    image, box = draw(1.217, 0.175, (30, 100, 220), scale)
    detections, *_ = detect([Look(FakeNetwork([("path", box)]))], image, scale)
    [path] = detections
    assert path.keypoints.shape == (4, 3) and path.keypoints[:, 2].all()
    np.testing.assert_allclose(path.keypoints[:, :2].min(axis=0), box[:2], atol=3)
    np.testing.assert_allclose(path.keypoints[:, :2].max(axis=0), box[2:], atol=3)


def test_what_is_not_shaped_like_the_path_is_not_one():
    """path_marker finds the bins' orange pole, too."""
    image, box = draw(0.18, 0.034, (30, 100, 220))
    network = FakeNetwork([("path", box)])
    assert detect([Look(network)], image)[0] == []
    # From a photograph nobody knows how high the camera was
    assert len(detect([Look(network)], image, floor=None)[0]) == 1


def test_an_image_is_read_as_small_as_the_looks_allow():
    small, large = FakeNetwork([], ["fire"]), FakeNetwork([], ["fire"])
    large.input_size = (960, 544)
    size = (1920, 1080)
    assert look.reduction([Look(small)], size) == 3.0
    assert look.reduction([Look(small), Look(large)], size) == 2.0
    assert look.reduction([Look(small), Look(small, Region(0, 0, 640, 640), "gate")], size) == 1.0
    for label in ("gate", "opening", "torpedo_board"):  # Perception reads what is printed there
        assert look.reduction([Look(small), Look(FakeNetwork([], [label]))], size) == 1.0
