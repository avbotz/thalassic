from pathlib import Path

import cv2
import numpy as np
import pytest

from sub_vision import gate, pose

# Looking along odom +x from the origin: optical x right (-y), y down (-z), z ahead (+x)
CAMERA = pose.Camera(
    np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), np.zeros(3), 1000.0
)
K = np.array([[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]])
TRUTH = np.array([4.0, 0.3, 0.6, 0.2])


def rays(state):
    in_odom = gate.KEYPOINTS @ pose.rot_z(state[3]).T + state[:3]
    in_camera = (in_odom - CAMERA.position) @ CAMERA.rotation
    return in_camera[:, :2] / in_camera[:, 2:]


def pixels(state):
    return np.c_[rays(state) @ K[:2, :2].T + K[:2, 2], np.ones(len(gate.KEYPOINTS))]


@pytest.fixture
def the_gate():
    return gate.Gate(Path(__file__).parents[1] / "templates")


def test_a_whole_gate_gives_its_yaw_and_position(the_gate):
    keypoints = pixels(TRUTH)
    visible = the_gate.visible(keypoints, (1920, 1080))
    assert visible.all()
    found = the_gate.measure(
        keypoints, rays(TRUTH), visible, CAMERA, np.zeros((1080, 1920, 3), np.uint8), None
    )
    assert found.yaw_measured
    np.testing.assert_allclose(found.fit.state, TRUTH, atol=1e-6)
    assert found.fit.covariance.shape == (4, 4)


def test_one_side_needs_and_keeps_the_tracked_yaw(the_gate):
    keypoints = pixels(TRUTH)
    visible = np.zeros(12, dtype=bool)
    visible[[1, 2, 8, 9, 10, 11]] = True  # right leg's corners and the right panel
    image = np.zeros((1080, 1920, 3), np.uint8)
    assert the_gate.measure(keypoints, rays(TRUTH), visible, CAMERA, image, None) is None
    found = the_gate.measure(keypoints, rays(TRUTH), visible, CAMERA, image, TRUTH[3])
    assert not found.yaw_measured
    np.testing.assert_allclose(found.fit.state, TRUTH, atol=1e-6)
    assert found.fit.covariance.shape == (3, 3)


def test_the_flipped_solution_is_not_taken():
    # Near head-on, IPPE's second solution tilts the other way; the fit must land on the truth
    truth = np.array([6.0, -0.5, 0.5, -0.05])
    fit = pose.fit(gate.KEYPOINTS, rays(truth), CAMERA, 10.0)
    np.testing.assert_allclose(fit.state, truth, atol=1e-6)


def test_noisier_or_farther_is_less_certain():
    near = pose.fit(gate.KEYPOINTS, rays(TRUTH), CAMERA, 10.0)
    far = pose.fit(gate.KEYPOINTS, rays(TRUTH + np.array([4.0, 0, 0, 0])), CAMERA, 10.0)
    assert far.covariance[0, 0] > 4.0 * near.covariance[0, 0]
    assert far.covariance[3, 3] > near.covariance[3, 3]


@pytest.mark.parametrize(
    ("left", "right", "sign"), [("survey", "search", 1), ("search", "survey", -1)]
)
def test_reads_which_role_is_on_the_left(the_gate, left, right, sign):
    keypoints = pixels(np.array([2.5, 0.0, 0.8, 0.0]))
    image = np.full((1080, 1920, 3), 60, np.uint8)
    templates = Path(__file__).parents[1] / "templates"
    for name, panel in ((left, gate.LEFT_PANEL), (right, gate.RIGHT_PANEL)):
        art = cv2.imread(str(templates / f"gate_{name}.png"))
        square = np.float32([[0, 0], [96, 0], [96, 96], [0, 96]])
        warp = cv2.getPerspectiveTransform(square, np.float32(keypoints[panel, :2]))
        cv2.warpPerspective(art, warp, (1920, 1080), image, borderMode=cv2.BORDER_TRANSPARENT)
    state = np.array([2.5, 0.0, 0.8, 0.0])
    visible = the_gate.visible(keypoints, (1920, 1080))
    found = the_gate.measure(keypoints, rays(state), visible, CAMERA, image, None)
    assert np.sign(found.role_vote) == sign and abs(found.role_vote) > 1.0
