"""The geometry that everything else stands on, where there is another way to work it out."""

import math

import cv2
import numpy as np
import pytest
from pool import GAME, away, on, turned
from sensor_msgs.msg import CameraInfo
from swim import Odometry

from sub_vision import drift
from sub_vision.camera import intrinsics
from sub_vision.drift import Fix, Moment
from sub_vision.pose import Camera, fit

GATE = np.array(list(GAME.gate_keypoints.values()))


def random_camera(random) -> tuple[Camera, np.ndarray]:
    """Somewhere, looking about level; and what turns odom into its axes (x right, y down)."""
    level = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.0]])
    lean = cv2.Rodrigues(random.normal(0, 0.15, 3))[0]
    into = level @ lean @ turned(np.eye(3), random.uniform(-3, 3))
    return Camera(into.T, random.uniform(-5, 5, 3), random.uniform(500, 1500)), into


def test_a_pose_is_found_from_what_opencv_projects():
    """Of all keypoints or of some, from any side, and one that is quite wrong does not throw it."""
    random, thrown = np.random.default_rng(0), []
    for i in range(150):
        camera, into = random_camera(random)
        ahead = random.uniform((-0.3, -0.2, 1.0), (0.3, 0.2, 1.0)) * random.uniform(3.0, 9.0)
        facing = math.atan2(*(camera.rotation @ (0, 0, 1))[1::-1])
        pose = np.array(
            [*camera.position + camera.rotation @ ahead, facing + random.uniform(-1.1, 1.1)]
        )
        some = random.permutation(12)[: random.integers(6, 13)]
        points = GATE[some]
        rotation, shift = cv2.Rodrigues(into)[0], -into @ camera.position
        lens = np.diag([camera.focal, camera.focal, 1.0])
        there = (
            cv2.projectPoints(on(pose, points), rotation, shift, lens, None)[0][:, 0] / camera.focal
        )
        found = fit(points, there, camera, 4.0)
        np.testing.assert_allclose(away(found.state, pose), 0.0, atol=1e-5, err_msg=str(i))
        assert found.rms_px < 1e-3
        if len(some) > 9:
            there[0] += 0.15
            thrown.append(np.abs(away(fit(points, there, camera, 4.0).state, pose)).max())
    assert np.median(thrown) < 0.1


def test_a_pose_is_off_by_as_much_as_its_covariance_says():
    random, off = np.random.default_rng(1), []
    camera = Camera(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]]), np.zeros(3), 1000.0)
    pose = np.array([4.0, 0.3, 0.6, 0.4])
    seen = (on(pose, GATE) - camera.position) @ camera.rotation
    for _ in range(200):
        noisy = seen[:, :2] / seen[:, 2:] + random.normal(size=(12, 2)) * 3.0 / camera.focal
        found = fit(GATE, noisy, camera, 3.0)
        error = away(found.state, pose)
        off.append(error @ np.linalg.solve(found.covariance, error) / 4)
    assert 0.8 < np.mean(off) < 1.4


@pytest.mark.parametrize("seen", ["one point", "one place", "one ray", "no numbers"])
def test_what_does_not_fix_a_pose_gives_none(seen):
    points, rays = {
        "one point": (GATE[:1], np.zeros((1, 2))),
        "one place": (np.zeros((6, 3)), np.zeros((6, 2))),
        "one ray": (GATE, np.zeros((12, 2))),
        "no numbers": (GATE, np.full((12, 2), np.nan)),
    }[seen]
    camera = Camera(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]]), np.zeros(3), 1000.0)
    assert fit(points, rays, camera, 5.0) is None


def test_a_calibration_counts_if_it_is_of_this_picture_or_of_a_smaller_one():
    """Else the camera goes by its field of view, and says why."""

    def calibration(width=1280, height=720, focal=900.0, lens="plumb_bob") -> CameraInfo:
        info = CameraInfo(width=width, height=height, distortion_model=lens, d=[0.1, 0, 0, 0, 0])
        info.k = [focal, 0.0, width / 2, 0.0, focal, height / 2, 0.0, 0.0, 1.0]
        return info

    size, wide = (1920, 1080), math.radians(90.0)
    matrix, distortion, problem = intrinsics(calibration(), size, wide)
    np.testing.assert_allclose(matrix, [[1350, 0, 960], [0, 1350, 540], [0, 0, 1]])
    assert distortion[0] == 0.1 and not problem
    for info, says in (
        (None, "no camera_info"),
        (calibration(focal=math.nan), "not calibrated"),
        (calibration(640, 480), "at 640x480, not 1920x1080"),
        (calibration(lens="equidistant"), "equidistant"),
    ):
        matrix, distortion, problem = intrinsics(info, size, wide)
        np.testing.assert_allclose(matrix, [[960, 0, 960], [0, 960, 540], [0, 0, 1]])
        assert says in problem and not distortion.any()


ERRORS = {"GYRO_SCALE": "scale", "GYRO_DRIFT": "drift", "WAY_SCALE": "share"}


@pytest.mark.parametrize("error", ERRORS)
def test_what_odometry_gets_wrong_moves_a_prop_by_what_is_said_of_it(monkeypatch, error):
    """Against dead reckoning that is off by just that, on a way with turns and spins."""
    for other in {"GYRO_SCALE", "GYRO_DRIFT", "WAY_SCALE", "WAY_TURN"} - {error}:
        monkeypatch.setattr(drift, other, 0.0)
    monkeypatch.setattr(drift, "WANDER", (0.0, 0.0, 0.0))
    odometry = Odometry(**{ERRORS[error]: getattr(drift, error)})
    base, here, prop = np.zeros(4), np.zeros(4), np.array([6.0, -4.0, -1.2, 0.4])
    odometry.go(0.0, base)
    moments, places = [Moment(0.0, 0.0, 0.0)], [prop]  # how far it has come, and the prop in odom
    for i in range(1, 600):
        spins = i % 160 > 135
        base[3] += 0.5 if spins else 0.075 * math.sin(0.1 * i)
        base[:2] += 0.0 if spins else 0.2 * np.array([math.cos(base[3]), math.sin(base[3])])
        odometry.go(0.5 * i, base)
        before, here = here, odometry.of(base)
        turn = math.remainder(here[3] - before[3], math.tau)
        moments.append(moments[-1].then(0.5 * i, here[0], here[1], turn))
        places.append(odometry.of(prop))
    for since in (0, 250, 450):
        off = away(places[-1], places[since])[[0, 1, 3]]
        said = 3.0 * moments[-1].drift(moments[since], places[since])[np.ix_((0, 1, 3), (0, 1, 3))]
        np.testing.assert_allclose(said, np.outer(off, off), atol=0.15 * off @ off)
    # From another prop that was seen before it only what lies between the two sightings counts
    first, second = (Fix(places[i], 1e-9 * np.eye(4), moments[i]) for i in (250, 450))
    _, covariance = second.seen_from(first)
    assert np.trace(covariance) == pytest.approx(
        np.trace(moments[450].drift(moments[250], places[250])[:3, :3]), rel=0.2
    )
