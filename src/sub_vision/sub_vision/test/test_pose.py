import numpy as np
import pytest

from sub_description.game import load_game
from sub_vision import pose

# Looking along odom +x from the origin: optical x right (-y), y down (-z), z ahead (+x)
AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
CAMERA = pose.Camera(AHEAD, np.zeros(3), 1000.0)
GATE = np.array(list(load_game().gate_keypoints.values()))
TRUTH = np.array([4.0, 0.3, 0.6, 0.2])


def rays(state, points=GATE, camera=CAMERA):
    seen = (points @ pose.rot_z(state[3]).T + state[:3] - camera.position) @ camera.rotation
    return seen[:, :2] / seen[:, 2:]


def test_the_jacobian_is_the_derivative():
    across = CAMERA.rotation.T[np.tile([0, 1], len(GATE))]
    points = np.repeat(GATE, 2, axis=0) + np.random.default_rng(0).normal(size=(24, 3)) * 0.2
    ray, jacobian, _ = pose.project(TRUTH, points, across, CAMERA)
    for i in range(4):
        step = np.eye(4)[i] * 1e-6
        moved = pose.project(TRUTH + step, points, across, CAMERA)[0]
        np.testing.assert_allclose((moved - ray) / 1e-6, jacobian[:, i], atol=1e-5)


@pytest.mark.parametrize("yaw", np.radians([-60.0, -20.0, -3.0, 0.0, 3.0, 20.0, 60.0]))
def test_it_finds_the_prop_from_any_side(yaw):
    truth = np.array([5.0, -0.7, 0.4, yaw])
    fit = pose.fit(GATE, rays(truth), CAMERA, 5.0)
    np.testing.assert_allclose(fit.state, truth, atol=1e-6)
    assert fit.rms_px < 1e-3


def test_the_flipped_solution_is_not_taken():
    # Near head-on, turned the other way fits almost as well
    truth = np.array([6.0, -0.5, 0.5, -0.05])
    np.testing.assert_allclose(pose.fit(GATE, rays(truth), CAMERA, 10.0).state, truth, atol=1e-6)


def test_a_small_thing_far_away_may_be_turned_either_way():
    corners = np.array(
        [(0.0, y, z) for y, z in ((0.3, 0.3), (-0.3, 0.3), (-0.3, -0.3), (0.3, -0.3))]
    )
    truth = np.array([6.0, 0.0, 0.1, 0.4])
    fit = pose.fit(corners, rays(truth, corners), CAMERA, 4.0)
    assert sorted((abs(fit.state[3]), abs(fit.other[3]))) == pytest.approx([0.4, 0.4], abs=0.06)
    assert fit.state[3] * fit.other[3] < 0.0
    near = pose.fit(corners, rays(truth - (4.8, 0.0, 0.0, 0.0), corners), CAMERA, 1.0)
    assert near.other is None and near.state[3] == pytest.approx(0.4, abs=1e-6)


@pytest.mark.parametrize("some", [[4, 5, 8, 9], [6, 7, 10, 11]], ids=["upper", "lower"])
def test_corners_in_one_line_fix_the_pose_too(some):
    """All that is in view close in front of the gate. The camera is level, so there is no way round
    the line."""
    fit = pose.fit(GATE[some], rays(TRUTH)[some], CAMERA, 5.0)
    np.testing.assert_allclose(fit.state, TRUTH, atol=1e-5)
    assert np.isfinite(fit.covariance).all()


def test_a_held_yaw_leaves_the_position():
    fit = pose.fit(GATE[1:3], rays(TRUTH)[1:3], CAMERA, 5.0, TRUTH[3])
    np.testing.assert_allclose(fit.state, TRUTH, atol=1e-6)
    assert fit.covariance.shape == (3, 3)


def test_one_wrong_point_does_not_throw_it():
    seen = rays(TRUTH)
    seen[7] += 0.15  # 150 px
    fit = pose.fit(GATE, seen, CAMERA, 4.0)
    assert np.hypot(*(fit.state - TRUTH)[:2]) < 0.03 and abs(fit.state[3] - TRUTH[3]) < 0.02


def test_noisier_or_farther_is_less_certain():
    near = pose.fit(GATE, rays(TRUTH), CAMERA, 10.0)
    far = pose.fit(GATE, rays(TRUTH + np.array([4.0, 0.0, 0.0, 0.0])), CAMERA, 10.0)
    assert far.covariance[0, 0] > 4.0 * near.covariance[0, 0]
    assert far.covariance[3, 3] > near.covariance[3, 3]
    clearer = pose.fit(GATE, rays(TRUTH), CAMERA, 5.0)
    np.testing.assert_allclose(4.0 * clearer.covariance, near.covariance, rtol=1e-6)


def test_the_covariance_is_the_scatter():
    rng, states = np.random.default_rng(1), []
    for _ in range(150):
        noisy = rays(TRUTH) + rng.normal(size=(12, 2)) * 3.0 / CAMERA.focal
        states.append(pose.fit(GATE, noisy, CAMERA, 3.0).state)
    claimed = np.sqrt(np.diag(pose.fit(GATE, rays(TRUTH), CAMERA, 3.0).covariance))
    np.testing.assert_allclose(np.std(states, axis=0), claimed, rtol=0.35)


@pytest.mark.parametrize(
    "points, seen",
    [
        (GATE[:1], rays(TRUTH)[:1]),
        (np.zeros((0, 3)), np.zeros((0, 2))),
        (GATE, np.full((12, 2), np.nan)),
        (np.zeros((6, 3)), np.zeros((6, 2))),
        (GATE, np.zeros((12, 2))),
    ],
    ids=["one", "none", "nan", "one place", "one ray"],
)
def test_what_does_not_fix_a_pose_gives_none(points, seen):
    assert pose.fit(points, seen, CAMERA, 5.0) is None


def test_angles_wrap():
    assert pose.wrap(np.pi + 0.1) == pytest.approx(-np.pi + 0.1)
    assert pose.wrap(-7.0) == pytest.approx(2.0 * np.pi - 7.0)
