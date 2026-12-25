from types import SimpleNamespace

import numpy as np
import pytest
from std_msgs.msg import Header

from sub_vision.detection import Detection, View
from sub_vision.messages import detection_array, prop_array, quaternion, rotation_matrix
from sub_vision.pose import rot_z

AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
DOWN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


@pytest.mark.parametrize("mount", [np.eye(3), AHEAD, DOWN], ids=["level", "ahead", "down"])
@pytest.mark.parametrize("yaw", [0.0, 0.4, -0.4, 1.5708, 3.1416, -3.0])
def test_rotations_there_and_back(mount, yaw):
    """A camera that looks straight down is turned by half a turn, whatever its yaw."""
    rotation = rot_z(yaw) @ mount
    np.testing.assert_allclose(rotation_matrix(quaternion(rotation)), rotation, atol=1e-9)


def test_a_detection_has_the_pose_that_was_made_of_it():
    view = View(
        "down", 1.0, rot_z(0.4) @ DOWN, np.array([1.0, 2.0, -0.5]), np.eye(3), np.zeros(5), (64, 48)
    )
    box = np.array([10.0, 20.0, 30.0, 60.0])
    corners = np.array([[10.0, 20.0, 0.9], [30.0, 20.0, 0.1], [30.0, 60.0, 0.9], [10.0, 60.0, 0.9]])
    detections = [Detection("sos", 0.8, box), Detection("path", 0.7, box, corners)]
    pose, covariance = np.array([1.0, 2.0, -1.7, 1.0]), np.diag([0.01, 0.04, 0.09, 0.1])
    path = SimpleNamespace(pose=pose, covariance=covariance, detections=(1,))
    message = detection_array(Header(frame_id="down_camera_optical"), view, detections, [path])
    first, second = message.detections
    assert not first.pose_valid and not first.keypoints
    assert second.pose_valid and second.keypoint_scores == pytest.approx([0.9, 0.1, 0.9, 0.9])
    assert (second.keypoints[1].x, second.keypoints[1].y) == (30.0, 20.0)
    at = second.pose.pose.position
    assert (at.x, at.y, at.z) == pytest.approx((0.0, 0.0, 1.2))  # straight below
    in_odom = view.rotation @ rotation_matrix(second.pose.pose.orientation)
    np.testing.assert_allclose(in_odom, rot_z(1.0), atol=1e-9)
    # Seen along odom's z, the camera's axis
    assert second.pose.covariance[14] == pytest.approx(0.09)
    assert np.trace(second.pose.covariance.reshape(6, 6)) == pytest.approx(0.14)


def test_a_prop_is_upright():
    prop = SimpleNamespace(
        name="gate", id=2, pose=np.array([1.0, 2.0, 3.0, -2.0]), covariance=np.arange(16.0).reshape(4, 4),
        times_seen=7, stamp=5.25, labels={"layout": "v2"},
    )  # fmt: skip
    [message] = prop_array("sub/odom", [prop]).props
    assert (message.header.stamp.sec, message.header.stamp.nanosec) == (5, 250_000_000)
    np.testing.assert_allclose(
        rotation_matrix(message.pose.pose.orientation), rot_z(-2.0), atol=1e-9
    )
    covariance = message.pose.covariance.reshape(6, 6)
    np.testing.assert_array_equal(covariance[np.ix_((0, 1, 2, 5), (0, 1, 2, 5))], prop.covariance)
    assert not covariance[3:5].any() and not covariance[:, 3:5].any()
