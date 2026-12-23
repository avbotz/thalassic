"""What Perception takes and gives, as ROS messages."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from diagnostic_msgs.msg import KeyValue
from geometry_msgs.msg import PoseWithCovariance, Quaternion
from rclpy.time import Time
from std_msgs.msg import Header
from vision_msgs.msg import ObjectHypothesisWithPose, Point2D

from sub_vision.detection import Detection, View
from sub_vision.pose import rot_z
from sub_vision_interfaces.msg import Detection as DetectionMsg
from sub_vision_interfaces.msg import DetectionArray, Prop, PropArray

if TYPE_CHECKING:
    from sub_vision.perception import Measurement, PropEstimate


def quaternion(rotation: np.ndarray) -> Quaternion:
    (a, b, c), (d, e, f), (g, h, i) = rotation
    # Each row is x, y, z, w times four times one of them. That one is not near zero in the largest:
    # w is for a camera that looks straight down, which is half a turn
    rows = np.array(
        [
            [1 + a - e - i, b + d, c + g, h - f],
            [b + d, 1 - a + e - i, f + h, c - g],
            [c + g, f + h, 1 - a - e + i, d - b],
            [h - f, c - g, d - b, 1 + a + e + i],
        ]
    )
    q = rows[np.argmax(np.diag(rows))]
    x, y, z, w = (q / np.linalg.norm(q)).tolist()
    return Quaternion(x=x, y=y, z=z, w=w)


def rotation_matrix(q: Quaternion) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _pose(
    position: np.ndarray, rotation: np.ndarray, covariance: np.ndarray, axes: Sequence[int]
) -> PoseWithCovariance:
    """``covariance`` is over ``axes`` of x, y, z, roll, pitch, yaw."""
    msg = PoseWithCovariance()
    point = msg.pose.position
    point.x, point.y, point.z = (float(v) for v in position)
    msg.pose.orientation = quaternion(rotation)
    full = np.zeros((6, 6))
    full[np.ix_(axes, axes)] = covariance
    msg.covariance = full.ravel()
    return msg


def detection_array(
    header: Header, view: View, detections: Sequence[Detection], measured: Iterable[Measurement]
) -> DetectionArray:
    """``header`` is the image's; ``measured`` is what ``Perception.process`` made of them."""
    of = {i: measurement for measurement in measured for i in measurement.detections}
    out = DetectionArray(header=header)
    for i, found in enumerate(detections):
        msg = DetectionMsg()
        msg.detection.header = header
        x1, y1, x2, y2 = (float(v) for v in found.box)
        box = msg.detection.bbox
        box.center.position.x, box.center.position.y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        box.size_x, box.size_y = x2 - x1, y2 - y1
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = found.label
        hypothesis.hypothesis.score = found.score
        msg.detection.results.append(hypothesis)
        if found.keypoints is not None:
            msg.keypoints = [Point2D(x=float(x), y=float(y)) for x, y, _ in found.keypoints]
            msg.keypoint_scores = [float(score) for *_, score in found.keypoints]
        if i in of:
            to_camera = view.rotation.T
            state = of[i].pose
            msg.pose = _pose(
                to_camera @ (state[:3] - view.position),
                to_camera @ rot_z(state[3]),
                to_camera @ of[i].covariance[:3, :3] @ view.rotation,
                range(3),
            )
            msg.pose_valid = True
        out.detections.append(msg)
    return out


def prop_array(odom_frame: str, props: Iterable[PropEstimate]) -> PropArray:
    out = PropArray()
    for prop in props:
        msg = Prop(name=prop.name, id=int(prop.id), times_seen=int(prop.times_seen))
        msg.header.frame_id = odom_frame
        msg.header.stamp = Time(nanoseconds=int(prop.stamp * 1e9)).to_msg()
        msg.pose = _pose(prop.pose[:3], rot_z(prop.pose[3]), prop.covariance, (0, 1, 2, 5))
        msg.labels = [KeyValue(key=k, value=str(v)) for k, v in prop.labels.items()]
        out.props.append(msg)
    return out
