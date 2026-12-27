"""What Perception takes and gives, as ROS messages."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import tf_transformations as tft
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
    from sub_vision.perception import PropEstimate
    from sub_vision.tracker import Measurement


def quaternion(rotation: np.ndarray) -> Quaternion:
    matrix = np.identity(4)
    matrix[:3, :3] = rotation
    x, y, z, w = tft.quaternion_from_matrix(matrix)
    return Quaternion(x=x, y=y, z=z, w=w)


def rotation_matrix(q: Quaternion) -> np.ndarray:
    return tft.quaternion_matrix((q.x, q.y, q.z, q.w))[:3, :3]


# The rows and columns of a message's covariance
XYZ = [0, 1, 2]
XYZ_YAW = [0, 1, 2, 5]


def _place(
    msg: PoseWithCovariance, at: np.ndarray, covariance: np.ndarray, axes: list[int]
) -> None:
    point = msg.pose.position
    point.x, point.y, point.z = at.tolist()
    msg.covariance.reshape(6, 6)[np.ix_(axes, axes)] = covariance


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
            covariance = to_camera @ of[i].covariance[:3, :3] @ view.rotation
            _place(msg.pose, to_camera @ (state[:3] - view.position), covariance, XYZ)
            msg.pose.pose.orientation = quaternion(to_camera @ rot_z(state[3]))
            msg.pose_valid = True
        out.detections.append(msg)
    return out


def prop_array(odom_frame: str, props: Iterable[PropEstimate]) -> PropArray:
    out = PropArray()
    for prop in props:
        msg = Prop(name=prop.name, id=int(prop.id), times_seen=int(prop.times_seen))
        msg.header.frame_id = odom_frame
        msg.header.stamp = Time(seconds=prop.stamp).to_msg()
        turned = msg.pose.pose.orientation
        _place(msg.pose, prop.pose[:3], prop.covariance, XYZ_YAW)
        turned.z, turned.w = math.sin(prop.pose[3] / 2.0), math.cos(prop.pose[3] / 2.0)
        msg.labels = [KeyValue(key=k, value=str(v)) for k, v in prop.labels.items()]
        out.props.append(msg)
    return out
