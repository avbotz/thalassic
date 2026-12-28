import math
from collections.abc import Callable
from typing import NamedTuple

import tf_transformations as tft
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from rclpy.node import Node

from sub_description.vehicle import Transform

RESET_MARGIN = 0.1  # [s] the odometry right after a pose reset means nothing


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def transform(pose: Pose) -> Transform:
    p, q = pose.position, pose.orientation
    matrix = tft.quaternion_matrix((q.x, q.y, q.z, q.w))
    matrix[:3, 3] = p.x, p.y, p.z
    return Transform(matrix)


class Sample(NamedTuple):
    t: float  # [s]
    pose: Transform
    turning: float  # [rad/s]


def listen(node: Node, topic: str, heard: Callable[[Sample], None], depth: int) -> None:
    def on_odometry(msg: Odometry) -> None:
        rates = msg.twist.twist.angular
        turning = math.hypot(rates.x, rates.y, rates.z)
        heard(Sample(seconds(msg.header.stamp), transform(msg.pose.pose), turning))

    node.create_subscription(Odometry, topic, on_odometry, depth)
