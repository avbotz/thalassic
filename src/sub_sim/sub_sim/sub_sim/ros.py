"""What sub_sim's nodes have in common."""

import math
import struct
from collections.abc import Callable
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

from sub_description.node import spin as spin
from sub_description.vehicle import Transform
from sub_vision.messages import rotation_matrix

# Deep enough that two in a row both arrive
LATCHED = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def transform(pose: Pose) -> Transform:
    matrix, p = np.identity(4), pose.position
    matrix[:3, :3] = rotation_matrix(pose.orientation)
    matrix[:3, 3] = p.x, p.y, p.z
    return Transform(matrix)


class Sample(NamedTuple):
    t: float  # [s]
    pose: Transform
    turning: float  # [rad/s]


def sample(odometry: bytes) -> Sample:
    """What the simulator's nodes want of a serialized Odometry. rclpy takes 20 times as long to make
    a message of it, and they get hundreds a second."""
    body = memoryview(odometry)[4:]
    sec, nanosec, length = struct.unpack_from("<iII", body)
    child = 12 + -(-length // 4) * 4
    [length] = struct.unpack_from("<I", body, child)
    numbers = -(-(child + 4 + length) // 8) * 8  # after both frames' names
    x, y, z, *q = struct.unpack_from("<7d", body, numbers)
    matrix = np.identity(4)
    matrix[:3, :3] = rotation_matrix(SimpleNamespace(**dict(zip("xyzw", q, strict=True))))
    matrix[:3, 3] = x, y, z
    rates = struct.unpack_from("<3d", body, numbers + 8 * (7 + 36 + 3))
    return Sample(sec + nanosec * 1e-9, Transform(matrix), math.hypot(*rates))


def listen(node: Node, topic: str, heard: Callable[[Sample], None], depth: int) -> None:
    """To an Odometry topic."""
    node.create_subscription(Odometry, topic, lambda msg: heard(sample(msg)), depth, raw=True)
