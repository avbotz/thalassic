"""What sub_sim's nodes have in common."""

import signal
from collections.abc import Callable

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.experimental import EventsExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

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


def spin(make: Callable[[], Node]) -> None:
    """A node's main(). An exception ends it, unlike those on the vehicle: a run that was half judged
    or half seen must not look like any other."""
    # rclpy's handler ends spin(). Python's would raise KeyboardInterrupt in the middle of anything
    signal.signal(signal.SIGINT, lambda *_: None)
    rclpy.init()
    node = None
    try:
        node = make()
        # Hundreds of small messages a second: with the default one, waiting for them is most of the
        # work
        executor = EventsExecutor()
        executor.add_node(node)
        executor.spin()
    except Exception:
        if rclpy.ok():  # else it was told to end, which stops it anywhere
            raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
