"""How the Python nodes run."""

import signal
from collections.abc import Callable

import rclpy
from rclpy.experimental import EventsExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

LATCHED = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def spin(make: Callable[[], Node], args=None) -> None:
    # rclpy's own handler ends spin(). Python's would raise KeyboardInterrupt within a callback.
    signal.signal(signal.SIGINT, lambda *_: None)
    rclpy.init(args=args)
    node = None
    try:
        node = make()
        executor = EventsExecutor()
        executor.add_node(node)
        executor.spin()
    except Exception:
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
