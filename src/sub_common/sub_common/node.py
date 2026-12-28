"""How the Python nodes run."""

import signal
from collections.abc import Callable

import rclpy
from rclpy.experimental import EventsExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

# Deep enough that a kill and its release both arrive.
LATCHED = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def spin(make: Callable[[], Node], args=None) -> None:
    # rclpy's own handler ends spin(). Python's would raise KeyboardInterrupt in the middle of a
    # callback.
    signal.signal(signal.SIGINT, lambda *_: None)
    rclpy.init(args=args)
    node = None
    try:
        node = make()
        # The default executor spends most of its time waiting, at hundreds of small messages a second.
        executor = EventsExecutor()
        executor.add_node(node)
        executor.spin()
    except Exception:
        if rclpy.ok():  # else the shutdown is what raised it
            raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
