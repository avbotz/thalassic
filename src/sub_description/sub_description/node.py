"""A Python node's main()."""

import signal
from collections.abc import Callable

import rclpy
from rclpy.experimental import EventsExecutor
from rclpy.node import Node


def spin(make: Callable[[], Node], args=None) -> None:
    """Until the shutdown. An exception ends the node: launch starts it again, or in the simulator
    ends the run."""
    # rclpy's handler ends spin(). Python's would raise KeyboardInterrupt in the middle of anything
    signal.signal(signal.SIGINT, lambda *_: None)
    rclpy.init(args=args)
    node = None
    try:
        node = make()
        # With the default one, waiting for hundreds of small messages a second is most of the work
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
