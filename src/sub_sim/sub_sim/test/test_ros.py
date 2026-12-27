"""What sub_sim's nodes have in common: how they read the simulator's odometry, and how they end."""

import subprocess
import sys
import textwrap

import pytest
import tf_transformations as tft
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from rclpy.time import Time

from sub_sim.ros import sample


def test_an_odometry_is_read_as_rclpy_reads_it():
    """Whatever the length of the frames' names, which come before the numbers."""
    message = Odometry()
    message.header.stamp = Time(nanoseconds=437_020_000_001).to_msg()
    p, q, w = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist.angular
    p.x, p.y, p.z, w.x, w.y, w.z = 1.5, -2.25, 3.125, 0.3, 0.0, -0.4
    q.x, q.y, q.z, q.w = tft.quaternion_from_euler(0.1, -0.2, 2.5)
    for length in range(9):
        message.header.frame_id, message.child_frame_id = "f" * length, "c" * (length // 2)
        t, pose, turning = sample(serialize_message(message))
        assert t == pytest.approx(437.020000001, abs=1e-9)
        assert pose.xyz == (1.5, -2.25, 3.125)
        assert pose.rpy == pytest.approx((0.1, -0.2, 2.5))
        assert turning == pytest.approx(0.5)


def test_a_signal_ends_a_node_between_two_messages():
    """Not in the middle of one: Python's own handler would raise KeyboardInterrupt wherever it is."""
    code = """
        import os, signal, time
        from rclpy.node import Node
        from std_msgs.msg import String
        from sub_sim.ros import spin

        class Busy(Node):
            def __init__(self):
                super().__init__("busy")
                self.out = self.create_publisher(String, "topic", 10)
                self.create_subscription(String, "topic", self.on_message, 10)
                self.create_timer(0.05, lambda: self.out.publish(String()))

            def on_message(self, _):
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.1)
                print("done with the message", flush=True)

        spin(Busy)
        print("ended", flush=True)
    """
    command = [sys.executable, "-c", textwrap.dedent(code)]
    ended = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert (ended.returncode, ended.stderr) == (0, "")
    said = ended.stdout.splitlines()
    assert "done with the message" in said and said[-1] == "ended"
