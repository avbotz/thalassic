"""Between ROS's messages and what the rest of the package works on."""

from __future__ import annotations

import array
import signal
import traceback
from collections.abc import Callable

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMessage
from diagnostic_msgs.msg import KeyValue
from rclpy.node import Node
from rclpy.time import Time

from sub_acoustics.detector import Block, Ping
from sub_acoustics.locator import PINGER_HEIGHT_SIGMA, Estimate
from sub_acoustics_interfaces.msg import HydrophoneBlock
from sub_acoustics_interfaces.msg import Ping as PingMessage
from sub_vision_interfaces.msg import Prop


def seconds(stamp: TimeMessage) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def time_message(stamp: float) -> TimeMessage:
    return Time(nanoseconds=round(stamp * 1e9)).to_msg()


def block_message(block: Block, frame: str) -> HydrophoneBlock:
    message = HydrophoneBlock()
    message.header.stamp = time_message(block.stamp)
    message.header.frame_id = frame
    message.first_sample = block.first_sample
    message.sample_rate = float(block.sample_rate)
    message.channels = block.samples.shape[1]
    # Taken as it is; a list would be checked number by number
    message.data = array.array("h", block.samples.astype(np.int16).tobytes())
    return message


def block(message: HydrophoneBlock) -> Block:
    if not message.channels or len(message.data) % message.channels:
        raise ValueError(f"{len(message.data)} samples do not make {message.channels} channels")
    samples = np.asarray(message.data, dtype=np.int16).reshape(-1, message.channels)
    stamp = seconds(message.header.stamp)
    return Block(message.first_sample, stamp, message.sample_rate, samples)


def ping_message(ping: Ping, frame: str) -> PingMessage:
    message = PingMessage()
    message.header.stamp = time_message(ping.stamp)
    message.header.frame_id = frame
    message.frequency, message.snr, message.fit = ping.frequency, ping.snr, ping.fit
    message.direction.x, message.direction.y, message.direction.z = ping.direction.tolist()
    message.covariance = ping.covariance.ravel().tolist()
    message.phases = ping.phases.tolist()
    return message


def prop_message(pinger: Estimate, z: float, stamp: float, frame: str) -> Prop:
    message = Prop(name="pinger", id=pinger.id, times_seen=pinger.times_heard)
    message.header.stamp = time_message(stamp)
    message.header.frame_id = frame
    position, orientation = message.pose.pose.position, message.pose.pose.orientation
    position.x, position.y, position.z = *pinger.place.position.tolist(), z
    orientation.z, orientation.w = float(np.sin(pinger.yaw / 2.0)), float(np.cos(pinger.yaw / 2.0))
    covariance = np.zeros((6, 6))
    covariance[:2, :2] = pinger.place.covariance
    covariance[2, 2] = PINGER_HEIGHT_SIGMA**2
    covariance[5, 5] = pinger.yaw_variance
    message.pose.covariance = covariance.ravel().tolist()
    if pinger.at is not None:
        message.labels = [KeyValue(key="at", value=pinger.at)]
    return message


def run(node_type: Callable[[], Node], args=None) -> None:
    """A node's main(). Once it has started, no exception ends it before the shutdown."""
    # rclpy's handler ends spin(). Python's would raise KeyboardInterrupt wherever it is
    signal.signal(signal.SIGINT, lambda *_: None)
    rclpy.init(args=args)
    node = None
    try:
        node = node_type()
        while rclpy.ok():
            try:
                rclpy.spin(node)
            except Exception:
                if rclpy.ok():
                    node.get_logger().error(traceback.format_exc(), throttle_duration_sec=5.0)
    except Exception:
        if rclpy.ok():  # else it was told to end while it started, which stops it anywhere
            raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
