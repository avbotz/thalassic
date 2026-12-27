"""One of sub_sim's nodes and the topics around it: the simulator's, the vehicle's and the mission's. All in one
process and in lockstep with simulated time. A Pilot can fly in front of it as in front of a referee."""

import contextlib
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from pilot import VEHICLE
from rclpy.executors import SingleThreadedExecutor, TimeoutException
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Bool, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from sub_control_interfaces.msg import PoseReset
from sub_description.vehicle import Transform
from sub_mission_interfaces.msg import MissionStatus
from sub_sim.truth import Truth, at

os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "OFF"
LATCHED = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
FLIP = np.diag((1.0, -1.0, -1.0))  # the simulator's world has y to the right and z down
CAMERAS = ("front_camera", "down_camera")


class Executor(SingleThreadedExecutor):
    def settle(self) -> None:
        """Runs callbacks until there is nothing left to do. Within a process, what is published has
        arrived when publish() returns."""
        idle = False
        while not idle:
            idle = True
            with contextlib.suppress(TimeoutException):
                while True:
                    callback, *_ = self.wait_for_ready_callbacks(timeout_sec=0)
                    callback()
                    callback.result()  # raises what the callback raised
                    idle = False


class World:
    """`parameters` are the node's, but for its truth file, which goes into `folder`."""

    def __init__(self, make_node, truth: Truth, folder, **parameters):
        self.truth = truth
        truth.save(folder / "truth.json")
        given = {"truth_file": folder / "truth.json", **parameters}
        arguments = [part for name, value in given.items() for part in ("-p", f"{name}:={value}")]
        rclpy.init(args=["--ros-args", *arguments])
        self.executor = Executor()
        self.node = rclpy.create_node("world")
        self.under_test = make_node()
        self.executor.add_node(self.node)
        self.executor.add_node(self.under_test)
        self._listens_to = {s.topic_name for s in self.under_test.subscriptions}
        self._publishers = {}
        # The pool frame in odom, as the vehicle estimates it
        self.odom = truth.start_frame.inverse()
        self.time = 0.0
        self.scores = self.hear(String, "sim/score", LATCHED)
        self._estimated: TransformStamped | None = None
        self._tf = TransformBroadcaster(self.node)
        self._static_tf = StaticTransformBroadcaster(self.node)
        frames = [f"{camera}_optical" for camera in CAMERAS]
        self._static_tf.sendTransform(
            [self._transform(VEHICLE.pose(frame), "base_link", frame) for frame in frames]
        )

    def close(self) -> None:
        self.executor.shutdown()
        self.under_test.destroy_node()
        self.node.destroy_node()

    # Topics

    def hear(self, kind, topic: str, qos=10) -> list:
        heard = []
        self.node.create_subscription(kind, topic, heard.append, qos)
        self._meet()
        return heard

    def say(self, topic: str, msg, qos=LATCHED) -> None:
        """If the node listens to it."""
        if topic not in self._publishers:
            self._publishers[topic] = self.node.create_publisher(type(msg), topic, qos)
            self._meet()
        if self._publishers[topic].topic_name in self._listens_to:
            self._publishers[topic].publish(msg)

    def _meet(self) -> None:
        """Waits until the two nodes' publishers and subscriptions have found each other."""
        nodes, deadline = (self.node, self.under_test), time.monotonic() + 10.0
        for one, other in (nodes, nodes[::-1]):
            for publisher in one.publishers:
                subscribed = {s.topic_name for s in other.subscriptions}
                while publisher.topic_name in subscribed and not publisher.get_subscription_count():
                    assert time.monotonic() < deadline, f"nobody hears {publisher.topic_name}"
                    time.sleep(0.001)
        self.executor.settle()

    # What a Pilot tells its judge

    def vehicle(self, t: float, pose: Transform) -> None:
        self.time, self.pose = t, pose
        self.say("sim/odometry", self._drawn(pose, t), 100)
        estimate = self.odom @ pose
        self.say("odometry/filtered", self._odometry(estimate, t), 10)
        if self._estimated:  # it is a sample behind the simulator
            self._tf.sendTransform(self._estimated)
        self._estimated = self._transform(estimate, "odom", "base_link")
        self.executor.settle()

    def torpedo(self, i: int, t: float, pose: Transform) -> None:
        self.say(f"sim/torpedo_{i}/odometry", self._drawn(pose, t), 200)

    def marker(self, i: int, t: float, position: np.ndarray) -> None:
        self.say(f"sim/dropper_ball_{i}/odometry", self._drawn(at(*position), t), 100)

    def object(self, name: str, t: float, position: np.ndarray) -> None:
        self.say(f"/sim/objects/{name}/odometry", self._drawn(at(*position), t), 20)

    def kill_switch(self, _, killed: bool) -> None:
        self.say("kill_switch", Bool(data=killed))
        self.executor.settle()

    def mission(self, state: int, role="SURVEY", **values) -> None:
        self.say("mission/status", MissionStatus(state=state, role=role, **values))
        self.executor.settle()

    def pose_reset(self, origin: Transform | None = None) -> Transform:
        """As sub_control does it: odom now begins at `origin` of the old one, or for a new run where
        the vehicle is. Gives the old frame in the new one."""
        msg = PoseReset(new_run=origin is None)
        msg.header.stamp = self.stamp()
        if origin is None:
            x, y, _ = self.pose.xyz
            origin = self.odom @ at(x, y, 0.0, self.pose.rpy[2])
        msg.x, msg.y, _ = origin.xyz
        msg.yaw = origin.rpy[2]
        self.odom = origin.inverse() @ self.odom
        self.say("control/pose_reset", msg)
        self.executor.settle()
        return origin.inverse()

    def report(self) -> dict:
        self.executor.settle()
        return json.loads(self.scores[-1].data)

    # Messages

    def stamp(self, t: float | None = None):
        return Time(nanoseconds=round((self.time if t is None else t) * 1e9)).to_msg()

    def _odometry(self, pose: Transform, t: float) -> Odometry:
        msg = Odometry()
        msg.header.stamp = self.stamp(t)
        msg.header.frame_id, msg.child_frame_id = VEHICLE.frame("odom"), VEHICLE.frame("base_link")
        _fill(msg.pose.pose.position, msg.pose.pose.orientation, pose.M)
        return msg

    def _drawn(self, pose: Transform, t: float) -> Odometry:
        """As the simulator has it, whose meshes have x to the right, y back and z down."""
        ahead, left, up = pose.M[:3, :3].T
        matrix = np.identity(4)
        matrix[:3, :3] = FLIP @ np.column_stack([-left, -ahead, -up])
        matrix[:3, 3] = FLIP @ pose.xyz
        return self._odometry(Transform(matrix), t)

    def _transform(self, pose: Transform, parent: str, child: str) -> TransformStamped:
        msg = TransformStamped()
        msg.header.stamp = self.stamp()
        msg.header.frame_id, msg.child_frame_id = VEHICLE.frame(parent), VEHICLE.frame(child)
        _fill(msg.transform.translation, msg.transform.rotation, pose.M)
        return msg


def _fill(position, orientation, matrix: np.ndarray) -> None:
    position.x, position.y, position.z = matrix[:3, 3].tolist()
    axis = cv2.Rodrigues(matrix[:3, :3])[0][:, 0]  # as long as the angle
    angle = math.hypot(*axis)
    x, y, z = (axis * np.sinc(angle / math.tau) / 2).tolist()
    orientation.x, orientation.y, orientation.z, orientation.w = x, y, z, math.cos(angle / 2)
