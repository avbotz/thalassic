"""Only sub_vision's networks are simulated: its own code measures, tracks and maps."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass

import numpy as np
from builtin_interfaces.msg import Time as Stamp
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Range
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener

from sub_common.node import LATCHED, spin
from sub_control_interfaces.msg import PoseReset
from sub_description.game import load_game
from sub_description.vehicle import Transform, Vehicle, load_vehicle
from sub_mission_interfaces.msg import MissionStatus
from sub_sim.conditions import Conditions
from sub_sim.ros import RESET_MARGIN, Sample, listen, seconds
from sub_sim.simulated_detector import Camera, SimulatedDetector
from sub_sim.truth import FLIP, Errors, Truth, from_ned
from sub_vision.course import CourseMap
from sub_vision.detection import Detection, View
from sub_vision.messages import detection_array, prop_array, rotation_matrix
from sub_vision.perception import WRONG_MAP, Perception
from sub_vision_interfaces.msg import DetectionArray, PropArray

MAX_WAIT = 0.5  # [s]
PROPS_PERIOD = 0.3  # [s]
# [s] between two frames: what sub_vision manages, or the camera
PERIODS = {"front": 1 / 8, "down": 1 / 5}
DETECTION_TOPICS = {"front": "vision/detections", "down": "vision/detections_down"}


@dataclass(frozen=True)
class Eye:
    described: Camera
    real: Camera
    late: float  # [s]
    frame_id: str

    @classmethod
    def of(cls, vehicle: Vehicle, name: str, errors: Errors, rendered: bool) -> Eye:
        camera = Camera.of(vehicle, name)
        turned = [getattr(errors, f"{name}_{axis}") for axis in "xyz"]
        focal, late = getattr(errors, f"{name}_focal"), getattr(errors, f"{name}_late")
        if rendered:  # the simulator only turns its cameras
            focal = late = 0.0
        frame_id = vehicle.devices[f"{name}_camera"].frame
        return cls(camera, camera.off_by(*turned, focal), late, frame_id)


@dataclass(frozen=True)
class Frame:
    camera: Camera
    header: Header
    time: float  # [s]
    detections: list[Detection]


class SimPerception(Node):
    def __init__(self):
        super().__init__("sim_perception")
        truth = Truth.load(self._fixed("truth_file", ""))
        networks = Conditions.load(self._fixed("conditions", "ideal")).networks
        course_map = self._fixed("course_map", "")
        # Detections are then of the simulator's images, with their stamps
        self._rendered = self._fixed("rendered", False)

        vehicle, game, finds = load_vehicle(), load_game(truth.game), networks.labels()
        self._base_link = vehicle.pose("base_link", "base_link_ned").M
        self._odom_frame = vehicle.frame("odom")
        self._eyes = [Eye.of(vehicle, name, truth.errors, self._rendered) for name in PERIODS]
        self._latency = networks.quality.latency
        self._detector = SimulatedDetector(truth, game, networks.quality, truth.seed or 0, finds)
        self._looked_for = {camera: frozenset(labels) for camera, labels in finds.items()}
        self._perception = Perception(game, CourseMap.load(course_map) if course_map else None)

        self._now = 0.0
        self._poses: deque[tuple[float, Transform]] = deque(maxlen=100)
        self._due = dict.fromkeys(PERIODS, 0.0)
        self._pictures: deque[tuple[Eye, Stamp]] = deque()
        self._frames: deque[Frame] = deque()  # until the networks' latency is over
        self._valid_from = -math.inf
        self._last_props = -math.inf
        self._told_wrong_map = False
        self._start_heading = math.nan
        self._mission_runs = False

        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)
        self._detections_pubs = {
            camera: self.create_publisher(DetectionArray, topic, qos_profile_sensor_data)
            for camera, topic in DETECTION_TOPICS.items()
        }
        self._props_pub = self.create_publisher(PropArray, "vision/props", 10)
        self._subscribe(truth)

    def _fixed(self, name: str, default: str | bool) -> str | bool:
        return self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value

    def _subscribe(self, truth: Truth) -> None:
        listen(self, "sim/odometry", self._on_odometry, 50)
        for prop in truth.of("object"):
            listen(
                self,
                f"/sim/objects/{prop.name}/odometry",
                lambda thing, name=prop.name: self._detector.move(name, from_ned(thing.pose)),
                10,
            )
        for eye in self._eyes if self._rendered else ():
            self.create_subscription(
                CameraInfo,
                f"{eye.described.name}_camera/camera_info",
                lambda msg, eye=eye: self._take(eye, msg.header.stamp),
                qos_profile_sensor_data,
            )
        # What nobody sees becomes unsure while the DVL is silent
        self.create_subscription(
            Range,
            "altitude",
            lambda msg: self._perception.heard_dvl(seconds(msg.header.stamp)),
            qos_profile_sensor_data,
        )
        self.create_subscription(PoseReset, "control/pose_reset", self._on_pose_reset, LATCHED)
        self.create_subscription(MissionStatus, "mission/status", self._on_status, LATCHED)

    def _on_pose_reset(self, msg: PoseReset) -> None:
        self._valid_from = seconds(msg.header.stamp) + RESET_MARGIN
        if msg.new_run:
            self._perception.reset()
            self._perception.set_start_heading(self._start_heading)
        else:
            self._perception.reset((msg.x, msg.y, msg.yaw))
        self._publish_props()

    def _on_status(self, msg: MissionStatus) -> None:
        if msg.state == MissionStatus.WAITING:
            self._start_heading = msg.start_heading
            if self._mission_runs:
                return
        self._mission_runs = msg.state == MissionStatus.RUNNING
        self._perception.set_start_heading(msg.start_heading)

    def _on_odometry(self, vehicle: Sample) -> None:
        self._now = vehicle.t
        self._poses.append((self._now, Transform(FLIP @ vehicle.pose.M @ self._base_link)))
        if not self._rendered:
            stamp = Time(nanoseconds=round(self._now * 1e9)).to_msg()
            for eye in self._eyes:
                self._take(eye, stamp)
        while self._pictures and seconds(self._pictures[0][1]) <= self._now:
            self._detect(*self._pictures.popleft(), vehicle.turning)
        while self._frames and self._frames[0].time + self._latency <= self._now:
            if not self._process(self._frames[0]) and self._now - self._frames[0].time < MAX_WAIT:
                break
            self._frames.popleft()
        if self._now - self._last_props >= PROPS_PERIOD:
            self._publish_props()

    def _take(self, eye: Eye, stamp: Stamp) -> None:
        name, t = eye.described.name, seconds(stamp)
        if t >= self._due[name]:
            self._due[name] = max(self._due[name] + PERIODS[name], t + PERIODS[name] / 2)
            self._pictures.append((eye, stamp))

    def _detect(self, eye: Eye, stamp: Stamp, turning: float) -> None:
        t = seconds(stamp)
        detections = self._detector.detect(eye.real, self._pose_at(t - eye.late), t, turning)
        header = Header(stamp=stamp, frame_id=eye.frame_id)
        self._frames.append(Frame(eye.described, header, t, detections))

    def _pose_at(self, t: float) -> Transform:
        """Interpolates the matrices, as it hardly turns in the 20 ms between two samples."""
        after = bisect_left(self._poses, t, key=lambda sample: sample[0])
        (t0, a), (t1, b) = self._poses[max(after - 1, 0)], self._poses[after]
        part = (t - t0) / (t1 - t0) if t0 < t < t1 else 1.0
        return Transform(a.M + part * (b.M - a.M))

    def _process(self, frame: Frame) -> bool:
        if frame.time < self._valid_from:
            return True
        stamp, camera = Time.from_msg(frame.header.stamp), frame.camera
        if not self._tf.can_transform(self._odom_frame, frame.header.frame_id, stamp):
            return False
        pose = self._tf.lookup_transform(self._odom_frame, frame.header.frame_id, stamp).transform
        at = pose.translation
        view = View(
            camera.name,
            frame.time,
            rotation_matrix(pose.rotation),
            np.array([at.x, at.y, at.z]),
            camera.matrix,
            np.zeros(5),
            (camera.width, camera.height),
        )
        measured = self._perception.process(
            view, frame.detections, looked_for=self._looked_for[camera.name]
        )
        self._detections_pubs[camera.name].publish(
            detection_array(frame.header, view, frame.detections, measured)
        )
        self._publish_props()
        return True

    def _publish_props(self) -> None:
        self._last_props = self._now
        if self._perception.map_refuted and not self._told_wrong_map:
            self.get_logger().error(f"{WRONG_MAP}: going on without it")
        self._told_wrong_map = self._perception.map_refuted
        self._props_pub.publish(prop_array(self._odom_frame, self._perception.props(self._now)))


def main():
    spin(SimPerception)


if __name__ == "__main__":
    main()
