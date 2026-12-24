"""sim_perception: stands in for sub_vision when there are no cameras.

Only the networks are simulated (simulated_detector.py). Their detections go through sub_vision's
own measuring, tracking and mapping, and are placed in odom by the vehicle's estimated pose on /tf
and by its cameras as its description has them. So what odometry gets wrong reaches the mission as
it would on the vehicle, and so does a camera that is not quite as described (conditions.py).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Range
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener

from sub_control_interfaces.msg import PoseReset
from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_mission_interfaces.msg import MissionStatus
from sub_sim.conditions import Conditions
from sub_sim.ros import LATCHED, seconds, spin, transform
from sub_sim.simulated_detector import Camera, SimulatedDetector
from sub_sim.truth import Truth, from_ned, vehicle_pose
from sub_vision.course import CourseMap
from sub_vision.detection import Detection, View
from sub_vision.messages import detection_array, prop_array, rotation_matrix
from sub_vision.perception import WRONG_MAP, Perception
from sub_vision_interfaces.msg import DetectionArray, PropArray

# As sub_vision's [s]: how long a frame waits for its pose, how often vision/props goes out without
# frames, and how much of the odometry after a reset means nothing
MAX_WAIT, PROPS_PERIOD, RESET_MARGIN = 0.5, 0.3, 0.1


@dataclass(frozen=True)
class Eye:
    """A camera as the vehicle's description has it, by which its frames are read; the one that
    takes them; and how long before its stamp a frame is taken [s]."""

    described: Camera
    real: Camera
    late: float


@dataclass(frozen=True)
class Frame:
    camera: Camera
    header: Header  # as its image's
    time: float  # [s]
    detections: list[Detection]


class SimPerception(Node):
    """Keeps time by the stamps on sim/odometry, which saves it from following /clock."""

    def __init__(self):
        super().__init__("sim_perception")

        def fixed(name: str, default):
            """What a run is made with. Setting it later would be answered with success, and change
            nothing."""
            return self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value

        truth = Truth.load(fixed("truth_file", ""))
        self._vehicle = load_vehicle(fixed("robot_name", "marlin_v3"))
        game = load_game(truth.game)
        given = {name: fixed(name, "") for name in ("quality", "networks")}
        networks = Conditions.load(fixed("conditions", "ideal"), given).networks
        finds, self._quality = networks.labels(fixed("keypoints", False)), networks.quality
        self._detector = SimulatedDetector(truth, game, self._quality, truth.seed or 0, finds)
        self._looked_for = {camera: frozenset(labels) for camera, labels in finds.items()}
        self._eyes, self._periods = [], {}
        for name, rate in (("front", 8.0), ("down", 5.0)):  # what sub_vision manages, or the camera
            rate = fixed(f"{name}_rate", rate)
            if not rate > 0.0:
                raise ValueError(f"{name}_rate must be positive, not {rate}")
            self._periods[name] = 1.0 / rate
            camera = Camera.of(self._vehicle, name)
            *off, late = (getattr(truth.errors, f"{name}_{k}") for k in (*"xyz", "focal", "late"))
            self._eyes.append(Eye(camera, camera.off_by(*off), late))
        course_map = fixed("course_map", "")
        self._perception = Perception(game, CourseMap.load(course_map) if course_map else None)
        # The gate's bearing from the vehicle's heading at the release [rad], as sub_vision's
        self._start_heading = self.declare_parameter("start_heading", math.nan).value
        self._perception.set_start_heading(self._start_heading)
        self._mission_runs = False
        self.add_on_set_parameters_callback(self._on_parameters)

        self._now = 0.0
        self._poses: deque[tuple[float, Transform]] = deque(maxlen=100)  # the last 2 s
        self._due = dict.fromkeys(self._periods, 0.0)
        self._frames: deque[Frame] = deque()  # waiting for the networks' latency and their pose
        self._valid_from = -math.inf  # since when odom is what it is now
        self._last_props = -math.inf
        self._mapless = False  # said so of this run

        self._odom_frame = self._vehicle.frame("odom")
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)
        self._detections_pubs = {
            camera: self.create_publisher(DetectionArray, topic, qos_profile_sensor_data)
            for camera, topic in (
                ("front", "vision/detections"),
                ("down", "vision/detections_down"),
            )
        }
        self._props_pub = self.create_publisher(PropArray, "vision/props", 10)
        self.create_subscription(Odometry, "sim/odometry", self._on_odometry, 50)
        for prop in truth.of("object"):
            self.create_subscription(
                Odometry,
                f"/sim/objects/{prop.name}/odometry",
                lambda msg, name=prop.name: self._detector.move(
                    name, from_ned(transform(msg.pose.pose))
                ),
                10,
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

    def _on_parameters(self, parameters: list[Parameter]) -> SetParametersResult:
        """Another heading is for the next run: that is now, unless a mission is running."""
        for parameter in parameters:
            if parameter.name == "start_heading":
                self._start_heading = parameter.value
                if not self._mission_runs:
                    self._perception.set_start_heading(self._start_heading)
        return SetParametersResult(successful=True)

    def _on_pose_reset(self, msg: PoseReset) -> None:
        self._valid_from = seconds(msg.header.stamp) + RESET_MARGIN
        if msg.new_run:
            self._perception.reset()
            self._perception.set_start_heading(self._start_heading)
        else:
            self._perception.reset((msg.x, msg.y, msg.yaw))
        self._publish_props()

    def _on_status(self, msg: MissionStatus) -> None:
        if msg.state == MissionStatus.WAITING and self._mission_runs:
            return  # sub_mission_restart's, about the release after this run
        self._mission_runs = msg.state == MissionStatus.RUNNING
        if math.isfinite(msg.start_heading):  # the mission turns to it, whatever our parameter says
            self._perception.set_start_heading(msg.start_heading)

    def _on_odometry(self, msg: Odometry) -> None:
        now = self._now = seconds(msg.header.stamp)
        self._poses.append((now, vehicle_pose(self._vehicle, transform(msg.pose.pose))))
        rates = msg.twist.twist.angular
        turning = math.hypot(rates.x, rates.y, rates.z)
        for eye in self._eyes:
            camera = eye.described
            if now < self._due[camera.name]:
                continue
            period = self._periods[camera.name]
            self._due[camera.name] = max(self._due[camera.name] + period, now + period / 2)
            frame = self._vehicle.devices[f"{camera.name}_camera"].frame
            # Where it was when the frame was taken, to the next sample
            pose = next(pose for t, pose in self._poses if t >= now - eye.late)
            detections = self._detector.detect(eye.real, pose, now, turning)
            self._frames.append(
                Frame(camera, Header(stamp=msg.header.stamp, frame_id=frame), now, detections)
            )
        while self._frames and self._frames[0].time + self._quality.latency <= now:
            if not self._look(self._frames[0]) and now - self._frames[0].time < MAX_WAIT:
                break  # until odometry has reached it
            self._frames.popleft()
        if now - self._last_props >= PROPS_PERIOD:
            self._publish_props()

    def _look(self, frame: Frame) -> bool:
        """False if the pose at its time is not known yet."""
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
        if self._perception.map_refuted and not self._mapless:
            self.get_logger().error(f"{WRONG_MAP}: going on without it")
        self._mapless = self._perception.map_refuted
        self._props_pub.publish(prop_array(self._odom_frame, self._perception.props(self._now)))


def main():
    spin(SimPerception)


if __name__ == "__main__":
    main()
