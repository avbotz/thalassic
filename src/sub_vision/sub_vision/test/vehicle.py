"""The real sub_vision node aboard: the vehicle publishes what its cameras, its EKF and its DVL do,
in simulated time and one picture at a time. Tests act and look only through topics, services and
parameters, as the crew and the mission do."""

from __future__ import annotations

import array
import contextlib
import math
import threading
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import cv2
import networks
import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import Quaternion, TransformStamped
from pool import CAMERAS, MARLIN, Course, pixels
from rcl_interfaces.msg import SetParametersResult
from rcl_interfaces.srv import SetParametersAtomically
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.experimental import EventsExecutor
from rclpy.parameter import (
    Parameter,
    parameter_dict_from_yaml_file,
    parameter_value_to_python,
)
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock as ClockMsg
from sensor_msgs.msg import CameraInfo, Image, Range
from std_msgs.msg import Bool, Header
from std_srvs.srv import Trigger
from swim import Laws, Swim
from tf2_ros import TransformBroadcaster
from tf_transformations import quaternion_from_matrix, quaternion_matrix

from sub_control_interfaces.msg import PoseReset
from sub_description.node import LATCHED
from sub_mission_interfaces.msg import MissionStatus
from sub_vision import detector
from sub_vision.detection import Detection, View
from sub_vision.models import Config
from sub_vision.perception import PropEstimate
from sub_vision.vision_node import VisionNode
from sub_vision_interfaces.msg import DetectionArray, Focus, PropArray

PACKAGE = Path(__file__).resolve().parents[1]
SHIPPED = PACKAGE.parents[1] / "sub_bringup" / "config" / "sub_vision.yaml"
NAMESPACE = MARLIN.name
YAWED = [0, 1, 2, 5]  # x, y, z and yaw of a message's covariance
WATER, ORANGE = (110, 170, 190), (230, 110, 30)
LEAN = 0.2  # [rad] of the DVL
detector.CPU_THREADS = 1  # four for each of seven tiny networks only take memory


def stamp_of(seconds: float) -> TimeMsg:
    return Time(nanoseconds=round(seconds * 1e9)).to_msg()


def estimates(message: PropArray) -> list[PropEstimate]:
    """As Perception has them."""
    out = []
    for prop in message.props:
        at, q = prop.pose.pose.position, prop.pose.pose.orientation
        assert q.x == q.y == 0.0 and prop.header.frame_id == f"{NAMESPACE}/odom"
        covariance = np.reshape(prop.pose.covariance, (6, 6))
        assert not covariance[3:5].any() and not covariance[:, 3:5].any()  # it stands upright
        pose = np.array([at.x, at.y, at.z, 2.0 * np.arctan2(q.z, q.w)])
        pose[3] = np.arctan2(np.sin(pose[3]), np.cos(pose[3]))
        stamp = Time.from_msg(prop.header.stamp).nanoseconds * 1e-9
        labels = {label.key: label.value for label in prop.labels}
        own = covariance[np.ix_(YAWED, YAWED)]
        out.append(PropEstimate(prop.name, pose, own, prop.times_seen, stamp, prop.id, labels))
    return out


class Vehicle(Swim):
    """Swims as ``Swim`` does, but its pictures go to the node, and the props come back from
    there."""

    def __init__(
        self,
        folder: Path,
        *courses: Course,
        errors=None,
        seed=0,
        needs=("gate",),
        calibrated=True,
        answers=CAMERAS,
        **parameters,
    ):
        super().__init__(*courses, errors=errors, seed=seed)
        self.folder, self.time = folder, 100.0
        for spec in Config.load(PACKAGE / "config" / "models.yaml").networks:
            networks.save(folder / spec.file, spec)
        self.pictures = {name: self._picture(camera) for name, camera in self.cameras.items()}
        self.water = {c: np.full_like(pixels, WATER) for c, (_, pixels) in self.pictures.items()}
        self.detections: dict[str, DetectionArray] = {}  # the last ones, by camera
        self.published: list[PropArray] = []
        self._due = 0  # so many props messages have to be there once those after a picture are
        self.diagnostics: dict[str, DiagnosticStatus] = {}
        self.views: dict[str, View] = {}  # the last ones
        self.has_odometry, self.is_calibrated = True, calibrated
        self.answers = answers  # the cameras whose pictures the node can use
        self._join()
        self.need(*needs)
        self.start(**parameters)

    def _join(self) -> None:
        """Everything that the node hears and says. It has the default context, which ends with
        it."""
        self.context = rclpy.Context()
        rclpy.init(context=self.context)
        self.ros = rclpy.create_node("vehicle", namespace=NAMESPACE, context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.ros)
        make = self.ros.create_publisher
        self.clock = make(ClockMsg, "/clock", 10)
        self.tf = TransformBroadcaster(self.ros)
        self.images = {c: make(Image, f"{c}_camera/image_raw", 1) for c in self.cameras}
        self.infos = {c: make(CameraInfo, f"{c}_camera/camera_info", 1) for c in self.cameras}
        self.altitude = make(Range, "altitude", 1)
        self.mission = make(MissionStatus, "mission/status", LATCHED)
        self.focus = make(Focus, "vision/focus", LATCHED)
        self.resets = make(PoseReset, "control/pose_reset", LATCHED)
        self.kill_switch = make(Bool, "kill_switch", LATCHED)
        # Those that are ready together are taken in this order: the detections before their props
        hear = self.ros.create_subscription
        for name, topic in (("front", "vision/detections"), ("down", "vision/detections_down")):
            hear(DetectionArray, topic, partial(self._on_detections, name), qos_profile_sensor_data)
        hear(PropArray, "vision/props", self.published.append, 10)
        hear(DiagnosticArray, "/diagnostics", self._on_diagnostics, 10)
        client = self.ros.create_client
        self.save_map = client(Trigger, "vision/save_map")
        self.setter = client(SetParametersAtomically, "sub_vision/set_parameters_atomically")

    @staticmethod
    def _picture(camera) -> tuple[Image, np.ndarray]:
        """A message to publish again and again, and its pixels as red, green and blue."""
        width, height = camera.size
        message = Image(width=width, height=height, step=3 * width)
        message.data = array.array("B", bytes(3 * width * height))
        message.header.frame_id = f"{NAMESPACE}/{camera.name}_camera_optical"
        message.encoding = {"front": "rgb8", "down": "bgr8"}[camera.name]
        rows = np.frombuffer(message.data, np.uint8).reshape(height, width, 3)
        return message, rows if camera.name == "front" else rows[..., ::-1]

    # --- The node

    def start(self, start_heading=math.nan, **parameters) -> None:
        """With the parameters that the vehicle ships with, but for these, and the gate's bearing as
        the crew told the mission."""
        self.expect_run(start_heading)
        shipped = parameter_dict_from_yaml_file(str(SHIPPED), use_wildcard=True)
        values = {name: parameter_value_to_python(p.value) for name, p in shipped.items()}
        for name in self.cameras:
            fov = MARLIN.devices[f"{name}_camera"].camera.horizontal_fov
            values[f"{name}_camera.horizontal_fov"] = fov
        folders = {"model_dir": str(self.folder), "maps_dir": str(self.folder / "maps")}
        values |= {"use_sim_time": True, "device": "cpu"} | folders | parameters
        overrides = [Parameter(name, value=value) for name, value in values.items()]
        rclpy.init()
        self.node = VisionNode(namespace=NAMESPACE, parameter_overrides=overrides)
        self._spinning = threading.Thread(target=self._spin, daemon=True)
        self._spinning.start()
        self.laws = Laws()
        self.until(lambda: self.setter.service_is_ready() and self.save_map.service_is_ready())
        # Everybody has found everybody once a picture from the release has come through
        for camera in self.answers:
            view = self.cameras[camera].view(np.array([0.0, 0.0, -1.1, 0.0]), self.time)
            self.until(
                lambda view=view: self.is_answered(view), partial(self.expose, view, []), 0.1
            )
            self.time += 0.1

    def _spin(self) -> None:
        executor = EventsExecutor()
        executor.add_node(self.node)
        with contextlib.suppress(ExternalShutdownException):
            executor.spin()

    def stop(self) -> None:
        rclpy.try_shutdown()  # which the node may have done
        self._spinning.join()
        self.node.destroy_node()

    def close(self) -> None:
        self.stop()
        self.ros.destroy_node()
        rclpy.shutdown(context=self.context)

    # --- The crew and the mission

    def need(self, *props: str) -> None:
        """The mission does: they are looked for in every picture."""
        self.focus.publish(Focus(props=props))

    def call(self, client, request):
        future = client.call_async(request)
        self.until(future.done)
        return future.result()

    def set(self, **parameters) -> SetParametersResult:
        """All of them or none."""
        messages = [Parameter(k, value=v).to_parameter_msg() for k, v in parameters.items()]
        return self.call(self.setter, SetParametersAtomically.Request(parameters=messages)).result

    def expect_run(self, start_heading: float) -> None:
        """sub_mission_restart says it of the next release."""
        self.mission.publish(
            MissionStatus(state=MissionStatus.WAITING, start_heading=start_heading)
        )

    def maps(self) -> list[Path]:
        """Those that were written, the oldest first."""
        return sorted((self.folder / "maps").glob("*.yaml"))

    def begin_at(self, x: float, y: float, yaw: float, new_run=False) -> None:
        """sub_control moves the odom frame there."""
        self.odometry.begin_at(x, y, yaw)
        self.time += 0.2  # until odometry is sure of itself
        self.resets.publish(
            PoseReset(
                header=Header(stamp=stamp_of(self.time - 0.15)), new_run=new_run, x=x, y=y, yaw=yaw
            )
        )

    # --- Time

    def until(self, done, do=lambda: None, every=1.0) -> None:
        """It comes about, by doing something again and again: what is large may get lost."""
        began, times = time.monotonic(), 0
        while not done():
            passed = time.monotonic() - began
            assert passed < 10.0, "it did not happen"
            if passed >= times * every:
                do()
                times += 1
            self.executor.spin_once(timeout_sec=0.01)

    def wait(self, seconds: float) -> None:
        """Nothing comes from the cameras meanwhile."""
        for _ in range(round(seconds / 0.25)):
            self.time += 0.25
            self.clock.publish(ClockMsg(clock=stamp_of(self.time)))
            self.listen()

    def listen(self, seconds=0.02) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0.0:
            self.executor.spin_once(timeout_sec=left)

    # --- What comes in and goes out

    def take_in(self, view: View, found: list[Detection]) -> None:
        self.until(lambda: self.is_answered(view), lambda: self.expose(view, found))

    def show(self, camera: str, base: np.ndarray) -> View:
        """A picture taken from there. Whether it is ever looked at nobody waits for."""
        view = self.believed(self.cameras[camera].view(base, self.time))
        self.expose(view, self.report(view, self.networks.look(view)))
        return view

    def is_answered(self, view: View) -> bool:
        last = self.detections.get(view.camera)
        return last is not None and last.header.stamp == stamp_of(view.stamp)

    def expose(self, view: View, found: list[Detection]) -> None:
        self.views[view.camera] = view
        self.clock.publish(ClockMsg(clock=stamp_of(view.stamp)))
        if self.is_calibrated:
            width, height = view.size
            info = CameraInfo(width=width, height=height, distortion_model="plumb_bob")
            info.k, info.d = view.matrix.ravel(), [0.0] * 5
            self.infos[view.camera].publish(info)
        if self.has_odometry:
            self.sense(view)
        self._draw(view, found)
        self.images[view.camera].publish(self.pictures[view.camera][0])

    def _draw(self, view: View, found: list[Detection]) -> None:
        message, pixels_rgb = self.pictures[view.camera]
        message.header.stamp = stamp_of(view.stamp)
        np.copyto(pixels_rgb, self.water[view.camera])
        for thing in (thing for thing in self.networks.things if thing.label == "path"):
            outline, ahead = pixels(thing.outline, view)
            if ahead.min() > 0.15:  # whose corners are looked for in the picture itself
                corners = outline.round().astype(np.int32)
                marker = cv2.fillConvexPoly(np.zeros(view.size[::-1], np.uint8), corners, 1)
                pixels_rgb[marker > 0] = ORANGE
        networks.write(pixels_rgb, [replace(d, score=0.9) for d in found])

    def sense(self, view: View) -> None:
        """What the EKF and the DVL say at the time of a picture. The DVL looks down, a little
        askew."""
        down = cv2.Rodrigues(np.array([0.0, LEAN, 0.0]))[0] @ np.diag([1.0, -1.0, -1.0])
        frames = {f"{view.camera}_camera_optical": view.rotation, "dvl_link": down}
        self.tf.sendTransform(
            [transform(view.stamp, name, view.position, turn) for name, turn in frames.items()]
        )
        altitude = Range(min_range=0.05, max_range=50.0)
        altitude.header = Header(stamp=stamp_of(view.stamp), frame_id=f"{NAMESPACE}/dvl_link")
        altitude.range = float(view.position[2] - self.course.floor) / math.cos(LEAN)
        self.altitude.publish(altitude)

    def _on_detections(self, camera: str, message: DetectionArray) -> None:
        self.detections[camera] = message
        self._due = len(self.published) + bool(message.detections)

    def told(self) -> list[PropEstimate]:
        self.until(lambda: self.published and len(self.published) >= self._due)
        return estimates(self.published[-1])

    def dropped(self, camera: str, why: str) -> int:
        """How many of its pictures, by what the diagnostics said last."""
        said = self.diagnostics.get(f"{camera}_camera", DiagnosticStatus()).values
        return sum(int(value.value) for value in said if value.key == f"dropped: {why}")

    def _on_diagnostics(self, message: DiagnosticArray) -> None:
        self.diagnostics |= {s.name.split(": ")[-1]: s for s in message.status}


def matrix_of(q: Quaternion) -> np.ndarray:
    return quaternion_matrix((q.x, q.y, q.z, q.w))[:3, :3]


def transform(stamp: float, frame: str, at, rotation: np.ndarray) -> TransformStamped:
    out = TransformStamped(child_frame_id=f"{NAMESPACE}/{frame}")
    out.header = Header(stamp=stamp_of(stamp), frame_id=f"{NAMESPACE}/odom")
    where, turned = out.transform.translation, out.transform.rotation
    where.x, where.y, where.z = map(float, at)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    turned.x, turned.y, turned.z, turned.w = quaternion_from_matrix(matrix)
    return out
