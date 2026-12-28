"""Both cameras' frames through the networks and Perception to vision/props."""

from __future__ import annotations

import math
import os
import threading
import time
import traceback
from datetime import datetime
from functools import partial, wraps
from pathlib import Path

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
from diagnostic_updater import DiagnosticStatusWrapper, Updater
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Range
from std_msgs.msg import Bool, Header
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from sub_common.node import LATCHED, spin
from sub_control_interfaces.msg import PoseReset
from sub_description.game import DEFAULT_GAME, load_game
from sub_mission_interfaces.msg import MissionStatus
from sub_vision import detector, diagnostics, look
from sub_vision.camera import NOT_NEEDED, Arrivals, Camera
from sub_vision.course import CourseMap, kind_of
from sub_vision.detection import CAMERAS, Detection, View
from sub_vision.floor import Floor
from sub_vision.laid_map import MAPPED_KINDS
from sub_vision.messages import detection_array, prop_array, rotation_matrix
from sub_vision.models import MAX_FAILURES_IN_A_ROW, Config, Network, workspace_path
from sub_vision.perception import WRONG_MAP, Perception
from sub_vision.runs import Runs
from sub_vision.schedule import Schedule
from sub_vision_interfaces.msg import DetectionArray, Focus, PropArray

# A depth of 5 (sensor-data QoS) makes a slow node work through a stale backlog
FRAME_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
PROPS_PERIOD = 0.3  # [s]
RESET_MARGIN = 0.1  # [s]
DETECTIONS = {"front": "vision/detections", "down": "vision/detections_down"}
FAILED = "failed"
BEFORE_THE_RESET = "before the pose reset"


class VisionNode(Node):
    """Callbacks only store what comes in; one thread looks, as networks are slow."""

    def __init__(self, **options):
        super().__init__("sub_vision", **options)
        self._worker: threading.Thread | None = None
        self._game = load_game(self._fixed("game", DEFAULT_GAME))
        self._maps_dir = workspace_path(self._fixed("maps_dir", "maps"))
        model_dir = workspace_path(self._fixed("model_dir", "weights"))
        device = self._fixed("device", "auto")
        if device not in detector.DEVICES:
            raise ValueError(f"device '{device}' is not one of {detector.DEVICES}")
        self._cameras = [
            Camera(name, math.radians(self._fixed(f"{name}_camera.horizontal_fov", 0.0)))
            for name in CAMERAS
        ]
        self._gate_within = float(self._fixed("gate_within", 7.0))
        # The crew's choices are for the next run
        self._course = self._load(self.declare_parameter("course_map", "").value)
        self._start_heading = math.nan  # [rad]
        self._perception = self._blank(self._course)
        self._runs = Runs()

        self._networks, self._missing = self._open_networks(model_dir, device)
        self._schedule = Schedule(self._networks, self._game)

        self._lock = threading.Lock()  # of Perception, the schedule and _valid_from
        self._props = self._perception.props()
        self._valid_from = 0  # [ns]
        self._floor = Floor()
        self._arrivals = Arrivals(self._cameras, self._now)
        self._reported: Perception | None = None
        self._last_props = -math.inf  # monotonic [s]

        namespace = self.get_namespace().strip("/")
        self._odom_frame = f"{namespace}/odom" if namespace else "odom"
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)
        self._connect()
        self._diagnose(namespace)

        self._worker = threading.Thread(target=self._work, name="look", daemon=True)
        self._worker.start()
        self.get_logger().info(
            "looking with " + ", ".join(f"{n.name} ({n.provider})" for n in self._networks)
        )

    def _fixed(self, name: str, default):
        return self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value

    def _open_networks(self, model_dir: Path, device: str) -> tuple[list[Network], list[str]]:
        share = Path(get_package_share_directory("sub_vision"))
        config = Config.load(share / "config" / "models.yaml")
        networks, missing = [], []
        for spec in config.networks:
            try:
                networks.append(
                    Network(spec, model_dir, device, config.providers, self.get_logger().warning)
                )
            except FileNotFoundError as error:
                missing.append(spec.file)
                self.get_logger().error(f"{error}: pixi run fetch-weights")
            if not self.context.ok():
                raise ExternalShutdownException()
        return networks, missing

    def _connect(self) -> None:
        self._detections_pub = {
            camera: self.create_publisher(DetectionArray, topic, qos_profile_sensor_data)
            for camera, topic in DETECTIONS.items()
        }
        self._props_pub = self.create_publisher(PropArray, "vision/props", 10)
        subscriptions = [
            (Focus, "vision/focus", self._on_focus, LATCHED),
            (PoseReset, "control/pose_reset", self._on_pose_reset, LATCHED),
            (MissionStatus, "mission/status", self._on_mission_status, LATCHED),
            (Bool, "kill_switch", self._on_kill_switch, LATCHED),
            (Range, "altitude", self._on_altitude, qos_profile_sensor_data),
        ]
        for camera in self._cameras:
            topic, on_frame = f"{camera.name}_camera", partial(self._arrivals.put, camera)
            subscriptions += [
                (Image, f"{topic}/image_raw", on_frame, FRAME_QOS),
                (CameraInfo, f"{topic}/camera_info", camera.calibrate, qos_profile_sensor_data),
            ]
        for kind, topic, callback, qos in subscriptions:
            self.create_subscription(kind, topic, self._guarded(callback), qos)
        self.create_service(Trigger, "vision/save_map", self._on_save_map)
        self.add_on_set_parameters_callback(self._on_set_parameters)
        self.create_timer(PROPS_PERIOD / 2, self._guarded(self._on_timer))

    def _diagnose(self, hardware_id: str) -> None:
        self._diagnostics = Updater(self, period=2.0)
        self._diagnostics.setHardwareID(hardware_id)
        reports = {f"{c.name}_camera": partial(diagnostics.of_camera, c) for c in self._cameras}
        reports |= {n.name: partial(diagnostics.of_network, n) for n in self._networks}
        reports["networks"] = partial(diagnostics.of_networks, self._networks, self._missing)
        reports["props"] = lambda stat: diagnostics.of_props(self._props, self._perception, stat)
        for name, report in reports.items():
            self._diagnostics.add(name, partial(self._report, report))

    @staticmethod
    def _report(report, stat: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
        try:
            report(stat)
        except Exception as error:
            stat.summary(diagnostics.ERROR, f"no report: {error}")
        return stat

    def _guarded(self, callback):
        """An exception would end the node, or the worker's thread."""

        @wraps(callback)  # rclpy looks at a callback's parameters
        def guarded(*args):
            try:
                callback(*args)
            except Exception:
                if self.context.ok():
                    self.get_logger().error(traceback.format_exc(), throttle_duration_sec=5.0)

        return guarded

    # Runs, in the executor's thread

    @staticmethod
    def _load(course_map: str) -> CourseMap | None:
        return CourseMap.load(workspace_path(course_map)) if course_map else None

    def _blank(self, course: CourseMap | None) -> Perception:
        perception = Perception(self._game, course, self._gate_within)
        perception.set_start_heading(self._start_heading)
        return perception

    def _begin(self, blank: Perception) -> None:
        """Under the lock."""
        blank.floor = self._perception.floor
        self._perception = blank
        self._props = blank.props(self._now() * 1e-9)

    def _on_pose_reset(self, msg: PoseReset) -> None:
        blank = None
        if msg.new_run:
            if self._runs.end():
                self._keep_map()
            blank = self._blank(self._course)
        with self._lock:
            self._valid_from = Time.from_msg(msg.header.stamp).nanoseconds + int(RESET_MARGIN * 1e9)
            if blank is not None:
                self._begin(blank)
            else:
                self._perception.reset((msg.x, msg.y, msg.yaw))
                self._props = self._perception.props(self._now() * 1e-9)
        self._publish_props()

    def _on_mission_status(self, msg: MissionStatus) -> None:
        if msg.state == MissionStatus.WAITING:
            self._start_heading = msg.start_heading
            if self._runs.is_mission_running:
                return
        with self._lock:
            self._perception.set_start_heading(msg.start_heading)
        if self._runs.hear_mission(is_running=msg.state == MissionStatus.RUNNING):
            self._keep_map()

    def _on_kill_switch(self, msg: Bool) -> None:
        seen = {kind_of(prop.name) for prop in self._props if prop.times_seen}
        has_driven = "gate" in seen and not seen.isdisjoint(MAPPED_KINDS)
        if self._runs.hear_kill_switch(msg.data, has_driven):
            self._keep_map()

    def _on_set_parameters(self, parameters) -> SetParametersResult:
        """Another map is for the next run: now, unless a mission is running."""
        told = {parameter.name: parameter.value for parameter in parameters}
        if "course_map" in told:
            try:
                course = self._load(told["course_map"])
                blank = self._blank(course)
            except Exception as error:
                return SetParametersResult(successful=False, reason=str(error))
            self._course = course
            if not self._runs.is_mission_running:
                with self._lock:
                    self._begin(blank)
        return SetParametersResult(successful=True)

    def _on_save_map(self, _request, response: Trigger.Response) -> Trigger.Response:
        try:
            path = self._write_map()
            response.success, response.message = True, f"saved the course map to {path}"
        except Exception as error:
            response.message = f"no course map was saved: {error}"
        return response

    def _keep_map(self) -> None:
        saved = self._on_save_map(None, Trigger.Response())
        log = self.get_logger()
        if saved.success:
            log.info(saved.message)
        else:
            log.warning(saved.message)

    def _write_map(self) -> Path:
        with self._lock:
            course = self._perception.course_map()
        path = self._maps_dir / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as file:
            file.write(yaml.safe_dump(course, sort_keys=False))
            file.flush()
            os.fsync(file.fileno())  # the battery may be unplugged next
        return path

    # Other callbacks, in the executor's thread

    def _on_focus(self, msg: Focus) -> None:
        with self._lock:
            unknown = self._schedule.focus_on(msg.props)
        if unknown:
            self.get_logger().warning(f"vision/focus names no prop of the game: {unknown}")

    def _on_altitude(self, msg: Range) -> None:
        if not msg.min_range <= msg.range <= msg.max_range:
            return
        frame = msg.header.frame_id
        if not self._tf.can_transform(self._odom_frame, frame, Time()):
            return
        dvl = self._tf.lookup_transform(self._odom_frame, frame, Time()).transform
        at = dvl.translation
        self._floor.measure((at.x, at.y, at.z), rotation_matrix(dvl.rotation)[2, 2], msg.range)
        with self._lock:
            if self._floor.z is not None:
                self._perception.floor = self._floor.z
            self._perception.heard_dvl(Time.from_msg(msg.header.stamp).nanoseconds * 1e-9)

    def _on_timer(self) -> None:
        if not self._worker.is_alive():
            self.context.try_shutdown()  # launch starts it again, with its networks
            return
        if self._perception.map_refuted and self._reported is not self._perception:
            self._reported = self._perception
            self.get_logger().error(f"{WRONG_MAP}: going on without it")
        if time.monotonic() - self._last_props < PROPS_PERIOD * 0.75:
            return
        with self._lock:
            self._props = self._perception.props(self._now() * 1e-9)
        self._publish_props()

    # Looking, in the worker's thread

    def _work(self) -> None:
        look_at_next = self._guarded(self._look_at_next)
        while not self._arrivals.is_stopped and self.context.ok():
            look_at_next()
            if self._is_broken():
                return

    def _is_broken(self) -> bool:
        for network in self._networks:
            if network.failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                failed = f"{network.name} failed {network.failures_in_a_row} times in a row"
                self.get_logger().fatal(f"giving up, {failed}: {network.error}")
                return True
        return False

    def _look_at_next(self) -> None:
        began = time.monotonic()
        if (taken := self._arrivals.take(self._has_pose)) is None:
            return
        self._schedule.idle(time.monotonic() - began)
        camera, frame = taken
        dropped = FAILED
        try:
            dropped = self._look_at(camera, frame)
        finally:
            camera.attend(dropped)

    def _has_pose(self, frame: Image) -> bool:
        header = frame.header
        try:
            return self._tf.can_transform(
                self._odom_frame, header.frame_id, Time.from_msg(header.stamp)
            )
        except Exception:
            return False

    def _look_at(self, camera: Camera, frame: Image) -> str:
        if self._is_before_the_reset(frame.header):
            return BEFORE_THE_RESET
        if (view := self._view_of(camera, frame)) is None:
            return "no calibration"
        with self._lock:
            known = {p.name: (p.pose[:3], p.covariance[:3, :3]) for p in self._props}
            looks = self._schedule.plan(view, known)
            floor = self._perception.floor
        if not looks:
            # Foxglove waits for the detections of every picture
            self._detections_pub[camera.name].publish(DetectionArray(header=frame.header))
            return NOT_NEEDED
        image = camera.read(frame)
        labels = self._schedule.labels(camera.name)
        detections, looked_for, errors = look.detect(view, image, looks, labels, self._game, floor)
        for error in errors:
            self.get_logger().error(f"a network failed: {error}", throttle_duration_sec=5.0)
        if len(errors) == len(looks):
            return FAILED
        if not self._take_in(frame.header, view, image, detections, looked_for):
            return BEFORE_THE_RESET
        camera.ages.append(self._now() * 1e-9 - view.stamp)
        return ""

    def _is_before_the_reset(self, header: Header) -> bool:
        return Time.from_msg(header.stamp).nanoseconds < self._valid_from

    def _view_of(self, camera: Camera, frame: Image) -> View | None:
        header, size = frame.header, (frame.width, frame.height)
        stamp = Time.from_msg(header.stamp)
        pose = self._tf.lookup_transform(self._odom_frame, header.frame_id, stamp).transform
        matrix, distortion = camera.intrinsics(size)
        if matrix is None:
            return None
        at = pose.translation
        return View(
            camera.name,
            stamp.nanoseconds * 1e-9,
            rotation_matrix(pose.rotation),
            np.array([at.x, at.y, at.z]),
            matrix,
            distortion,
            size,
        )

    def _take_in(
        self,
        header: Header,
        view: View,
        image: np.ndarray,
        detections: list[Detection],
        looked_for: frozenset[str],
    ) -> bool:
        with self._lock:
            if self._is_before_the_reset(header):
                return False
            measured = self._perception.process(view, detections, image, looked_for)
            message = detection_array(header, view, detections, measured)
            self._detections_pub[view.camera].publish(message)
            self._props = self._perception.props(self._now() * 1e-9)
        self._publish_props()
        return True

    # Either thread

    def _now(self) -> int:
        return self.get_clock().now().nanoseconds

    def _publish_props(self) -> None:
        self._last_props = time.monotonic()
        self._props_pub.publish(prop_array(self._odom_frame, self._props))

    def destroy_node(self) -> None:
        if self._worker is not None:
            self._stop_looking()
        super().destroy_node()

    def _stop_looking(self) -> None:
        self._arrivals.stop()
        self._worker.join(timeout=10.0)
        if not self._worker.is_alive():
            for network in self._networks:
                network.close()


def main():
    spin(VisionNode)


if __name__ == "__main__":
    main()
