"""sub_vision: both cameras' frames through the networks and Perception to vision/props."""

from __future__ import annotations

import json
import math
import os
import signal
import tempfile
import threading
import time
import traceback
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper, Updater
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Range
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from sub_control_interfaces.msg import PoseReset
from sub_description.floor import Floor
from sub_description.game import DEFAULT_GAME, load_game
from sub_mission_interfaces.msg import MissionStatus
from sub_vision import detector, look
from sub_vision.camera import Camera, Frame
from sub_vision.course import CourseMap
from sub_vision.detection import View
from sub_vision.messages import detection_array, prop_array, rotation_matrix
from sub_vision.models import CAMERAS, Config, Network, workspace_path
from sub_vision.perception import MAPPED, WRONG_MAP, Perception
from sub_vision.schedule import Schedule
from sub_vision_interfaces.msg import DetectionArray, Focus, PropArray

# Newest frame only: with sensor-data QoS's depth of 5 a slow node works through a stale backlog.
FRAME_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
# Deep enough that two in a row both arrive
LATCHED = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
# vision/props goes out this often [s] without frames, and never less than twice a second
PROPS_PERIOD = 0.3
# Odometry between the last sample of the old frame and the first of the new one means nothing [s]
RESET_MARGIN = 0.1
# A camera is silent, or blind, after this long [s], and a mission gone, which speaks every second
SILENT_AFTER, BLIND_AFTER, GONE_AFTER = 1.0, 5.0, 3.0
# A frame that takes this long [s] never ends, not even if it has to open every network again
STUCK_AFTER = 60.0
# Of a camera's images, by its camera_info, fewer than this arrive: too little shared memory
FEW_IMAGES = 0.8
DETECTIONS = {"front": "vision/detections", "down": "vision/detections_down"}

OK, WARN, ERROR = DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR


class VisionNode(Node):
    """Callbacks only store what comes in; one thread looks at the frames, so that none of them
    waits for a network."""

    def __init__(self, **options):
        super().__init__("sub_vision", **options)
        share = Path(get_package_share_directory("sub_vision"))
        self._game = load_game(self._fixed("game", DEFAULT_GAME))
        self._maps_dir = workspace_path(self._fixed("maps_dir", "maps"))
        model_dir = workspace_path(self._fixed("model_dir", "weights"))
        device = self._fixed("device", "auto")
        if device not in detector.DEVICES:
            raise ValueError(f"device '{device}' is not one of {detector.DEVICES}")
        config = Config.load(self._fixed("networks", str(share / "config" / "models.yaml")))
        self._cameras = {
            name: Camera(name, math.radians(self._fixed(f"{name}_camera.horizontal_fov", 0.0)))
            for name in CAMERAS
        }
        transports = {
            name: self._fixed(f"{name}_camera.image_transport", "raw") for name in CAMERAS
        }
        if bad := set(transports.values()) - {"raw", "compressed"}:
            raise ValueError(f"unsupported image_transport {bad} (raw|compressed)")
        self._gate_within = float(self._fixed("gate_within", 7.0))
        # What the next run begins with: the crew may choose another map for it, and says after the
        # coin flip where the gate is from the vehicle's heading at the release [rad], if it knows
        self._chosen = (
            self._load(self.declare_parameter("course_map", "").value),
            self.declare_parameter("start_heading", math.nan).value,
        )
        self._perception = self._blank(*self._chosen)
        # Their choice, for the process that launch starts if this one dies: it has the same parent,
        # and another launch's has not
        space = self.get_namespace().replace("/", "_")
        self._choice = Path(tempfile.gettempdir()) / f"sub_vision_{os.getppid()}{space}.json"

        # Before subscribing: opening and warming up takes seconds
        self._networks: list[Network] = []
        self._missing: list[str] = []
        for spec in config.networks:
            try:
                self._networks.append(
                    Network(spec, model_dir, device, config.providers, self.get_logger().warn)
                )
            except FileNotFoundError as error:
                self._missing.append(spec.file)
                self.get_logger().error(f"{error}: pixi run fetch-weights")
            if not self.context.ok():
                raise ExternalShutdownException()
        self._schedule = Schedule(self._networks, self._game)

        # Perception, the schedule and _valid_from
        self._lock = threading.Lock()
        self._props = self._perception.props()
        self._valid_from = 0  # [ns], when the pose was last zeroed
        self._ran = -math.inf  # monotonic [s], when the mission last said that it runs
        self._killed = self._saved = False  # and whether this run's map was written
        self._floor = Floor()
        # The cameras' frames, and notified of new ones
        self._arrival = threading.Condition()
        self._stopping = False
        self._looking_since = math.inf  # monotonic [s], when the worker began with a frame
        self._last_camera: Camera | None = None
        self._mapless: Perception | None = None  # the last one that was reported to have no map
        self._last_props = -math.inf

        namespace = self.get_namespace().strip("/")
        self._odom_frame = f"{namespace}/odom" if namespace else "odom"
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)

        self._detections_pub = {
            camera: self.create_publisher(DetectionArray, topic, qos_profile_sensor_data)
            for camera, topic in DETECTIONS.items()
        }
        self._props_pub = self.create_publisher(PropArray, "vision/props", 10)
        for name, camera in self._cameras.items():
            compressed = transports[name] == "compressed"
            # rclpy has no image_transport
            self.create_subscription(
                CompressedImage if compressed else Image,
                f"{name}_camera/image_raw{'/compressed' if compressed else ''}",
                self._guarded(partial(self._on_frame, camera)),
                FRAME_QOS,
            )
            self.create_subscription(
                CameraInfo,
                f"{name}_camera/camera_info",
                camera.calibrate,
                qos_profile_sensor_data,
            )
        for kind, topic, callback, qos in (
            (Focus, "vision/focus", self._on_focus, LATCHED),
            (PoseReset, "control/pose_reset", self._on_pose_reset, LATCHED),
            (MissionStatus, "mission/status", self._on_mission_status, LATCHED),
            (Bool, "kill_switch", self._on_kill_switch, LATCHED),
            (Range, "altitude", self._on_altitude, qos_profile_sensor_data),
        ):
            self.create_subscription(kind, topic, self._guarded(callback), qos)
        self.create_service(Trigger, "vision/save_map", self._save_map)
        self.add_on_set_parameters_callback(self._on_set_parameters)
        self._take_up()
        self.create_timer(PROPS_PERIOD / 2, self._guarded(self._on_timer))

        self._diagnostics = Updater(self, period=2.0)
        self._diagnostics.setHardwareID(namespace)
        for camera in self._cameras.values():
            self._report(f"{camera.name}_camera", partial(self._diagnose_camera, camera))
        for network in self._networks:
            self._report(network.name, partial(self._diagnose_network, network))
        self._report("networks", self._diagnose_networks)
        self._report("props", self._diagnose_props)

        self._worker = threading.Thread(target=self._work, name="look", daemon=True)
        self._worker.start()
        self.get_logger().info(
            "looking with " + ", ".join(f"{n.name} ({n.provider})" for n in self._networks)
        )

    def _fixed(self, name: str, default):
        """A parameter that only a restart can change."""
        return self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value

    def _take_up(self) -> None:
        """What was chosen before a crash, instead of what the launch began with."""
        if not self._choice.is_file():
            return
        try:
            kept = json.loads(self._choice.read_text())
            changes = [Parameter(name, value=value) for name, value in kept.items()]
            result = self.set_parameters_atomically(changes)
            if not result.successful:  # such as a map that is gone
                raise ValueError(result.reason)
            self.get_logger().warn(f"back after a crash, with what was chosen before it: {kept}")
        except Exception as error:
            self.get_logger().error(f"what was chosen before a crash is lost: {error}")

    @staticmethod
    def _load(course_map: str) -> CourseMap | None:
        """Raises OSError or ValueError if there is no such map."""
        return CourseMap.load(workspace_path(course_map)) if course_map else None

    def _blank(self, course: CourseMap | None, start_heading: float) -> Perception:
        """Raises ValueError if the map has props that the game has not."""
        perception = Perception(self._game, course, self._gate_within)
        perception.set_start_heading(start_heading)
        if perception.map_doubt:
            self.get_logger().warn(perception.map_doubt)
        return perception

    def _begin(self, blank: Perception) -> None:
        """Forgets all but the pool's depth. Under the lock."""
        blank.floor = self._perception.floor
        self._perception = blank
        self._props = blank.props(self._now() * 1e-9)

    def _guarded(self, callback):
        """An exception escaping a callback would end spin() and the node, or the worker's thread."""

        def guarded(*args):
            try:
                callback(*args)
            except Exception:
                if self.context.ok():  # else it is only that the program ends
                    self.get_logger().error(traceback.format_exc(), throttle_duration_sec=5.0)

        return guarded

    def _report(self, name: str, diagnose) -> None:
        """A task for /diagnostics, whose exceptions would end the node as well."""

        def task(stat: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
            try:
                diagnose(stat)
            except Exception as error:
                stat.summary(ERROR, f"no report: {error}")
            return stat

        self._diagnostics.add(name, task)

    # Callbacks, in the executor's thread

    def _on_frame(self, camera: Camera, message: Image | CompressedImage) -> None:
        with self._arrival:
            camera.receive(message, self._now(), time.monotonic())
            self._arrival.notify()

    def _on_focus(self, msg: Focus) -> None:
        with self._lock:
            unknown = self._schedule.focus_on(msg.props)
        if unknown := [name for name in unknown if name != "pinger"]:  # sub_acoustics finds that
            self.get_logger().warn(f"vision/focus names no prop of the game: {unknown}")

    def _on_pose_reset(self, msg: PoseReset) -> None:
        blank = None
        if msg.new_run:
            self._end_run()  # whose mission died, or it would have said so
            blank = self._blank(*self._chosen)
        with self._lock:
            self._valid_from = Time.from_msg(msg.header.stamp).nanoseconds + int(RESET_MARGIN * 1e9)
            if blank is not None:
                self._begin(blank)
            else:
                self._perception.reset((msg.x, msg.y, msg.yaw))
                self._props = self._perception.props(self._now() * 1e-9)
        self._publish_props()

    def _mission_runs(self) -> bool:
        return time.monotonic() - self._ran < GONE_AFTER

    def _on_mission_status(self, msg: MissionStatus) -> None:
        if msg.state == MissionStatus.WAITING and self._mission_runs():
            return  # sub_mission_restart's, about the release after this run
        if math.isfinite(msg.start_heading):  # the mission turns to it, whatever our parameter says
            with self._lock:
                self._perception.set_start_heading(msg.start_heading)
        if msg.state != MissionStatus.RUNNING:
            self._end_run()
        elif not self._killed:  # else its last word is still on the way
            self._ran = time.monotonic()

    def _on_kill_switch(self, msg: Bool) -> None:
        """A drive by hand ends with a kill, and nobody else says so."""
        if msg.data and not self._killed:
            self._end_run(killed=True)
        elif self._killed and not msg.data:
            self._saved = False
        self._killed = msg.data

    def _end_run(self, killed: bool = False) -> None:
        """Keeps what a mission's run found, or a drive by hand that was past our gate and more.
        Once: what is seen after a mission is over may be the way to the dock."""
        seen = {prop.name for prop in self._props if prop.times_seen}
        driven = "gate" in seen and any(name.startswith(MAPPED) for name in seen)
        if self._ran == -math.inf and not (killed and driven and not self._saved):
            return
        self._ran, self._saved = -math.inf, True
        saved = self._save_map(None, Trigger.Response())
        if saved.success:
            self.get_logger().info(saved.message)
        else:
            self.get_logger().warn(saved.message)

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
            self._perception.floor = self._floor.z
            self._perception.heard_dvl(Time.from_msg(msg.header.stamp).nanoseconds * 1e-9)

    def _save_map(self, _request, response: Trigger.Response) -> Trigger.Response:
        try:
            with self._lock:
                course = self._perception.course_map()
            text = yaml.safe_dump(course, sort_keys=False)
            path = self._maps_dir / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())  # the battery may be unplugged next
            response.success, response.message = True, f"saved the course map to {path}"
        except Exception as error:  # whoever asked is told
            response.message = f"no course map was saved: {error}"
        return response

    def _on_set_parameters(self, parameters) -> SetParametersResult:
        """Another map or heading is for the next run: that is now, unless a mission is running."""
        told = {parameter.name: parameter.value for parameter in parameters}
        names = "course_map", "start_heading"
        if told.keys() & set(names):
            course, heading = self._chosen
            try:
                if "course_map" in told:
                    course = self._load(told["course_map"])
                chosen = course, told.get("start_heading", heading)
                blank = self._blank(*chosen)
            except Exception as error:
                return SetParametersResult(successful=False, reason=str(error))
            self._chosen = chosen
            now = {name: told.get(name, self.get_parameter(name).value) for name in names}
            try:
                self._choice.write_text(json.dumps(now))
            except OSError as error:  # it is only for after a crash
                self.get_logger().error(f"a crash would lose this choice: {error}")
            if not self._mission_runs():
                with self._lock:
                    self._begin(blank)
        return SetParametersResult(successful=True)

    def _on_timer(self) -> None:
        if time.monotonic() - self._looking_since > STUCK_AFTER:
            # In a driver that does not return, which nothing can end but this. Launch starts it anew
            self.get_logger().fatal(f"stuck in a frame for {STUCK_AFTER:.0f} s: giving up")
            os._exit(1)
        if self._perception.map_refuted and self._mapless is not self._perception:
            self._mapless = self._perception  # this run's: the next has another
            self.get_logger().error(f"{WRONG_MAP}: going on without it")
        if time.monotonic() - self._last_props < PROPS_PERIOD * 0.75:
            return
        with self._lock:
            self._props = self._perception.props(self._now() * 1e-9)
        self._publish_props()

    # Looking, in the worker's thread

    def _work(self) -> None:
        look = self._guarded(self._look)
        while not self._stopping and self.context.ok():
            look()

    def _look(self) -> None:
        """At the next frame."""
        if not (taken := self._next()):
            return
        camera, frame = taken
        dropped = "failed"
        self._looking_since = time.monotonic()
        try:
            dropped = self._process(camera, frame)
        finally:
            self._looking_since = math.inf
            if dropped:
                camera.drop(dropped)
            else:
                camera.processed += 1
            if dropped in ("", "not needed"):
                camera.why, camera.last_attended = dropped, time.monotonic()

    def _next(self) -> tuple[Camera, Frame] | None:
        """Waits for a frame that can be placed: the front camera's first, unless it had the last
        turn. None once the node stops."""
        began = time.monotonic()
        with self._arrival:
            while not self._stopping:
                for camera in sorted(self._cameras.values(), key=lambda c: c is self._last_camera):
                    if frame := camera.next(self._has_pose, self._now()):
                        self._last_camera = camera
                        self._schedule.idle(time.monotonic() - began)
                        return camera, frame
                # Odometry does not notify: a frame that waits for it is looked at again
                waiting = any(camera.waiting for camera in self._cameras.values())
                self._arrival.wait(0.01 if waiting else 0.5)
        return None

    def _has_pose(self, frame: Frame) -> bool:
        try:
            return self._tf.can_transform(
                self._odom_frame, frame.message.header.frame_id, Time(nanoseconds=frame.time)
            )
        except Exception:  # its frame id or stamp is none at all
            return False

    def _process(self, camera: Camera, frame: Frame) -> str:
        """Returns why the frame was dropped, or nothing."""
        if frame.time < self._valid_from:
            return "before the pose reset"
        header = frame.message.header
        pose = self._tf.lookup_transform(
            self._odom_frame, header.frame_id, Time(nanoseconds=frame.time)
        ).transform
        size = camera.size(frame)
        matrix, distortion = camera.intrinsics(size)
        if matrix is None:
            return "no calibration"
        at = pose.translation
        view = View(
            camera.name,
            frame.time * 1e-9,
            rotation_matrix(pose.rotation),
            np.array([at.x, at.y, at.z]),
            matrix,
            distortion,
            size,
        )
        with self._lock:
            known = {p.name: (p.pose[:3], p.covariance[:3, :3]) for p in self._props}
            looks = self._schedule.plan(view, known)
            labels = self._schedule.labels(camera.name)
            floor = self._perception.floor
        if not looks:
            return "not needed"
        image, scale = camera.read(frame, look.reduction(looks, size))
        if scale == 1 and (image.shape[1], image.shape[0]) != size:
            return "size changed"
        floor = -self._game.pool_depth if floor is None else floor
        detections, looked_for, errors = look.detect(
            view, image, scale, looks, labels, self._game, floor
        )
        for error in errors:
            self.get_logger().error(f"a network failed: {error}", throttle_duration_sec=5.0)
        if len(errors) == len(looks):
            return "failed"

        with self._lock:
            if frame.time < self._valid_from:
                return "before the pose reset"
            measured = self._perception.process(
                view, detections, image if scale == 1 else None, looked_for
            )
            self._props = self._perception.props(self._now() * 1e-9)
        message = detection_array(header, view, detections, measured)
        self._detections_pub[camera.name].publish(message)
        self._publish_props()
        camera.ages.append((self._now() - frame.time) * 1e-9)
        return ""

    # Either thread

    def _now(self) -> int:
        return self.get_clock().now().nanoseconds

    def _publish_props(self) -> None:
        self._last_props = time.monotonic()
        self._props_pub.publish(prop_array(self._odom_frame, self._props))

    # /diagnostics

    def _diagnose_camera(self, camera: Camera, stat: DiagnosticStatusWrapper) -> None:
        now = time.monotonic()
        silent = now - camera.last_received
        blind = now - max(camera.last_attended, camera.appeared)
        problems = [camera.problem] if camera.problem else []
        if camera.clock.offset:
            problems.append(
                f"its clock is off by {-camera.clock.offset:+.1f} s: restart its driver"
            )
        if silent > SILENT_AFTER:
            stat.summary(ERROR, "no images" if math.isinf(silent) else f"silent for {silent:.0f} s")
        elif blind > BLIND_AFTER:
            why = camera.why or "too slow"
            stat.summary(ERROR, f"no frame processed for {blind:.0f} s: {why}")
        elif problems:
            # What it measures by its nominal field of view is less exact, but no reason to stay
            stat.summary(ERROR if camera.clock.offset else WARN, "; ".join(problems))
        elif (share := camera.arriving()) < FEW_IMAGES:
            stat.summary(WARN, f"only {share:.0%} of its images arrive")
        else:
            stat.summary(OK, camera.why or "looking")
        stat.add("received", str(camera.received))
        stat.add("processed", str(camera.processed))
        for reason, count in dict(camera.dropped).items():  # the worker adds to it
            stat.add(f"dropped: {reason}", str(count))
        if ages := list(camera.ages):
            stat.add("frame_age_p95_ms", f"{np.percentile(ages, 95) * 1e3:.0f}")

    def _diagnose_network(self, network: Network, stat: DiagnosticStatusWrapper) -> None:
        if network.error:
            stat.summary(ERROR, f"failing: {network.error}")
        elif network.degraded:
            stat.summary(ERROR, f"on the CPU (a reboot may bring the GPU back): {network.problem}")
        elif network.problem:
            stat.summary(WARN, network.problem)
        else:
            stat.summary(OK, network.provider)
        p50, p95 = np.percentile(list(network.seconds), (50, 95)) * 1e3
        stat.add("provider", network.provider)
        stat.add("p50_ms", f"{p50:.1f}")
        stat.add("p95_ms", f"{p95:.1f}")
        stat.add("failures", str(network.failures))

    def _diagnose_networks(self, stat: DiagnosticStatusWrapper) -> None:
        if self._missing:
            stat.summary(ERROR, f"missing {', '.join(self._missing)}: pixi run fetch-weights")
        else:
            stat.summary(OK, f"{len(self._networks)} networks")

    def _diagnose_props(self, stat: DiagnosticStatusWrapper) -> None:
        seen = [prop for prop in self._props if prop.times_seen]
        stat.summary(OK, f"{len(seen)} seen, {len(self._props) - len(seen)} from the course map")
        if doubt := self._perception.map_doubt:
            stat.summary(WARN, doubt)
        for prop in seen:
            stat.add(prop.name, str(prop.times_seen))
        for reason, count in dict(self._perception.skipped).items():
            stat.add(f"skipped: {reason}", str(count))

    def destroy_node(self) -> None:
        self._choice.unlink(missing_ok=True)
        self._stopping = True
        with self._arrival:
            self._arrival.notify()
        self._worker.join(timeout=10.0)
        if not self._worker.is_alive():
            for network in self._networks:
                network.close()
        super().destroy_node()


def spin(node: Node) -> None:
    """Until the shutdown. No exception ends a run, not even one from inside rclpy."""
    while node.context.ok():
        try:
            rclpy.spin(node)
        except Exception:
            if node.context.ok():
                node.get_logger().error(traceback.format_exc(), throttle_duration_sec=5.0)


def main(args=None):
    # rclpy's handler ends spin(). Python's would raise KeyboardInterrupt wherever it is, such as in
    # taking an image from rclpy, which makes another error of it
    signal.signal(signal.SIGINT, lambda *_: None)
    rclpy.init(args=args)
    node = None
    try:
        node = VisionNode()
        spin(node)
    except Exception:
        if rclpy.ok():  # else it was told to end while it started, which stops it anywhere
            raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
