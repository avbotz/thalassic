import os
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
from diagnostic_updater import DiagnosticStatusWrapper, Updater
from geometry_msgs.msg import PoseWithCovariance
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import ObjectHypothesisWithPose, Point2D

from sub_vision import detector, gate, pose
from sub_vision.tracker import PropTracker, Track
from sub_vision_interfaces.msg import Detection, DetectionArray, Prop, PropArray

# Newest frame only: with sensor-data QoS's depth of 5 a slow node works through a stale backlog.
FRAME_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
# How long a frame may wait for odometry at its stamp
MAX_POSE_WAIT = Duration(seconds=0.5)
# Role votes needed to name the role on each side
ROLE_EVIDENCE = 3.0


def workspace_path(path: str) -> str:
    """``path``, resolved against the pixi workspace root if relative."""
    return os.path.join(os.environ.get("PIXI_PROJECT_ROOT", "."), os.path.expanduser(path))


def quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """x, y, z, w of a rotation matrix."""
    w = np.sqrt(max(0.0, 1.0 + np.trace(rotation))) / 2.0
    x = np.copysign(
        np.sqrt(max(0.0, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])) / 2.0,
        rotation[2, 1] - rotation[1, 2],
    )
    y = np.copysign(
        np.sqrt(max(0.0, 1.0 - rotation[0, 0] + rotation[1, 1] - rotation[2, 2])) / 2.0,
        rotation[0, 2] - rotation[2, 0],
    )
    z = np.copysign(
        np.sqrt(max(0.0, 1.0 - rotation[0, 0] - rotation[1, 1] + rotation[2, 2])) / 2.0,
        rotation[1, 0] - rotation[0, 1],
    )
    return float(x), float(y), float(z), float(w)


def rotation_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class VisionNode(Node):
    def __init__(self):
        super().__init__("sub_vision")

        model_dir = workspace_path(self.declare_parameter("model_dir", "weights").value)
        device = self.declare_parameter("device", "auto").value  # auto|cpu|gpu
        conf_threshold = float(self.declare_parameter("conf_threshold", 0.5).value)
        # rclpy has no image_transport: "compressed" subscribes <image_raw>/compressed
        transport = self.declare_parameter("image_transport", "raw").value
        if transport not in ("raw", "compressed"):
            raise ValueError(f"unsupported image_transport '{transport}' (raw|compressed)")
        if device not in detector.DEVICES:
            raise ValueError(f"device '{device}' is not one of {detector.DEVICES}")

        runner = detector.open_runner(
            os.path.join(model_dir, gate.MODEL), device, (1, 3, 640, 640), self.get_logger().info
        )
        self._detector = detector.PoseDetector(runner, conf_threshold)
        if self._detector.keypoint_count != len(gate.KEYPOINTS):
            raise ValueError(f"{gate.MODEL} has {self._detector.keypoint_count} keypoints")
        self._gate = gate.Gate(Path(get_package_share_directory("sub_vision")) / "templates")
        self._tracker = PropTracker()

        namespace = self.get_namespace().strip("/")
        self._odom_frame = f"{namespace}/odom" if namespace else "odom"
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)

        self._bridge = CvBridge()
        self._camera_info: CameraInfo | None = None
        self._last_infer_ms = float("nan")
        self._frames = 0
        # The newest frame, until odometry reaches its stamp: (header, decode)
        self._pending = None

        self._detections_pub = self.create_publisher(
            DetectionArray, "detections", qos_profile_sensor_data
        )
        self._props_pub = self.create_publisher(PropArray, "props", 10)
        self.create_subscription(
            CameraInfo, "camera_info", self._on_camera_info, qos_profile_sensor_data
        )
        if transport == "compressed":
            self.create_subscription(
                CompressedImage,
                self.resolve_topic_name("image_raw") + "/compressed",
                lambda msg: self._on_frame(
                    msg.header, lambda: self._bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
                ),
                FRAME_QOS,
            )
        else:
            self.create_subscription(
                Image,
                "image_raw",
                lambda msg: self._on_frame(
                    msg.header, lambda: self._bridge.imgmsg_to_cv2(msg, "bgr8")
                ),
                FRAME_QOS,
            )

        # The odometry rate
        self.create_timer(0.02, self._process_pending)

        self._killed = False
        # Deep enough that a kill and its release both arrive
        self.create_subscription(
            Bool,
            "kill_switch",
            self._on_kill_switch,
            QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

        self._diagnostics = Updater(self, period=2.0)
        self._diagnostics.setHardwareID(self.resolve_topic_name("image_raw"))
        self._diagnostics.add("detector", self._diagnose)
        self.get_logger().info(f"running {gate.MODEL} via {self._detector.name}")

    def _on_kill_switch(self, msg: Bool) -> None:
        # sub_control re-zeroes odom at the release, leaving the tracks in the old frame
        if self._killed and not msg.data:
            self._tracker = PropTracker()
            self._pending = None
        self._killed = msg.data

    def _on_camera_info(self, msg: CameraInfo) -> None:
        self._camera_info = msg

    def _on_frame(self, header, decode) -> None:
        self._pending = (header, decode)
        self._process_pending()

    def _process_pending(self) -> None:
        if self._pending is None:
            return
        header, decode = self._pending
        stamp = Time.from_msg(header.stamp)
        if not self._tf.can_transform(self._odom_frame, header.frame_id, stamp):
            if self.get_clock().now() - stamp > MAX_POSE_WAIT:
                self._pending = None
                self.get_logger().warn(
                    f"no camera pose in {self._odom_frame} for a frame; dropped it",
                    throttle_duration_sec=5.0,
                )
            return
        self._pending = None
        # An exception escaping a callback would end spin() and the node
        try:
            transform = self._tf.lookup_transform(self._odom_frame, header.frame_id, stamp)
            self._process(header, decode(), transform.transform)
        except Exception:
            self.get_logger().error(
                f"dropped a frame:\n{traceback.format_exc()}", throttle_duration_sec=5.0
            )

    def _process(self, header, image: np.ndarray, transform) -> None:
        info = self._camera_info
        if info is None or info.k[0] <= 0.0:
            self.get_logger().warn(
                "no calibrated camera_info; skipping frames", throttle_duration_sec=5.0
            )
            return
        t = transform.translation
        camera = pose.Camera(
            rotation_matrix(transform.rotation), np.array([t.x, t.y, t.z]), float(info.k[0])
        )

        # Wall time: the node's clock is the simulator's under use_sim_time
        start = time.perf_counter()
        detections = self._detector.infer(image)
        self._last_infer_ms = (time.perf_counter() - start) * 1000.0
        self._frames += 1

        k = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
        stamp = Time.from_msg(header.stamp).nanoseconds * 1e-9
        out = DetectionArray(header=header)
        for found in detections:
            rays = cv2.undistortPoints(
                np.ascontiguousarray(found.keypoints[:, None, :2], dtype=np.float64),
                k,
                np.asarray(info.d, dtype=np.float64),
            )[:, 0]
            visible = self._gate.visible(found.keypoints, (image.shape[1], image.shape[0]))
            best = self._tracker.best(camera.position)
            measurement = self._gate.measure(
                found.keypoints,
                rays,
                visible,
                camera,
                image,
                None if best is None else best.mean[3],
            )
            if measurement is not None:
                fit = measurement.fit
                if measurement.yaw_measured:
                    self._tracker.update(fit.state, fit.covariance, stamp, measurement.role_vote)
                else:
                    self._tracker.update(
                        fit.state[:3], fit.covariance, stamp, measurement.role_vote
                    )
            out.detections.append(self._detection(header, found, measurement, camera))

        self._detections_pub.publish(out)
        best = self._tracker.best(camera.position)
        props = PropArray()
        if best is not None:
            props.props.append(self._prop(best))
        self._props_pub.publish(props)

    def _detection(self, header, found, measurement, camera: pose.Camera) -> Detection:
        msg = Detection()
        msg.detection.header = header
        x1, y1, x2, y2 = (float(v) for v in found.box)
        msg.detection.bbox.center.position.x = (x1 + x2) / 2.0
        msg.detection.bbox.center.position.y = (y1 + y2) / 2.0
        msg.detection.bbox.size_x = x2 - x1
        msg.detection.bbox.size_y = y2 - y1
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = gate.NAME
        hypothesis.hypothesis.score = found.score
        msg.detection.results.append(hypothesis)
        msg.keypoints = [Point2D(x=float(x), y=float(y)) for x, y, _ in found.keypoints]
        msg.keypoint_scores = [float(s) for s in found.keypoints[:, 2]]
        if measurement is not None:
            state = measurement.fit.state
            covariance = np.zeros((6, 6))
            covariance[:3, :3] = (
                camera.rotation.T @ measurement.fit.covariance[:3, :3] @ camera.rotation
            )
            msg.pose = self._pose(
                camera.rotation.T @ (state[:3] - camera.position),
                camera.rotation.T @ pose.rot_z(state[3]),
                covariance,
            )
            msg.pose_valid = True
        return msg

    def _prop(self, track: Track) -> Prop:
        msg = Prop()
        msg.header.frame_id = self._odom_frame
        msg.header.stamp = Time(nanoseconds=int(track.stamp * 1e9)).to_msg()
        msg.name = gate.NAME
        covariance = np.zeros((6, 6))
        covariance[:3, :3] = track.covariance[:3, :3]
        covariance[5, 5] = track.covariance[3, 3]
        covariance[:3, 5] = covariance[5, :3] = track.covariance[:3, 3]
        msg.pose = self._pose(track.mean[:3], pose.rot_z(track.mean[3]), covariance)
        msg.times_seen = track.times_seen
        if abs(track.role_votes) >= ROLE_EVIDENCE:
            left, right = gate.ROLES if track.role_votes > 0 else reversed(gate.ROLES)
            msg.labels = [
                KeyValue(key="left_panel", value=left),
                KeyValue(key="right_panel", value=right),
            ]
        return msg

    @staticmethod
    def _pose(position, rotation, covariance) -> PoseWithCovariance:
        msg = PoseWithCovariance()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in position)
        o = msg.pose.orientation
        o.x, o.y, o.z, o.w = quaternion(rotation)
        msg.covariance = [float(v) for v in covariance.ravel()]
        return msg

    def _diagnose(self, stat: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
        info = self._camera_info
        if info is None:
            stat.summary(DiagnosticStatus.ERROR, "no camera_info")
        elif info.k[0] <= 0.0:
            stat.summary(DiagnosticStatus.ERROR, "camera not calibrated (no intrinsics)")
        elif self._frames == 0:
            stat.summary(DiagnosticStatus.WARN, "no frames processed")
        else:
            stat.summary(DiagnosticStatus.OK, f"{gate.MODEL} via {self._detector.name}")
        stat.add("frames", str(self._frames))
        stat.add("last_infer_ms", f"{self._last_infer_ms:.1f}")
        # Sightings of each gate track
        stat.add("gate_tracks", " ".join(str(t.times_seen) for t in self._tracker.tracks))
        return stat

    def destroy_node(self) -> None:
        self._detector.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
