import os
import time
import traceback

import numpy as np
import rclpy
from cv_bridge import CvBridge
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import (
    DiagnosticStatusWrapper,
    FrequencyStatusParam,
    TimeStampStatusParam,
    TopicDiagnostic,
    Updater,
)
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from vision_msgs.msg import (
    BoundingBox2D,
    Detection2D,
    ObjectHypothesisWithPose,
)

from sub_vision import geometry, post_processors
from sub_vision.model_manager import LoadResult, ModelManager
from sub_vision_interfaces.msg import Detection, DetectionArray
from sub_vision_interfaces.srv import LoadModel

# Newest frame only: with sensor-data QoS's depth of 5 a slow node works through a stale backlog.
FRAME_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

# /diagnostics thresholds once a model is loaded
MIN_DETECTION_RATE = 1.0  # [Hz] slower warns
MAX_DETECTION_AGE = 1.0  # [s] older, or no detections, is an error


def workspace_path(path: str) -> str:
    """``path``, resolved against the pixi workspace root if relative."""
    return os.path.join(os.environ.get("PIXI_PROJECT_ROOT", "."), os.path.expanduser(path))


class VisionNode(Node):
    def __init__(self):
        super().__init__("sub_vision")

        self.declare_parameter("model_dir", "weights")
        self.declare_parameter("default_task", "")
        self.declare_parameter("device", "auto")  # auto|cpu|gpu
        self.declare_parameter("input_size", 640)
        self.declare_parameter("conf_threshold", 0.25)
        self.declare_parameter("warmup_iterations", 3)
        # rclpy has no image_transport: "compressed" subscribes <image_raw>/compressed
        self.declare_parameter("image_transport", "raw")

        self._model_dir = workspace_path(self.get_parameter("model_dir").value)
        self._bridge = CvBridge()
        self._camera_info: CameraInfo | None = None
        self._last_infer_ms = float("nan")
        # Kept for the node's lifetime: torp carries state between frames
        self._processors: dict[str, post_processors.TaskPostProcessor | None] = {}

        self._manager = ModelManager(
            model_dir=self._model_dir,
            device_pref=self.get_parameter("device").value,
            input_size=int(self.get_parameter("input_size").value),
            conf_threshold=float(self.get_parameter("conf_threshold").value),
            warmup_iterations=int(self.get_parameter("warmup_iterations").value),
            log=self.get_logger().info,
        )

        self._pub = self.create_publisher(DetectionArray, "detections", qos_profile_sensor_data)

        self.create_subscription(
            CameraInfo, "camera_info", self._on_camera_info, qos_profile_sensor_data
        )

        self._transport = self.get_parameter("image_transport").value
        if self._transport not in ("raw", "compressed"):
            raise ValueError(f"unsupported image_transport '{self._transport}' (raw|compressed)")
        # Subscribed once there is a model to run: rclpy deserializes every frame before a
        # callback can drop it, which for raw frames costs ~40% of a core
        self._frame_sub = None

        self._load_srv = self.create_service(LoadModel, "~/load_model", self._on_load_model)

        self._diagnostics = Updater(self, period=2.0)
        self._diagnostics.setHardwareID(self.resolve_topic_name("image_raw"))
        self._diagnostics.add("detector", self._diagnose)
        # Created on the first model load: before that there are no detections
        self._detections_diagnostic: TopicDiagnostic | None = None

        default_task = self.get_parameter("default_task").value
        if default_task:
            self._load(default_task)

        self.get_logger().info("sub_vision node ready")

    def _on_camera_info(self, msg: CameraInfo) -> None:
        self._camera_info = msg

    def _on_load_model(
        self, request: LoadModel.Request, response: LoadModel.Response
    ) -> LoadModel.Response:
        result = self._load(request.task)
        response.success = result.success
        response.message = result.message
        response.active_model = result.active_model
        response.load_time_s = float(result.load_time_s)
        return response

    def _subscribe_frames(self) -> None:
        if self._frame_sub is not None:
            return
        if self._transport == "compressed":
            topic = self.resolve_topic_name("image_raw") + "/compressed"
            self._frame_sub = self.create_subscription(
                CompressedImage, topic, self._on_compressed_frame, FRAME_QOS
            )
        else:
            self._frame_sub = self.create_subscription(
                Image, "image_raw", self._on_frame, FRAME_QOS
            )

    def _load(self, task: str) -> LoadResult:
        result = self._manager.load(task)
        if not result.success:
            self.get_logger().error(result.message)
            return result
        self._subscribe_frames()
        if self._detections_diagnostic is None:
            self._detections_diagnostic = TopicDiagnostic(
                "detections",
                self._diagnostics,
                FrequencyStatusParam({"min": MIN_DETECTION_RATE}),
                TimeStampStatusParam(max_acceptable=MAX_DETECTION_AGE),
            )
        return result

    def _on_frame(self, rgb_msg: Image) -> None:
        self._process_frame(
            rgb_msg.header, lambda: self._bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
        )

    def _on_compressed_frame(self, rgb_msg: CompressedImage) -> None:
        self._process_frame(
            rgb_msg.header,
            lambda: self._bridge.compressed_imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8"),
        )

    def _process_frame(self, header, decode) -> None:
        if self._manager.active_task is None:
            return  # no model loaded yet
        # An exception escaping a callback would end spin() and the node
        try:
            self._process_image(header, decode())
        except Exception:
            self.get_logger().error(
                f"dropped a frame:\n{traceback.format_exc()}", throttle_duration_sec=5.0
            )

    def _process_image(self, header, rgb: np.ndarray) -> None:
        camera_info = self._camera_info
        if camera_info is None:
            self.get_logger().warn("no CameraInfo yet; skipping frame", throttle_duration_sec=5.0)
            return
        if camera_info.k[0] <= 0.0 or camera_info.k[4] <= 0.0:
            self.get_logger().warn(
                "CameraInfo has no intrinsics (uncalibrated camera): every bearing is 0",
                throttle_duration_sec=30.0,
            )

        # Wall time: the node's clock is the simulator's under use_sim_time
        t0 = time.perf_counter()
        result = self._manager.infer(rgb)
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0
        if result is None:
            return
        task, raw = result

        msg = self._build_detection_array(header, task, raw.boxes, camera_info)

        if task not in self._processors:
            processor = post_processors.PROCESSORS.get(task)
            self._processors[task] = processor() if processor else None
            if processor is None:
                self.get_logger().info(
                    f"no post-processor for task '{task}'; publishing 2D detections only"
                )
        processor = self._processors[task]
        if processor is not None:
            msg = processor.process(msg, rgb, camera_info, raw.masks)

        self._pub.publish(msg)
        # TimeStampStatus ages stamps on the wall clock, not the node's (sim) clock, so pass the
        # frame's node-clock age as a wall-clock stamp
        age = (self.get_clock().now() - Time.from_msg(header.stamp)).nanoseconds * 1e-9
        self._detections_diagnostic.tick(time.time() - age)

    def _build_detection_array(self, header, task, raw, camera_info) -> DetectionArray:
        out = DetectionArray()
        out.header = header
        out.task = task

        for x1, y1, x2, y2, score, cls in raw:
            det = Detection()
            det.detection = self._make_detection2d(header, x1, y1, x2, y2, score, cls)
            det.bearing_horizontal, det.bearing_vertical = self._bearings(
                det.detection.bbox.center.position, camera_info
            )
            det.distance_m = float("nan")
            out.detections.append(det)
        return out

    @staticmethod
    def _bearings(center, camera_info) -> tuple[float, float]:
        if camera_info.k[0] <= 0.0 or camera_info.k[4] <= 0.0:  # uncalibrated
            return 0.0, 0.0
        return geometry.bearings_from_pixel(center.x, center.y, camera_info)

    @staticmethod
    def _make_detection2d(header, x1, y1, x2, y2, score, cls) -> Detection2D:
        det2d = Detection2D()
        det2d.header = header

        bbox = BoundingBox2D()
        bbox.center.position.x = float((x1 + x2) / 2.0)
        bbox.center.position.y = float((y1 + y2) / 2.0)
        bbox.size_x = float(x2 - x1)
        bbox.size_y = float(y2 - y1)
        det2d.bbox = bbox

        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = str(int(cls))
        hyp.hypothesis.score = float(score)
        det2d.results.append(hyp)
        return det2d

    def _diagnose(self, stat: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
        # Without intrinsics every bearing is 0, so alignments "succeed" at once.
        camera_info = self._camera_info
        if camera_info is None:
            stat.summary(DiagnosticStatus.ERROR, "no camera_info")
        elif camera_info.k[0] <= 0.0 or camera_info.k[4] <= 0.0:
            stat.summary(
                DiagnosticStatus.ERROR,
                "camera not calibrated (camera_info has no intrinsics): bearings are 0",
            )
        elif self._manager.active_task:
            stat.summary(DiagnosticStatus.OK, f"active: {self._manager.active_model}")
        else:
            stat.summary(DiagnosticStatus.WARN, "no model loaded")
        stat.add("active_task", str(self._manager.active_task))
        stat.add("last_infer_ms", f"{self._last_infer_ms:.1f}")
        warmup = self._manager.last_warmup
        if warmup is not None:
            stat.add("warmup_mean_ms", f"{warmup.mean_ms:.1f}")
            stat.add("warmup_last_ms", f"{warmup.last_ms:.1f}")
        return stat

    def destroy_node(self) -> None:
        self._manager.close()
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
