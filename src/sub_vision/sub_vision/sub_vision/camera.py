"""A camera as sub_vision sees it: its newest frames, how to read them, and its calibration."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Callable

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

# How long a frame may wait for odometry to reach its stamp, and a camera for its first
# calibration [s]
MAX_WAIT, MAX_INFO_WAIT = 0.5, 2.0
# Frames kept meanwhile, 6 MB each: more than a camera takes in that time at 30 Hz. If the queue
# reached back less far than odometry lags, no frame would ever be placed
WAITING = 16
RESTART_GAP = 2.0  # [s] without frames, after which a camera counts as having begun again
MAX_CLOCK_ERROR = 1.0  # [s] of a frame's stamp, either way, when it arrives
DISTORTIONS = ("", "plumb_bob", "rational_polynomial")


def intrinsics(
    info: CameraInfo | None, size: tuple[int, int], horizontal_fov: float
) -> tuple[np.ndarray | None, np.ndarray, str]:
    """The camera matrix and distortion for images of ``size`` (width, height), and what is wrong
    with the calibration: then they are nominal, from ``horizontal_fov`` [rad], or None if that is
    0. A calibration at another size of the same shape is scaled."""
    if info is None:
        problem = "no camera_info"
    elif not (info.k[0] > 0.0 and info.k[4] > 0.0):  # nor is nan
        problem = "not calibrated"
    elif info.distortion_model not in DISTORTIONS:
        problem = f"calibrated with a {info.distortion_model} lens model"
    else:
        matrix = np.array(info.k, dtype=np.float64).reshape(3, 3)
        x, y = (n / m if m else 1.0 for n, m in zip(size, (info.width, info.height), strict=True))
        if abs(x / y - 1.0) < 0.01:
            matrix[:2] *= [[x], [y]]
            return matrix, np.array(info.d, dtype=np.float64), ""
        problem = f"calibrated at {info.width}x{info.height}, not {size[0]}x{size[1]}"
    if horizontal_fov <= 0.0:
        return None, np.zeros(5), f"{problem}, nor is its field of view known"
    focal = size[0] / 2 / math.tan(horizontal_fov / 2)
    matrix = np.array([[focal, 0.0, size[0] / 2], [0.0, focal, size[1] / 2], [0.0, 0.0, 1.0]])
    return matrix, np.zeros(5), f"{problem}: on its nominal field of view"


def _stamp_ns(message: Image) -> int:
    return Time.from_msg(message.header.stamp).nanoseconds


class Camera:
    """``receive`` and ``next`` are called under the same lock."""

    def __init__(self, name: str, horizontal_fov: float):
        self.name = name
        self.info: CameraInfo | None = None
        self.clock_error = 0.0  # [s], the last frame's stamp minus the time it arrived
        self.problem = ""  # with its calibration
        self.received = 0
        self.processed = 0
        self.dropped: Counter[str] = Counter()  # by reason
        self.why = ""  # the last frame was not processed, unless only because a newer one came
        self.ages: deque[float] = deque(maxlen=200)  # [s] of frames once their props are out
        # Monotonic [s]: when its frames began or began again, when the last one came, and when one
        # was last processed or not needed
        self.appeared = self.last_received = self.last_attended = -math.inf
        self._horizontal_fov = horizontal_fov
        self._waiting: deque[Image] = deque()
        self._bridge = CvBridge()

    @property
    def waiting(self) -> bool:
        return bool(self._waiting)

    def calibrate(self, message: CameraInfo) -> None:
        self.info = message

    def receive(self, message: Image, now: int, arrived: float) -> None:
        """``now`` [ns] is the node's clock, ``arrived`` [s] monotonic."""
        if self.last_received < arrived - RESTART_GAP:
            self.appeared = arrived
        self.last_received = arrived
        self.received += 1
        self.clock_error = (_stamp_ns(message) - now) * 1e-9
        if abs(self.clock_error) > MAX_CLOCK_ERROR:
            self.drop("clock off")  # there may be a pose at its stamp, from when it was elsewhere
            return
        if len(self._waiting) == WAITING:
            self._waiting.popleft()
            self.drop("newer came")
        self._waiting.append(message)

    def next(self, has_pose: Callable[[Image], bool], now: int) -> Image | None:
        """The newest frame that can be placed. Later ones wait on, earlier ones are dropped."""
        if self.info is None and self.last_received - self.appeared < MAX_INFO_WAIT:
            return None
        for i in reversed(range(len(self._waiting))):
            if has_pose(self._waiting[i]):
                for _ in range(i):
                    self._waiting.popleft()
                    self.drop("newer came")
                return self._waiting.popleft()
        while self._waiting and now - _stamp_ns(self._waiting[0]) > MAX_WAIT * 1e9:
            self._waiting.popleft()
            self.drop("no pose")
        return None

    def drop(self, reason: str) -> None:
        self.dropped[reason] += 1
        if reason != "newer came":
            self.why = reason

    def intrinsics(self, size: tuple[int, int]) -> tuple[np.ndarray | None, np.ndarray]:
        matrix, distortion, self.problem = intrinsics(self.info, size, self._horizontal_fov)
        return matrix, distortion

    def read(self, message: Image) -> np.ndarray:
        """The image as BGR."""
        if message.encoding == "rgb8" and message.step == 3 * message.width:
            # The front camera's 6 MB, in a fifth of cv_bridge's time
            pixels = np.frombuffer(message.data, np.uint8).reshape(message.height, -1, 3)
            return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        return self._bridge.imgmsg_to_cv2(message, "bgr8")
