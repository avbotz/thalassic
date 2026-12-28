from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

MAX_WAIT = 0.5  # [s]
MAX_INFO_WAIT = 2.0  # [s]
WAITING = 16  # frames of 6 MB, as far back as odometry lags
RESTART_GAP = 2.0  # [s]
MAX_CLOCK_ERROR = 1.0  # [s]
DISTORTIONS = ("", "plumb_bob", "rational_polynomial")
MAX_SHAPE_ERROR = 0.01
NOT_NEEDED = "not needed"
NEWER_CAME = "newer came"


def intrinsics(
    info: CameraInfo | None, size: tuple[int, int], horizontal_fov: float
) -> tuple[np.ndarray | None, np.ndarray, str]:
    """With what is wrong with the calibration: then nominal, by ``horizontal_fov`` [rad], or None
    if that is 0.
    """
    if info is None:
        problem = "no camera_info"
    elif not (info.k[0] > 0.0 and info.k[4] > 0.0):
        problem = "not calibrated"
    elif info.distortion_model not in DISTORTIONS:
        problem = f"calibrated with a {info.distortion_model} lens model"
    else:
        matrix = np.array(info.k, dtype=np.float64).reshape(3, 3)
        x, y = (n / m if m else 1.0 for n, m in zip(size, (info.width, info.height), strict=True))
        if abs(x / y - 1.0) < MAX_SHAPE_ERROR:
            matrix[:2] *= [[x], [y]]
            return matrix, np.array(info.d, dtype=np.float64), ""
        problem = f"calibrated at {info.width}x{info.height}, not {size[0]}x{size[1]}"
    if horizontal_fov <= 0.0:
        return None, np.zeros(5), f"{problem}, nor is its field of view known"
    return (
        nominal_matrix(size, horizontal_fov),
        np.zeros(5),
        f"{problem}: on its nominal field of view",
    )


def nominal_matrix(size: tuple[int, int], horizontal_fov: float) -> np.ndarray:
    focal = size[0] / 2 / math.tan(horizontal_fov / 2)
    return np.array([[focal, 0.0, size[0] / 2], [0.0, focal, size[1] / 2], [0.0, 0.0, 1.0]])


def _stamp_ns(message: Image) -> int:
    return Time.from_msg(message.header.stamp).nanoseconds


class Camera:
    """``receive`` and ``next`` are called under the same lock."""

    def __init__(self, name: str, horizontal_fov: float):
        self.name = name
        self.info: CameraInfo | None = None
        self.clock_error = 0.0  # [s] the last frame's stamp minus its arrival
        self.problem = ""
        self.received = 0
        self.processed = 0
        self.dropped: Counter[str] = Counter()
        self.why = ""
        self.ages: deque[float] = deque(maxlen=200)  # [s]
        # Monotonic [s]
        self.appeared = -math.inf
        self.last_received = -math.inf
        self.last_attended = -math.inf
        self._horizontal_fov = horizontal_fov
        self._waiting: deque[Image] = deque()
        self._bridge = CvBridge()

    @property
    def is_waiting(self) -> bool:
        return bool(self._waiting)

    def calibrate(self, message: CameraInfo) -> None:
        self.info = message

    def receive(self, message: Image, now: int) -> None:
        arrived = time.monotonic()
        if self.last_received < arrived - RESTART_GAP:
            self.appeared = arrived
        self.last_received = arrived
        self.received += 1
        self.clock_error = (_stamp_ns(message) - now) * 1e-9
        if abs(self.clock_error) > MAX_CLOCK_ERROR:
            self.drop("clock off")
            return
        if len(self._waiting) == WAITING:
            self._waiting.popleft()
            self.drop(NEWER_CAME)
        self._waiting.append(message)

    def next(self, has_pose: Callable[[Image], bool], now: int) -> Image | None:
        """The newest that can be placed; later ones wait on, earlier ones are dropped."""
        if self.info is None and self.last_received - self.appeared < MAX_INFO_WAIT:
            return None
        for i in reversed(range(len(self._waiting))):
            if has_pose(self._waiting[i]):
                for _ in range(i):
                    self._waiting.popleft()
                    self.drop(NEWER_CAME)
                return self._waiting.popleft()
        while self._waiting and now - _stamp_ns(self._waiting[0]) > MAX_WAIT * 1e9:
            self._waiting.popleft()
            self.drop("no pose")
        return None

    def attend(self, dropped: str) -> None:
        if dropped:
            self.drop(dropped)
        else:
            self.processed += 1
            self.why = ""
        if dropped in ("", NOT_NEEDED):
            self.last_attended = time.monotonic()

    def drop(self, reason: str) -> None:
        self.dropped[reason] += 1
        if reason != NEWER_CAME:
            self.why = reason

    def intrinsics(self, size: tuple[int, int]) -> tuple[np.ndarray | None, np.ndarray]:
        matrix, distortion, self.problem = intrinsics(self.info, size, self._horizontal_fov)
        return matrix, distortion

    def read(self, message: Image) -> np.ndarray:
        if message.encoding == "rgb8" and message.step == 3 * message.width:
            # A fifth of cv_bridge's time, for 6 MB
            pixels = np.frombuffer(message.data, np.uint8).reshape(message.height, -1, 3)
            return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        return self._bridge.imgmsg_to_cv2(message, "bgr8")


class Arrivals:
    def __init__(self, cameras: Iterable[Camera], clock: Callable[[], int]):
        self._cameras, self._clock = list(cameras), clock
        self._changed = threading.Condition()
        self.is_stopped = False
        self._last: Camera | None = None

    def put(self, camera: Camera, message: Image) -> None:
        with self._changed:
            camera.receive(message, self._clock())
            self._changed.notify()

    def take(self, has_pose: Callable[[Image], bool]) -> tuple[Camera, Image] | None:
        with self._changed:
            while not self.is_stopped:
                for camera in sorted(self._cameras, key=lambda c: c is self._last):
                    if frame := camera.next(has_pose, self._clock()):
                        self._last = camera
                        return camera, frame
                is_any_waiting = any(camera.is_waiting for camera in self._cameras)
                self._changed.wait(0.01 if is_any_waiting else 0.5)
        return None

    def stop(self) -> None:
        with self._changed:
            self.is_stopped = True
            self._changed.notify()
