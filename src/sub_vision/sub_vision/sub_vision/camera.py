"""A camera as sub_vision sees it: its newest frames, how to read them, calibration and clock."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

# How long a frame may wait for odometry to reach its stamp, and a camera for its first
# calibration [s]
MAX_WAIT, MAX_INFO_WAIT = 0.5, 2.0
# Frames kept meanwhile, 6 MB each: more than a camera takes in that time at 30 Hz. If the queue
# reached back less far than odometry lags, no frame would ever be placed
WAITING = 16
# Decoding a JPEG straight to a half or a quarter costs two thirds of all of it
REDUCED = {2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}
DISTORTIONS = ("", "plumb_bob", "rational_polynomial")


@dataclass(frozen=True)
class Frame:
    """``time`` [ns] is when it was taken by this computer's clock, which its header's stamp may
    not be."""

    message: Image | CompressedImage
    time: int


class Clock:
    """How far a camera's stamps are off. usb_cam takes the offset of its own clock once, so when
    chrony steps the system's, as a network appears, all of its stamps stay off by the step and no
    pose is ever found for its frames."""

    WINDOW, ENOUGH = 2.0, 5  # [s] of frames looked at, and how many
    BEHIND, AHEAD = 1.0, 0.25  # [s], more than frames are late, or a slow executor's clock is
    LATENCY = 0.05  # [s] that a frame usually takes to arrive

    def __init__(self):
        self.offset = 0.0  # [s] to add to a stamp
        self._delays: deque[tuple[float, float]] = deque()

    def correct(self, stamp: int, now: int, arrived: float) -> int:
        """``stamp`` by the system's clock, now at ``now`` [ns]; ``arrived`` [s] is monotonic."""
        self._delays.append((arrived, (now - stamp) * 1e-9))
        while self._delays[0][0] < arrived - self.WINDOW:
            self._delays.popleft()
        delays = [delay for _, delay in self._delays]
        off = min(delays) > self.BEHIND or max(delays) < -self.AHEAD
        self.offset = min(delays) - self.LATENCY if off and len(delays) >= self.ENOUGH else 0.0
        return stamp + int(self.offset * 1e9)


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


class Camera:
    """``receive`` and ``next`` are called under the same lock."""

    def __init__(self, name: str, horizontal_fov: float):
        self.name = name
        self.info: CameraInfo | None = None
        self.clock = Clock()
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
        self._infos = 0
        self._counted = (0, 0)  # images and calibrations, when last asked what share arrives
        self._waiting: deque[Frame] = deque()
        self._size: tuple[int, int] | None = None  # of its JPEGs
        self._bridge = CvBridge()

    @property
    def waiting(self) -> bool:
        return bool(self._waiting)

    def calibrate(self, message: CameraInfo) -> None:
        self.info = message
        self._infos += 1

    def arriving(self) -> float:
        """The share of its images that arrived since this was last asked: each comes with a small
        camera_info, which is not lost as easily. 1 if there were too few to tell."""
        (images, infos), self._counted = self._counted, (self.received, self._infos)
        images, infos = self.received - images, self._infos - infos
        return images / infos if infos >= 8 else 1.0

    def receive(self, message: Image | CompressedImage, now: int, arrived: float) -> None:
        if self.last_received < arrived - self.clock.WINDOW:
            self.appeared = arrived
        self.last_received = arrived
        self.received += 1
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if len(self._waiting) == WAITING:
            self._waiting.popleft()
            self.drop("newer came")
        self._waiting.append(Frame(message, self.clock.correct(stamp, now, arrived)))

    def next(self, has_pose: Callable[[Frame], bool], now: int) -> Frame | None:
        """The newest frame that can be placed. Later ones wait on, earlier ones are dropped."""
        if self.info is None and self.last_received - self.appeared < MAX_INFO_WAIT:
            return None
        for i in reversed(range(len(self._waiting))):
            if has_pose(self._waiting[i]):
                for _ in range(i):
                    self._waiting.popleft()
                    self.drop("newer came")
                return self._waiting.popleft()
        while self._waiting and now - self._waiting[0].time > MAX_WAIT * 1e9:
            self._waiting.popleft()
            self.drop("no pose")
        return None

    def drop(self, reason: str) -> None:
        self.dropped[reason] += 1
        if reason != "newer came":
            self.why = reason

    def size(self, frame: Frame) -> tuple[int, int]:
        """The camera's image size: width, height."""
        if isinstance(frame.message, Image):
            return frame.message.width, frame.message.height
        if self._size is None:
            self.read(frame, 1.0)
        return self._size

    def intrinsics(self, size: tuple[int, int]) -> tuple[np.ndarray | None, np.ndarray]:
        matrix, distortion, self.problem = intrinsics(self.info, size, self._horizontal_fov)
        return matrix, distortion

    def read(self, frame: Frame, shrink: float) -> tuple[np.ndarray, int]:
        """The image as BGR, and how many times smaller than the camera's it is: a JPEG may be up to
        ``shrink`` times."""
        message = frame.message
        if isinstance(message, Image):
            if message.encoding == "rgb8" and message.step == 3 * message.width:
                # The front camera's 6 MB, in a fifth of cv_bridge's time
                pixels = np.frombuffer(message.data, np.uint8).reshape(message.height, -1, 3)
                return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), 1
            return self._bridge.imgmsg_to_cv2(message, "bgr8"), 1
        data = np.frombuffer(message.data, np.uint8)
        reduction = max((r for r in REDUCED if r <= shrink), default=1)
        if self._size and reduction > 1:
            image = cv2.imdecode(data, REDUCED[reduction])
            width, height = self._size
            expected = (-(-height // reduction), -(-width // reduction))
            if image is not None and image.shape[:2] == expected:
                return image, reduction
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode a '{message.format}' image")
        self._size = (image.shape[1], image.shape[0])
        return image, 1
