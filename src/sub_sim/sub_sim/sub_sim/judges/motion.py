import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

QUARTER = math.pi / 2
QUARTER_SLACK = math.radians(10)  # by eye
TURN_SLACK = math.radians(30)  # by eye


@dataclass(frozen=True)
class Step:
    """Between two samples of base_link, 4 x 4 in the pool frame."""

    t: float  # [s]
    elapsed: float  # [s]
    before: np.ndarray
    now: np.ndarray
    top: float  # [m] of the hull's highest point above the surface

    @property
    def submerged(self) -> bool:
        return self.top < 0

    @property
    def speed(self) -> float:
        return np.linalg.norm(self.now[:3, 3] - self.before[:3, 3]) / self.elapsed

    @property
    def turn_rate(self) -> float:
        cosine = (np.sum(self.before[:3, :3] * self.now[:3, :3]) - 1.0) / 2.0
        return math.acos(min(1.0, max(-1.0, cosine))) / self.elapsed

    @cached_property
    def turned(self) -> tuple[float, float, float]:
        """[rad] roll, pitch, yaw, by where up and the nose are: body rates mix them when tilted."""
        (up, nose), (up_now, nose_now) = (
            (pose[2, :3].tolist(), pose[:2, 0].tolist()) for pose in (self.before, self.now)
        )
        roll = _angle_between((up[2], up[1]), (up_now[2], up_now[1]))
        pitch = _angle_between((up[2], -up[0]), (up_now[2], -up_now[0]))
        return roll, pitch, _angle_between(nose, nose_now)


def _angle_between(a: Sequence[float], b: Sequence[float]) -> float:
    """0 if next to nothing of them is in this plane."""
    if min(math.hypot(*a), math.hypot(*b)) < 0.5:
        return 0.0
    return math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])


def in_frame(to_frame: np.ndarray, position: np.ndarray) -> np.ndarray:
    return (to_frame @ np.append(position, 1.0))[:3]


class QuarterTurns:
    """About one axis. Going back to the orientation before does not count (3.2.2)."""

    def __init__(self):
        self.count = 0
        self._angle = 0.0
        self._quarter = 0
        self._before: int | None = None

    def turn(self, by: float) -> None:
        self._angle += by
        for step in (1, -1):
            reached = self._quarter + step
            if step * (self._angle - reached * QUARTER) >= -QUARTER_SLACK:
                self.count += reached != self._before
                self._before, self._quarter = self._quarter, reached


class FullTurns:
    def __init__(self):
        self._yaw = 0.0
        self._start = self._end = 0.0
        self._done = 0

    def turn(self, by: float) -> None:
        self._yaw += by
        swept = self._end - self._start
        if (self._yaw - self._end) * (swept or by) > 0:
            self._end = self._yaw
        elif abs(self._yaw - self._end) > math.pi / 4:
            self._done = self.count
            self._start, self._end = self._end, self._yaw

    @property
    def count(self) -> int:
        return self._done + int((abs(self._end - self._start) + TURN_SLACK) // math.tau)


class Still:
    """Within 2 cm for a second."""

    def __init__(self):
        self._place: np.ndarray | None = None
        self._since = 0.0

    def __call__(self, t: float, position: np.ndarray) -> bool:
        if self._place is None or np.linalg.norm(position - self._place) > 0.02:
            self._place, self._since = position, t
        return t - self._since >= 1.0


class Lasting:
    def __init__(self, duration: float):
        self._duration = duration
        self._since: float | None = None

    def __call__(self, t: float, holds: bool) -> bool:
        if not holds:
            self._since = None
            return False
        if self._since is None:
            self._since = t
        return t - self._since >= self._duration
