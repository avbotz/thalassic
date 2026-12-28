"""A wrong heading turns the course around the vehicle, a wrong way shifts it."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from sub_vision.detection import View
from sub_vision.pose import apart, at_arm, relative, turn_covariance

# The largest errors of the NaviGuider and the DVL-A50, by their data sheets
GYRO_SCALE = 0.003
GYRO_DRIFT = math.radians(1.0) / 60.0  # [rad/s]
WAY_SCALE = 0.01
MOUNT_TURN = math.radians(1.0)
# Random walk: variances of x and y, z [m²/s] and yaw [rad²/s]
WANDER = 0.015**2, 0.005**2, math.radians(0.06) ** 2
# [m²/s] of x and y while the DVL is silent: 0.25 m for 3 s of it
RECKONED = 0.2**2
USUAL_SILENCE = 1.5  # [s]
_UNIFORM = 1.0 / math.sqrt(3.0)  # sigma of a uniform error, by its limit


@dataclass(frozen=True)
class Moment:
    stamp: float  # [s]
    x: float  # [m]
    y: float
    turned: float = 0.0  # [rad]
    x_turns: float = 0.0  # [m rad], its place, summed over what it turned
    y_turns: float = 0.0
    x_times: float = 0.0  # [m s], and over time
    y_times: float = 0.0
    reckoned: float = 0.0  # [s]

    def then(
        self, stamp: float, x: float, y: float, turn: float = 0.0, reckoned: float = 0.0
    ) -> Moment:
        seconds = max(0.0, stamp - self.stamp)
        between = (self.x + x) / 2.0, (self.y + y) / 2.0
        return Moment(
            self.stamp + seconds,
            x,
            y,
            self.turned + turn,
            self.x_turns + between[0] * turn,
            self.y_turns + between[1] * turn,
            self.x_times + between[0] * seconds,
            self.y_times + between[1] * seconds,
            self.reckoned + reckoned,
        )

    def later(self, stamp: float) -> Moment:
        return self.then(stamp, self.x, self.y)

    def rebased(self, origin: tuple[float, float, float]) -> Moment:
        """``origin`` is the new odom's (x, y, yaw) in this one."""
        x, y, yaw = origin
        c, s = math.cos(yaw), math.sin(yaw)

        def turned(ahead: float, aside: float) -> tuple[float, float]:
            return c * ahead + s * aside, c * aside - s * ahead

        return Moment(
            self.stamp,
            *turned(self.x - x, self.y - y),
            self.turned,
            *turned(self.x_turns - x * self.turned, self.y_turns - y * self.turned),
            *turned(self.x_times - x * self.stamp, self.y_times - y * self.stamp),
            self.reckoned,
        )

    def drift(self, since: Moment, at: np.ndarray) -> np.ndarray:
        """Covariance of x, y, z and yaw of a prop at ``at`` in odom, seen last at ``since``."""
        x, y = float(at[0]), float(at[1])
        turned, seconds = self.turned - since.turned, self.stamp - since.stamp
        ahead, aside = self.x - since.x, self.y - since.y
        by_scale, by_drift = GYRO_SCALE * _UNIFORM, GYRO_DRIFT * _UNIFORM
        along, across = WAY_SCALE * _UNIFORM, MOUNT_TURN * _UNIFORM
        what_a_sigma_does_to_x_y_yaw = (
            (
                by_scale * (self.y_turns - since.y_turns - y * turned),
                by_scale * (x * turned - self.x_turns + since.x_turns),
                by_scale * turned,
            ),
            (
                by_drift * (self.y_times - since.y_times - y * seconds),
                by_drift * (x * seconds - self.x_times + since.x_times),
                by_drift * seconds,
            ),
            (along * ahead, along * aside, 0.0),
            (-across * aside, across * ahead, 0.0),
        )
        xs, ys, yaws = zip(*what_a_sigma_does_to_x_y_yaw, strict=True)
        xy, xyaw, yyaw = math.sumprod(xs, ys), math.sumprod(xs, yaws), math.sumprod(ys, yaws)
        sideways, upwards, turning = (wander * max(0.0, seconds) for wander in WANDER)
        sideways += RECKONED * max(0.0, self.reckoned - since.reckoned)
        return np.array(
            [
                (math.sumprod(xs, xs) + sideways, xy, 0.0, xyaw),
                (xy, math.sumprod(ys, ys) + sideways, 0.0, yyaw),
                (0.0, 0.0, upwards, 0.0),
                (xyaw, yyaw, 0.0, math.sumprod(yaws, yaws) + turning),
            ]
        )


def latest(moments: Iterable[Moment]) -> Moment:
    return max(moments, key=lambda moment: moment.stamp)


@dataclass(frozen=True)
class Fix:
    pose: np.ndarray  # [x, y, z, yaw] in odom
    covariance: np.ndarray
    moment: Moment

    def covariance_by(self, now: Moment) -> np.ndarray:
        return self.covariance + now.drift(self.moment, self.pose)

    def seen_from(self, other: Fix) -> tuple[np.ndarray, np.ndarray]:
        """In ``other``'s frame, with the drift between the two and none after."""
        now = latest((self.moment, other.moment))
        x, y, *_ = (self.pose - other.pose).tolist()
        covariance = self.covariance_by(now) + at_arm(other.covariance_by(now), x, y)
        pose = relative(self.pose, other.pose[[0, 1, 3]])
        return pose, turn_covariance(covariance, -other.pose[3])

    def rebased(self, origin: tuple[float, float, float]) -> Fix:
        covariance = turn_covariance(self.covariance, -origin[2])
        return Fix(relative(self.pose, origin), covariance, self.moment.rebased(origin))


@dataclass
class Release:
    pose: np.ndarray = field(default_factory=lambda: np.zeros(4))  # [x, y, z, yaw] in odom
    gate_heading: float | None = None  # [rad], from the vehicle's heading
    clear_of_octagon: float = 9.0  # [m]

    def is_near(self, place: np.ndarray) -> bool:
        """Pictures there are the gate's: the octagon has the same."""
        return apart(self.pose, place) < self.clear_of_octagon

    def rebase(self, origin: tuple[float, float, float]) -> None:
        self.pose = relative(self.pose, origin)


class DvlSilence:
    def __init__(self):
        self._heard: float | None = None  # [s]
        self._before = 0.0  # [s]

    def heard(self, stamp: float) -> None:
        self._before, self._heard = self.until(stamp), stamp

    def until(self, stamp: float) -> float:
        if self._heard is None:
            return 0.0
        return self._before + max(0.0, stamp - self._heard - USUAL_SILENCE)


class Way:
    def __init__(self):
        self.now = Moment(0.0, 0.0, 0.0)
        self.begun: Moment | None = None
        self._ahead: dict[str, float] = {}  # by camera: what the vehicle turned, less its heading

    def go_on(self, view: View, silence: DvlSilence) -> Moment:
        x, y, _ = view.position.tolist()
        turned, heading = self.now.turned, view.heading
        ahead = self._ahead.setdefault(view.camera, turned - heading)
        turn = math.remainder(heading + ahead - turned, math.tau)
        reckoned = max(0.0, silence.until(view.stamp) - self.now.reckoned)
        self.now = self.now.then(view.stamp, x, y, turn, reckoned)
        if self.begun is None:
            self.begun = self.now
        return self.now

    def rebase(self, origin: tuple[float, float, float]) -> None:
        self._ahead = {}
        self.now = self.now.rebased(origin)
        if self.begun is not None:
            self.begun = self.begun.rebased(origin)
