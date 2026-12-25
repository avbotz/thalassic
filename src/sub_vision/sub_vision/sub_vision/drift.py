"""What odometry gets wrong of a prop while nobody sees it. Every error of the heading turns the course
around where the vehicle is, and every error of the way shifts it: so what counts is how far the
vehicle has turned since, for how long, and how far from the prop it was meanwhile."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from sub_vision.pose import relative, rot_z

# What the vehicle's sensors are off by at most, the same all through a run: the gyro by a share of
# every turn and by a drift [rad/s], the way that the DVL measures by a share along it (its scale) and
# across (how it is mounted). The NaviGuider's data sheet has 0.3 % and 2 deg/min, the DVL-A50's 1 %
GYRO_SCALE, GYRO_DRIFT = 0.003, math.radians(1.0) / 60.0
WAY_SCALE, WAY_TURN = 0.01, math.radians(1.0)
# And by what comes and goes: variance growth of x and y, of z [m²/s] and of yaw [rad²/s]
WANDER = 0.015**2, 0.005**2, math.radians(0.06) ** 2
# The same across the water while the DVL is silent: 0.25 m for 3 s of it. In 33 such times in four
# runs of the simulator the way was off by 0.06 m mostly, and by 0.3 to 1.7 m if the vehicle touched
# something, which is when it does not move as its thrusters say
RECKONED = 0.2**2
# The sigma of an error that is anything up to its limit
_UNIFORM = 1.0 / math.sqrt(3.0)


@dataclass(frozen=True)
class Moment:
    """How far the vehicle had come by a time ``stamp`` [s]: its place ``x``, ``y`` [m] and net turn
    [rad], the sums of its place over what it turned and over the time, and for how long the DVL did
    not measure the way [s]."""

    stamp: float
    x: float
    y: float
    turned: float = 0.0
    x_turns: float = 0.0
    y_turns: float = 0.0
    x_times: float = 0.0
    y_times: float = 0.0
    reckoned: float = 0.0

    def then(
        self, stamp: float, x: float, y: float, turn: float = 0.0, reckoned: float = 0.0
    ) -> Moment:
        """The next one, at ``x``, ``y`` after a ``turn``, ``reckoned`` seconds of it without the
        DVL."""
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
        """The vehicle not having moved since, as far as is known."""
        return self.then(stamp, self.x, self.y)

    def rebased(self, origin: tuple[float, float, float]) -> Moment:
        """The same in an odom whose origin is at ``origin`` (x, y, yaw) in the present one."""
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
        """The covariance that a prop at ``at`` ``[x, y, ...]`` in odom has gathered ``since`` it was
        last seen, of x, y, z and yaw."""
        x, y = float(at[0]), float(at[1])
        turned, seconds = self.turned - since.turned, self.stamp - since.stamp
        ahead, aside = self.x - since.x, self.y - since.y
        by_scale, by_drift = GYRO_SCALE * _UNIFORM, GYRO_DRIFT * _UNIFORM
        along, across = WAY_SCALE * _UNIFORM, WAY_TURN * _UNIFORM
        # For each error: what a sigma of it does to x, y and yaw
        errors = (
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
        xs, ys, yaws = zip(*errors, strict=True)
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
    """Where something is in odom, ``[x, y, z, yaw]``, as of a moment."""

    pose: np.ndarray
    covariance: np.ndarray
    moment: Moment

    def by(self, now: Moment) -> np.ndarray:
        """Its covariance, as odometry has drifted since."""
        return self.covariance + now.drift(self.moment, self.pose)

    def seen_from(self, other: Fix) -> tuple[np.ndarray, np.ndarray]:
        """The pose in the frame of ``other``, and its covariance: what odometry has drifted between
        the two counts, and nothing after that."""
        now = latest((self.moment, other.moment))
        x, y, *_ = (self.pose - other.pose).tolist()
        lever, turned = np.eye(4), np.eye(4)
        lever[0, 3], lever[1, 3] = -y, x
        turned[:3, :3] = rot_z(-other.pose[3])
        covariance = turned @ (self.by(now) + lever @ other.by(now) @ lever.T) @ turned.T
        return relative(self.pose, other.pose[[0, 1, 3]]), covariance

    def rebased(self, origin: tuple[float, float, float]) -> Fix:
        """The same in an odom whose origin is at ``origin`` (x, y, yaw) in the present one."""
        turned = np.eye(4)
        turned[:3, :3] = rot_z(-origin[2])
        covariance = turned @ self.covariance @ turned.T
        return Fix(relative(self.pose, origin), covariance, self.moment.rebased(origin))
