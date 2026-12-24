"""Where the pinger is, from the bearings of its pings. No ROS here.

There are two answers. Which task it is at is the one that scores: the tasks' places are known, from
the course map or from vision, so a few bearings decide it (`task_probabilities`). Where it is, with
no place known, takes a path past it. That is a grid over the pool (`Grid`): bearings from nearly
one spot leave the distance open, which no single estimate with a covariance can say.

Most of an array's error is the same at every ping: a hundred from one spot tell hardly more than
one. So both try what that error may be, where averaging would make them sure of what is wrong.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

OUTLIERS = 0.1  # of the pings are echoes or noise: they may come from anywhere
LEAST_SIGMA = float(np.radians(3.0))  # of an azimuth in a pool, whatever is claimed
UNIFORM = float(np.pi / np.sqrt(3.0))  # [rad] the standard deviation of a bearing that says nothing

PLACE_SIGMA = 0.7  # [m] in x and in y: the pinger stands very close to its task, or in its middle
# What is wrong at every ping alike does not average out, so these values of it are tried [standard
# deviations]: where by its task the pinger stands (x, y), and what the array's azimuths are off by
COMMON_ERRORS = np.random.default_rng(0).standard_normal((300, 3))
SWITCHED = 0.02  # chance at every ping that the pinger was switched to another task
DECIDED, MIN_PINGS = 0.9, 3
MEMORY = 60  # pings: SWITCHED leaves older ones hardly any weight

SIZE, CELL = 50.0, 0.25  # [m] of the grid
# The array's own error in the grid [standard deviations], and how likely each value is. Unnoticed,
# it passes for parallax, which places a pinger far away at half the distance
OWN_ERRORS, CHANCES = (-(3.0**0.5), 0.0, 3.0**0.5), (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
ACROSS_SIGMA = 0.08  # of the direction's horizontal part: reflections spoil the elevation
POSITION_SIGMA = 0.2  # [m] of the array in odom
FORGET = 0.01  # at every ping, for odometry's drift and a switched pinger
NEAR = 2.5  # [m] around the grid's peak that counts as one place
CONVERGED = 0.5  # of the probability in there
FREEZE = 1.5  # [m] nearer than this the way to the pinger turns with every ping
MOVED = 0.1  # [m] of a task's place, to think again before the next ping

RETUNED = 1000.0  # [Hz] another pinger, not the same one's drift

PINGER_HEIGHT_SIGMA = 0.1  # [m]
MIN_DEPTH = 0.3  # [m] nearer to the surface its reflection cancels the direct sound


def wrap(angle):
    return np.remainder(angle + np.pi, 2.0 * np.pi) - np.pi


def _turn(yaw: float) -> np.ndarray:
    return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


@dataclass(frozen=True)
class Bearing:
    """A ping as heard at ``position`` (x, y [m])."""

    position: np.ndarray
    azimuth: float  # [rad]
    sigma: float  # [rad] of the azimuth
    across: float  # the length of the direction's horizontal part: 0 is right below
    height: float  # [m] of the array above the pinger


def bearing(
    direction: np.ndarray,
    covariance: np.ndarray,
    position: np.ndarray,
    rotation: np.ndarray,
    pinger_z: float,
) -> Bearing:
    """Of a ping's direction in the array's frame, from the array's pose in odom."""
    towards = rotation @ direction
    across = float(np.hypot(towards[0], towards[1]))
    azimuth = float(np.arctan2(towards[1], towards[0]))
    sideways = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    spread = float(sideways @ rotation @ covariance @ rotation.T @ sideways)
    sigma = np.clip(np.sqrt(max(spread, 0.0)) / max(across, 1e-3), LEAST_SIGMA, UNIFORM)
    return Bearing(position[:2], azimuth, float(sigma), across, position[2] - pinger_z)


@dataclass(frozen=True)
class Place:
    """Of a task: x, y [m] and their covariance."""

    position: np.ndarray
    covariance: np.ndarray


def task_probabilities(bearings: Sequence[Bearing], places: Sequence[Place]) -> np.ndarray:
    """Of the pinger being at each of ``places`` now, after ``bearings`` in the order heard.

    Each of the `COMMON_ERRORS` is tried for all the pings at once, not drawn anew at every one: two
    tasks in one line stay undecided however many pings come from one spot. A way past them decides.
    """
    count = len(places)
    if not bearings:
        return np.full(count, 1.0 / count)
    spreads = np.linalg.cholesky([p.covariance + PLACE_SIGMA**2 * np.eye(2) for p in places])
    at = np.array([p.position for p in places])[:, None] + COMMON_ERRORS[:, :2] @ spreads.mT
    # By ping, place and error
    positions = np.array([b.position for b in bearings])[:, None, None]
    azimuths, sigmas = np.array([(b.azimuth, b.sigma) for b in bearings]).T[..., None, None]
    x, y = np.moveaxis(at - positions, -1, 0)
    off = wrap(azimuths - sigmas * COMMON_ERRORS[:, 2] - np.arctan2(y, x)) / sigmas
    near = np.exp(-0.5 * off**2) / (np.sqrt(2.0 * np.pi) * sigmas)
    likelihood = (1.0 - OUTLIERS) * near + OUTLIERS / (2.0 * np.pi)

    each = 1.0 / len(COMMON_ERRORS)
    probability = np.full(likelihood.shape[1:], each / count)
    for heard in likelihood:
        probability = probability * heard
        probability /= probability.sum()
        elsewhere = 1.0 - probability.sum(axis=1, keepdims=True)
        switched = SWITCHED * elsewhere / max(count - 1, 1) * each
        probability = (1.0 - SWITCHED) * probability + switched
    return probability.sum(axis=1)


class Grid:
    """How likely the pinger is in each cell of a square around ``centre``, with each of the
    `OWN_ERRORS`."""

    def __init__(self, centre: np.ndarray):
        steps = np.arange(-SIZE / 2.0, SIZE / 2.0 + CELL / 2.0, CELL)
        self._x = (centre[0] + steps).astype(np.float32)[None, :]
        self._y = (centre[1] + steps).astype(np.float32)[:, None]
        self._unknown = np.array(CHANCES, dtype=np.float32)[:, None, None] / len(steps) ** 2
        self._likely = np.tile(self._unknown, (1, len(steps), len(steps)))

    def update(self, heard: Bearing) -> None:
        # Python's floats keep the cells in single precision
        at_x, at_y = map(float, heard.position)
        x, y = self._x - at_x, self._y - at_y
        squared = np.maximum(x**2 + y**2, CELL**2 / 4.0)
        ahead_x, ahead_y = float(np.cos(heard.azimuth)), float(np.sin(heard.azimuth))
        off = np.arctan2(ahead_x * y - ahead_y * x, ahead_x * x + ahead_y * y)
        variance = np.minimum(float(heard.sigma) ** 2 + POSITION_SIGMA**2 / squared, UNIFORM**2)
        across = float(heard.across) - np.sqrt(squared / (squared + float(heard.height) ** 2))
        level = (1.0 - OUTLIERS) * np.exp(-0.5 * (across / ACROSS_SIGMA) ** 2)
        level /= 2.0 * np.pi * ACROSS_SIGMA * np.sqrt(variance)
        for likely, error in zip(self._likely, OWN_ERRORS, strict=True):
            near = np.exp(-0.5 * (off + error * float(heard.sigma)) ** 2 / variance)
            likely *= level * near + OUTLIERS / (2.0 * np.pi)
        self._likely *= (1.0 - FORGET) / float(self._likely.sum())
        self._likely += FORGET * self._unknown

    def peak(self) -> tuple[Place, float]:
        """The most likely place, and the probability of being within 2.5 m of it."""
        likely = self._likely.sum(axis=0)
        row, column = np.unravel_index(likely.argmax(), likely.shape)
        # Only what is around it matters
        reach = int(2.0 * NEAR / CELL)
        rows = slice(max(row - reach, 0), row + reach + 1)
        columns = slice(max(column - reach, 0), column + reach + 1)
        likely = likely[rows, columns].astype(float)
        cells_x, cells_y = self._x[:, columns].astype(float), self._y[rows].astype(float)
        at = np.array([self._x[0, column], self._y[row, 0]], dtype=float)
        for _ in range(3):
            x, y = cells_x - at[0], cells_y - at[1]
            here = np.where(x**2 + y**2 <= NEAR**2, likely, 0.0)
            mass = float(here.sum())
            shift = np.array([(here * x).sum(), (here * y).sum()]) / mass
            at += shift
        xx, xy, yy = (float((here * a * b).sum()) / mass for a, b in ((x, x), (x, y), (y, y)))
        return Place(at, np.array([[xx, xy], [xy, yy]]) - np.outer(shift, shift)), mass


@dataclass(frozen=True)
class Estimate:
    """Of the pinger, in odom."""

    place: Place
    yaw: float  # [rad] the way to it
    yaw_variance: float
    at: str | None  # the task it is at, once decided
    times_heard: int
    id: int  # another one is another place, not a better estimate of the same


class Locator:
    """The pinger's place, in odom. ``tasks`` are the props it may be at.

    What it knows is kept in a frame of its own, odom as it was at the start, so that re-zeroing
    odom changes one transform and spoils nothing. ``times_heard`` counts the pings."""

    def __init__(self, tasks: Sequence[str]):
        self.tasks = tuple(tasks)
        self._id = 0
        self.reset()

    def reset(self) -> None:
        """Forgets everything: a new run, or another pinger."""
        self._places: dict[str, Place] = {}
        self._origin, self._yaw = np.zeros(2), 0.0  # odom's, in the frame of its own
        self._forget_pings()

    def _forget_pings(self) -> None:
        self._heard: deque[Bearing] = deque(maxlen=MEMORY)
        self.times_heard = 0
        self._frequency = 0.0
        self._grid: Grid | None = None
        self._at: str | None = None
        self._found: Estimate | None = None  # in the frame of its own
        self._last: np.ndarray | None = None  # place found

    def rezero(self, x: float, y: float, yaw: float) -> None:
        """odom now starts at x, y, yaw of the odom it was."""
        self._origin = self._origin + _turn(self._yaw) @ [x, y]
        self._yaw += yaw

    def see(self, places: Mapping[str, Place]) -> None:
        """Where tasks are, all that is known at a time: a map that is corrected moves as a whole."""
        turn, moved = _turn(self._yaw), False
        for task, place in places.items():
            known = self._places.get(task)
            place = Place(self._origin + turn @ place.position, turn @ place.covariance @ turn.T)
            self._places[task] = place
            moved |= known is None or np.linalg.norm(place.position - known.position) > MOVED
        if moved:
            self._conclude()

    def forget(self, tasks: Iterable[str]) -> None:
        """Nobody knows where these are any more: the map that had them is another course's."""
        for task in tasks:
            self._places.pop(task, None)
            if self._at == task:
                self._at = None
        self._conclude()

    def hear(self, heard: Bearing, frequency: float) -> None:
        if self.times_heard and abs(frequency - self._frequency) > RETUNED:
            self._forget_pings()
        self._frequency = frequency
        position = self._origin + _turn(self._yaw) @ heard.position
        heard = replace(heard, position=position, azimuth=float(wrap(heard.azimuth + self._yaw)))
        self._heard.append(heard)
        self.times_heard += 1
        if self._grid is None:
            self._grid = Grid(position)
        self._grid.update(heard)
        self._conclude()

    def probabilities(self) -> dict[str, float]:
        """Of the pinger being at each task; empty while the place of one is not known. All the
        pings count, also those from before that: a place that moved is judged by them again."""
        if not self.tasks or any(task not in self._places for task in self.tasks):
            return {}
        places = [self._places[task] for task in self.tasks]
        found = task_probabilities(self._heard, places)
        return dict(zip(self.tasks, found.tolist(), strict=True))

    def peak(self) -> tuple[Place, float] | None:
        """The grid's best place, in odom, and the probability of it: over a half it is found."""
        if self._grid is None:
            return None
        place, mass = self._grid.peak()
        return self._in_odom(place), mass

    def estimate(self) -> Estimate | None:
        """None until it is known which task the pinger is at, or the grid has found a place."""
        found = self._found
        if found is None:
            return None
        yaw = float(wrap(found.yaw - self._yaw))
        return replace(found, place=self._in_odom(found.place), yaw=yaw)

    def _conclude(self) -> None:
        if self._grid is None:
            return
        if self.times_heard >= MIN_PINGS and (likely := self.probabilities()):
            likeliest = max(likely, key=likely.get)
            if likely[likeliest] >= DECIDED:
                self._at = likeliest
            elif self._at != likeliest:  # in doubt it stays where it was, but not against the odds
                self._at = None
        if self._at is not None:
            place, more = self._places[self._at], PLACE_SIGMA**2
        else:
            place, mass = self._grid.peak()
            if mass < CONVERGED:
                self._found = None
                return
            more = self._bias(place)
        place = Place(place.position, place.covariance + more * np.eye(2))

        if self._last is None or np.linalg.norm(place.position - self._last) > NEAR:
            self._id += 1
            self._found = None
        self._last = place.position
        x, y = place.position - self._heard[-1].position
        distance = float(np.hypot(x, y))
        near = self._found is not None and distance < FREEZE
        spread = float(np.trace(place.covariance)) / 2.0 / max(distance, FREEZE) ** 2
        self._found = Estimate(
            place=place,
            yaw=self._found.yaw if near else float(np.arctan2(y, x)),
            yaw_variance=min(spread, UNIFORM**2),
            at=self._at,
            times_heard=self.times_heard,
            id=self._id,
        )

    def _in_odom(self, place: Place) -> Place:
        back = _turn(-self._yaw)
        return Place(back @ (place.position - self._origin), back @ place.covariance @ back.T)

    def _bias(self, place: Place) -> float:
        """[m^2] The variance that neither more pings nor `OWN_ERRORS` account for: the array's error
        changes as it turns, which matters least from nearest to ``place``, and odometry's."""
        nearest = min(float(np.linalg.norm(place.position - b.position)) for b in self._heard)
        sigma = float(np.median([b.sigma for b in self._heard]))
        return (sigma * nearest) ** 2 + POSITION_SIGMA**2
