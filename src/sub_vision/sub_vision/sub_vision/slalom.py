"""The slalom: poles, each tracked as a point, and the rows they stand in."""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from sub_description.game import hanging
from sub_vision.drift import Fix, latest
from sub_vision.frame import Features, Frame, Thing
from sub_vision.gate import Gates
from sub_vision.pose import apart, spread, wrap
from sub_vision.tracker import Measurement, PropTracker, Track

# How well a row keeps its spacing, and the most a white pole of it may be off that [m]
ROW_SIGMA, MAX_OFF = 0.05, 0.35
# A row is square to the way, but for this [rad]
MAX_TURN = math.radians(50.0)
# A row's poles stand in one line, but for this [rad]
IN_LINE = 0.35
# A pole is a gate's leg or divider if so much of its views are of that: what stands behind those
# moves out of line as the vehicle moves
MOSTLY = 0.6
# Votes by which a pole must be called red to be believed, and to stay so: a row placed by a white pole
# is one to run into
SURE, STILL = 6.0, 2.0
# By every so many votes that it leads by it is less likely, e times, that a red pole is a white one
DOUBT = 2.6


class Poles(PropTracker):
    labels = frozenset(("red_pole", "white_pole"))
    spacing = 0.5
    # Under water from end to end: the red divider of a gate that nobody knows yet would reach up to
    # the surface, being shorter than a pole and nearer than one of its size
    limits = (-np.inf, -0.6)
    reach = 4.0
    turns = False
    votes_by_label = True
    stretch = (0.25, 0.015)  # models draw thin things wider
    cut = 1.0
    most = 32
    views = True

    def __init__(self, slalom: dict, gates: Gates, numbers=None):
        super().__init__(numbers)
        self._gates = gates
        height = slalom["pole_height"]
        outline = hanging((0.0, 0.0, 0.0), slalom["pole_diameter"], height)
        ends = np.array([(0.0, 0.0, height / 2.0), (0.0, 0.0, -height / 2.0)])
        self._features = Features([Thing("red_pole", outline, ends)], [0])

    def rests(self, frame: Frame) -> tuple[float, float]:
        # Moored at different heights
        return 0.55 * frame.floor, 0.2 * abs(frame.floor)

    def process(self, frame: Frame) -> list[Measurement]:
        """Networks take a gate's divider and legs for red poles, which being longer or shorter
        would stand before or behind it. Those are left out, or forgotten once there is a gate."""
        among = frame.left(self.labels)
        if self._gates.tracks and (len(among) or self.tracks):
            views = [view for track in self.tracks for view in track.views]
            views += [(frame.camera.position, frame.sides(d)) for d in among]
            seen_from, sides = (np.array(part) for part in zip(*views, strict=True))
            posts = self._gates.posts_among(seen_from, sides[:, [1, 3]])
            counts = [len(t.views) for t in self.tracks]
            *of_tracks, now = np.split(posts, np.cumsum(counts))
            for d in among[now]:
                frame.free[d] = False
            both = zip(self.tracks, of_tracks, strict=True)
            self.tracks = [t for t, posts in both if posts.sum() <= MOSTLY * len(posts)]
        return super().process(frame)


def red_ones(
    poles: list[Track], way: float, spacing: float, believed: Collection[int] = ()
) -> list[Track]:
    """Which of ``poles`` are red, no two of them side by side. Of three in one line, ``spacing``
    apart across the ``way``, it is the middle one, unless they were surely called otherwise. Else
    it was called so often, and more often than the one beside it; one of those ``believed`` to be
    red so far, by their numbers, less so."""
    beside: list[dict[int, float]] = [{} for _ in poles]  # which ones, and their bearings
    for (i, a), (j, b) in itertools.permutations(enumerate(poles), 2):
        x, y = b.mean[:2] - a.mean[:2]
        bearing = math.atan2(y, x)
        askew = math.remainder(bearing - way - math.pi / 2.0, math.pi)
        if abs(math.hypot(x, y) - spacing) < MAX_OFF and abs(askew) < MAX_TURN:
            beside[i][j] = bearing
    lead = [t.votes["red_pole"] - t.votes["white_pole"] for t in poles]

    middle, ends = set(), set()
    for i, others in enumerate(beside):
        for (j, a), (k, b) in itertools.combinations(others.items(), 2):
            otherwise = lead[i] <= -SURE and max(lead[j], lead[k]) >= SURE
            if math.pi - abs(wrap(a - b)) < IN_LINE and not otherwise:
                middle.add(i)
                ends |= {j, k}

    def called_red(i: int) -> bool:
        rival = max((lead[j] for j in beside[i]), default=0.0)
        return lead[i] - max(0.0, rival) >= (STILL if poles[i].id in believed else SURE)

    red: list[int] = []
    for i in sorted(range(len(poles)), key=lambda i: (i not in middle, -lead[i])):
        if (i in middle or (i not in ends and called_red(i))) and not beside[i].keys() & red:
            red.append(i)
    return [poles[i] for i in sorted(red)]


@dataclass(frozen=True)
class Row:
    """A red pole and the white ones beside it. ``fix`` is the red pole's middle and the way
    through."""

    fix: Fix
    red: Track
    whites: int

    @property
    def pose(self) -> np.ndarray:
        return self.fix.pose


def _drifted(one: Track, other: Track) -> float:
    """How far odometry has drifted between when the two were last seen [m], one sigma."""
    earlier, later = sorted((one.moment, other.moment), key=lambda moment: moment.stamp)
    return spread(later.drift(earlier, one.mean))


@dataclass(frozen=True)
class _White:
    """A white pole beside a red one, and how badly it fits there."""

    cost: float
    at: np.ndarray
    covariance: np.ndarray
    yaw: float  # of the row, by the two


def row(red: Track, whites: list[Track], way: tuple[float, float], spacing: float) -> Row:
    """The row that ``red`` stands in, ``whites`` being all that are not red. ``way`` is the yaw
    expected of it and its sigma. The rows are 2 m apart and set off sideways: a white pole is this
    row's if it is ``spacing`` from the red one, and about square to the way; unless odometry may
    have drifted from one pole to the next between the two."""
    middle = red.mean
    whites = [w for w in whites if abs(apart(w.mean, middle) - spacing) <= MAX_OFF]
    whites = [w for w in whites if _drifted(w, red) <= MAX_OFF]
    moment = latest(t.moment for t in (red, *whites))
    covariance = red.covariance(moment)[:3, :3]
    beside: dict[int, _White] = {}  # by the side: 1 left, -1 right
    for white in whites:
        at = white.mean
        x, y = float(at[0] - middle[0]), float(at[1] - middle[1])
        distance = math.hypot(x, y)
        off = abs(distance - spacing)
        own = white.covariance(moment)[:2, :2]
        side = 1 if wrap(math.atan2(y, x) - way[0]) > 0.0 else -1
        yaw = wrap(math.atan2(y, x) - side * math.pi / 2.0)
        along = np.array([x, y]) / distance
        sigma = math.sqrt(along @ (covariance[:2, :2] + own) @ along + ROW_SIGMA**2)
        askew = wrap(yaw - way[0])
        if off > 3.0 * sigma or abs(askew) > MAX_TURN:
            continue
        cost = (off / sigma) ** 2 + (askew / way[1]) ** 2
        if side not in beside or cost < beside[side].cost:
            beside[side] = _White(cost, at, own, yaw)
    if len(beside) == 2 and abs(wrap(beside[1].yaw - beside[-1].yaw)) > IN_LINE:
        # They do not stand in one line with it: one is another row's
        beside.pop(max(beside, key=lambda side: beside[side].cost))

    # Least squares over x, y and yaw. Where each pole is, how far to the left of the red one, and
    # the inverse of its covariance
    poles = [(middle, 0.0, np.linalg.inv(covariance[:2, :2]))]
    for side, white in beside.items():
        weight = np.linalg.inv(white.covariance + ROW_SIGMA**2 * np.eye(2))
        poles.append((white.at, side * spacing, weight))
    state = np.array([*middle[:2], next(iter(beside.values())).yaw if beside else way[0]])
    for _ in range(2):
        x, y, yaw = state.tolist()
        c, s = math.cos(yaw), math.sin(yaw)
        normal, gradient = np.zeros((3, 3)), np.zeros(3)
        normal[2, 2] = 1.0 / way[1] ** 2
        gradient[2] = math.remainder(way[0] - yaw, math.tau) / way[1] ** 2
        for at, left, weight in poles:
            jacobian = np.array([(1.0, 0.0, -left * c), (0.0, 1.0, -left * s)])
            weighted = jacobian.T @ weight
            normal += weighted @ jacobian
            gradient += weighted @ (at[0] - x + left * s, at[1] - y - left * c)
        state = state + np.linalg.solve(normal, gradient)
    # All of them are off by much the same: by the focal length, by what odometry has drifted. So
    # together they are no surer of the place than one, only of the yaw
    said = [float(np.trace(weight)) for *_, weight in poles]
    alike = math.sqrt(sum(said) ** 2 / sum(s * s for s in said))
    wider = np.diag([alike, alike, 1.0])
    full = np.zeros((4, 4))
    full[np.ix_((0, 1, 3), (0, 1, 3))] = wider @ np.linalg.inv(normal) @ wider
    full[2, 2] = covariance[2, 2]
    if len(beside) < 2:
        # It may be a white one after all, and the row a spacing to the side
        lead = red.votes["red_pole"] - red.votes["white_pole"]
        left = np.array([-math.sin(state[2]), math.cos(state[2])])
        full[:2, :2] += spacing**2 * math.exp(-max(0.0, lead) / DOUBT) * np.outer(left, left)
    pose = np.array([*state[:2], middle[2], wrap(state[2])])
    return Row(Fix(pose, full, moment), red, len(beside))
