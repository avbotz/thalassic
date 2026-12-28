"""The slalom's poles, each tracked as a point, and the rows they stand in."""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from sub_description.game import Game, hanging
from sub_vision.course import Pose, kind_of
from sub_vision.drift import Fix, latest
from sub_vision.estimate import LastingErrors
from sub_vision.frame import Features, Frame, Thing
from sub_vision.gate import Gates
from sub_vision.our_course import NamedProp, OurCourse, UntilMoved
from sub_vision.pose import apart, mean_angle, rot_z, spread, wrap
from sub_vision.track import Track
from sub_vision.tracker import Measurement, PropTracker

SPACING_SIGMA = 0.05  # [m]
MAX_WHITE_POLE_OFFSET = 0.35  # [m]
MAX_ROW_TURN = math.radians(50.0)
MAX_BEND = 0.35  # [rad]
LEG_VIEWS_SHARE = 0.6
RED_VOTES = 6.0  # to be red: the vehicle would run into a row placed by a white pole
STILL_RED_VOTES = 2.0
VOTES_PER_LOG_ODDS = 2.6
BEYOND_THE_GATE = 1.0  # [m]
MIN_ROW_DISTANCE = 1.0  # [m]
MOST_ROWS_APART = 3.3
# [rad] sigma of a row's yaw by the gate, and by the other rows
YAW_BY_THE_GATE = math.radians(30.0)
YAW_BY_THE_ROWS = math.radians(10.0)
LEG_DISTANCE_SIGMA = 0.1
MAX_LEG_SIGMAS = 3.0


class Poles(PropTracker):
    labels = frozenset(("red_pole", "white_pole"))
    spacing = 0.5
    height_limits = (-np.inf, -0.6)  # all under water, unlike a gate's divider
    reach = 4.0
    turns = False
    votes_by_label = True
    errors = LastingErrors(stretch=(0.25, 0.015))  # models draw thin things wider
    cut_box_factor = 1.0
    most = 32
    remembers_views = True

    def __init__(self, game: Game, gates: Gates, numbers: Iterator[int]):
        super().__init__(numbers)
        self._gates = gates
        slalom = game.props["slalom"]
        height = slalom["pole_height"]
        outline = hanging((0.0, 0.0, 0.0), slalom["pole_diameter"], height)
        ends = np.array([(0.0, 0.0, height / 2.0), (0.0, 0.0, -height / 2.0)])
        self._features = Features([Thing("red_pole", outline, ends)], [0])

    def rests(self, frame: Frame) -> tuple[float, float]:
        return 0.55 * frame.floor, 0.2 * abs(frame.floor)

    def process(self, frame: Frame) -> list[Measurement]:
        if self._gates.tracks:
            self._leave_out_the_gates_posts(frame)
        return super().process(frame)

    def _leave_out_the_gates_posts(self, frame: Frame) -> None:
        """Networks take its divider and legs for red poles, nearer or farther than it is."""
        among = frame.untaken(self.labels)
        views = [view for track in self.tracks for view in track.views]
        views += [(frame.camera.position, frame.sides(d)) for d in among]
        if not views:
            return
        seen_from, sides = (np.array(part) for part in zip(*views, strict=True))
        are_posts = self._gates.posts_among(seen_from, sides[:, [1, 3]])
        ends = np.cumsum([len(t.views) for t in self.tracks])
        *of_tracks, now = np.split(are_posts, ends)
        for d in among[now]:
            frame.free[d] = False
        both = zip(self.tracks, of_tracks, strict=True)
        self.tracks = [t for t, posts in both if posts.sum() <= LEG_VIEWS_SHARE * len(posts)]


def red_ones(
    poles: list[Track], way: float, spacing: float, believed: Collection[int]
) -> list[Track]:
    """The middle of three in line across the ``way``, unless clearly called white."""
    beside = _neighbours(poles, way, spacing)
    lead = [t.votes.lead("red_pole", "white_pole") for t in poles]
    middle, ends = set(), set()
    for i, others in enumerate(beside):
        for (j, a), (k, b) in itertools.combinations(others.items(), 2):
            is_white = lead[i] <= -RED_VOTES and max(lead[j], lead[k]) >= RED_VOTES
            if math.pi - abs(wrap(a - b)) < MAX_BEND and not is_white:
                middle.add(i)
                ends |= {j, k}

    def is_called_red(i: int) -> bool:
        rival = max((lead[j] for j in beside[i]), default=0.0)
        enough = STILL_RED_VOTES if poles[i].id in believed else RED_VOTES
        return lead[i] - max(0.0, rival) >= enough

    red: list[int] = []
    for i in sorted(range(len(poles)), key=lambda i: (i not in middle, -lead[i])):
        is_red = i in middle or (i not in ends and is_called_red(i))
        if is_red and not beside[i].keys() & red:
            red.append(i)
    return [poles[i] for i in sorted(red)]


def _neighbours(poles: list[Track], way: float, spacing: float) -> list[dict[int, float]]:
    beside: list[dict[int, float]] = [{} for _ in poles]
    for (i, a), (j, b) in itertools.permutations(enumerate(poles), 2):
        x, y = b.mean[:2] - a.mean[:2]
        bearing = math.atan2(y, x)
        askew = math.remainder(bearing - way - math.pi / 2.0, math.pi)
        if abs(math.hypot(x, y) - spacing) < MAX_WHITE_POLE_OFFSET and abs(askew) < MAX_ROW_TURN:
            beside[i][j] = bearing
    return beside


@dataclass(frozen=True)
class Row:
    fix: Fix
    red: Track
    whites: int

    @property
    def pose(self) -> np.ndarray:
        return self.fix.pose


@dataclass(frozen=True)
class _White:
    misfit: float  # [chi²]
    at: np.ndarray
    covariance: np.ndarray
    yaw: float


YawAndSigma = tuple[float, float]


def row_of(red: Track, whites: list[Track], way: YawAndSigma, spacing: float) -> Row:
    """``whites`` are all that are not red, ``way`` is the row's expected yaw."""
    whites = [w for w in whites if abs(apart(w.mean, red.mean) - spacing) <= MAX_WHITE_POLE_OFFSET]
    whites = [w for w in whites if _drifted(w, red) <= MAX_WHITE_POLE_OFFSET]
    moment = latest(t.moment for t in (red, *whites))
    covariance = red.covariance(moment)[:3, :3]
    beside: dict[int, _White] = {}  # 1: left, -1: right
    for side, white in _fitting(red, whites, way, spacing, moment, covariance):
        if side not in beside or white.misfit < beside[side].misfit:
            beside[side] = white
    if len(beside) == 2 and abs(wrap(beside[1].yaw - beside[-1].yaw)) > MAX_BEND:
        # Not in line: one is another row's
        beside.pop(max(beside, key=lambda side: beside[side].misfit))

    # Where each is, how far left of the red one, and its inverse covariance
    poles = [(red.mean, 0.0, np.linalg.inv(covariance[:2, :2]))]
    for side, white in beside.items():
        weight = np.linalg.inv(white.covariance + SPACING_SIGMA**2 * np.eye(2))
        poles.append((white.at, side * spacing, weight))
    first_yaw = next(iter(beside.values())).yaw if beside else way[0]
    level, level_covariance = _least_squares(poles, first_yaw, way)
    full = np.zeros((4, 4))
    full[np.ix_((0, 1, 3), (0, 1, 3))] = level_covariance
    full[2, 2] = covariance[2, 2]
    if len(beside) < 2:
        # It may be a white one, and the row a spacing to the side
        lead = red.votes.lead("red_pole", "white_pole")
        left = np.array([-math.sin(level[2]), math.cos(level[2])])
        full[:2, :2] += (
            spacing**2 * math.exp(-max(0.0, lead) / VOTES_PER_LOG_ODDS) * np.outer(left, left)
        )
    pose = np.array([*level[:2], red.mean[2], wrap(level[2])])
    return Row(Fix(pose, full, moment), red, len(beside))


def _drifted(one: Track, other: Track) -> float:
    earlier, later = sorted((one.moment, other.moment), key=lambda moment: moment.stamp)
    return spread(later.drift(earlier, one.mean))


def _fitting(
    red: Track,
    whites: list[Track],
    way: YawAndSigma,
    spacing: float,
    moment,
    covariance: np.ndarray,
) -> Iterator[tuple[int, _White]]:
    for white in whites:
        x, y = float(white.mean[0] - red.mean[0]), float(white.mean[1] - red.mean[1])
        distance = math.hypot(x, y)
        off = abs(distance - spacing)
        own = white.covariance(moment)[:2, :2]
        side = 1 if wrap(math.atan2(y, x) - way[0]) > 0.0 else -1
        yaw = wrap(math.atan2(y, x) - side * math.pi / 2.0)
        along = np.array([x, y]) / distance
        sigma = math.sqrt(along @ (covariance[:2, :2] + own) @ along + SPACING_SIGMA**2)
        askew = wrap(yaw - way[0])
        if off <= 3.0 * sigma and abs(askew) <= MAX_ROW_TURN:
            misfit = (off / sigma) ** 2 + (askew / way[1]) ** 2
            yield side, _White(misfit, white.mean, own, yaw)


def _least_squares(
    poles: list[tuple], yaw: float, way: YawAndSigma
) -> tuple[np.ndarray, np.ndarray]:
    state = np.array([*poles[0][0][:2], yaw])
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
    # All are off alike: together they are surer of the yaw, but not of the place
    said = [float(np.trace(weight)) for *_, weight in poles]
    alike = math.sqrt(sum(said) ** 2 / sum(s * s for s in said))
    wider = np.diag([alike, alike, 1.0])
    return state, wider @ np.linalg.inv(normal) @ wider


class Rows:
    def __init__(self, game: Game, poles: Poles):
        self._gate, self._slalom = game.props["gate"], game.props["slalom"]
        self._spacing = self._slalom["spacing"]
        self._names = [f"slalom_{i + 1}" for i in range(len(self._slalom["rows"]))]
        self._poles = poles
        self._red: set[int] = set()
        self._made = UntilMoved()

    def rebase(self) -> None:
        self._made.forget()

    def find(self, course: OurCourse, unknown_gate: Mapping[str, Pose]) -> dict[str, Row]:
        """Not by what was seen: a leg taken for a pole would have turned the map."""
        places = [course.places[name][0] for name in self._names if name in course.places]
        poles = [
            pole
            for pole in self._poles.tracks
            if pole.confirmed
            and not pole.lost
            # A start across the pool has the course on this side of the gate, but is mapped
            and (places or course.ahead(pole.mean) > BEYOND_THE_GATE)
        ]
        if unknown_gate and poles:
            poles = [pole for pole in poles if not self._is_a_leg(pole, unknown_gate)]
        given = (
            tuple(tuple(np.round(place, 1)) for place in places),
            tuple(round(number, 2) for number in course.entrance),
        )
        return self._made.get(course.now, poles, given, lambda: self._make(poles, course))

    def _is_a_leg(self, pole: Track, places: Mapping[str, Pose]) -> bool:
        """A leg is longer: it is farther away than a pole that looks the same."""
        gate, around = places["gate"]
        across = self._gate["half_width"] * rot_z(gate[3])[:2, 1]
        longer = self._gate["height"] / self._slalom["pole_height"]
        seen_from, at = pole.seen_from[:2], pole.mean[:2]
        away = longer * (at - seen_from)
        doubt = around[:2, :2] + (LEG_DISTANCE_SIGMA * math.hypot(*away)) ** 2 * np.eye(2)
        legs = (gate[:2] + across, gate[:2] - across)
        as_a_leg = min(_sigmas(seen_from + away - leg, doubt) for leg in legs)
        rows = (pose for name, pose in places.items() if kind_of(name) == "slalom")
        as_a_pole = (_sigmas(at - row[:2], own[:2, :2]) for row, own in rows)
        return as_a_leg < min((MAX_LEG_SIGMAS, *as_a_pole))

    def _make(self, poles: list[Track], course: OurCourse) -> dict[str, Row]:
        mapped = [name for name in self._names if name in course.places]
        rows = self._turn_lone_ones(self._stand_in(poles, course, mapped))
        rows.sort(key=lambda row: (-row.whites, -row.red.times_seen))
        rows = rows[: len(self._names)]
        self._red = {row.red.id for row in rows}
        rows.sort(key=lambda row: course.ahead(row.pose))
        names = self._names
        if len(mapped) == len(names):

            def total_off(some: tuple[str, ...]) -> float:
                return sum(course.off(name, row.red) for name, row in zip(some, rows, strict=True))

            names = min(itertools.permutations(names, len(rows)), key=total_off)
        return dict(sorted(zip(names, rows, strict=False)))

    def _stand_in(self, poles: list[Track], course: OurCourse, mapped: list[str]) -> list[Row]:

        def off(red: Track) -> float:
            if not mapped:
                return course.off_the_lane(red)
            return min(course.off(name, red) for name in mapped)

        def way(red: Track) -> YawAndSigma:
            if not mapped:
                return course.entrance[2], YAW_BY_THE_GATE
            pose, covariance = course.places[min(mapped, key=lambda name: course.off(name, red))]
            return float(pose[3]), math.sqrt(covariance[3, 3])

        rows: list[Row] = []

        def is_next(red: Track) -> bool:
            steps = [apart(red.mean, row.pose) for row in rows]
            return not rows or MIN_ROW_DISTANCE < min(steps) < MOST_ROWS_APART

        reds = red_ones(poles, course.entrance[2], self._spacing, self._red)
        whites = [pole for pole in poles if pole not in reds]
        reds = sorted((red for red in reds if off(red) < math.inf), key=off)
        while red := next(filter(is_next, reds), None):
            rows.append(row_of(red, whites, way(red), self._spacing))
        return rows

    def _turn_lone_ones(self, rows: list[Row]) -> list[Row]:
        yaws = [row.pose[3] for row in rows if row.whites]
        if not yaws:
            return rows
        way = mean_angle(yaws), YAW_BY_THE_ROWS
        return [row if row.whites else row_of(row.red, [], way, self._spacing) for row in rows]


def _sigmas(off: np.ndarray, covariance: np.ndarray) -> float:
    return math.sqrt(off @ np.linalg.solve(covariance, off))


def name_rows(rows: Mapping[str, Row]) -> dict[str, NamedProp]:
    return {name: NamedProp(row.red, row.fix) for name, row in rows.items()}
