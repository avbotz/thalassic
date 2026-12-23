"""From detections to the props of our course, by name. No ROS here: the simulator feeds it as the
cameras' node does."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory

from sub_description.game import Game
from sub_vision.bins import Bins
from sub_vision.board import Boards
from sub_vision.course import CourseMap, Pose
from sub_vision.detection import Detection, View
from sub_vision.frame import Frame, usable
from sub_vision.gate import NEAR_THE_START, Gates
from sub_vision.lying import FEET, Crates, Objects, Paths, Tables
from sub_vision.octagon import Hangings, fit_octagon, octagon_yaw
from sub_vision.pose import apart, relative, rot_z, wrap
from sub_vision.slalom import Poles, Row, red_ones, row
from sub_vision.tracker import CONFIRM_SIGHTINGS, DIAGONAL, DRIFT, Measurement, PropTracker, Track

__all__ = ["Measurement", "Perception", "PropEstimate"]

# The label `recent` counts the sightings of the last seconds
RECENT = 3.0
# What the poles, the pictures in the crates or the octagon's make together is worked out again when
# they were seen again, but no sooner than this [s]
REMAKE_AFTER = 0.2
# A prop is not seen for this long at most [s] when one frame does not show it
LONGEST_PERIOD = 0.5
# Another prop takes over a name once it was seen for this long [s] and fits this much better [m];
# or if the last one was not seen where it should be for a while [s]
TAKE_OVER_AFTER, TAKE_OVER, GIVE_UP_AFTER = 3.0, 1.0, 5.0
# Our gate is within this of where the vehicle was pointed, less the start heading [rad], and while
# nobody has seen it, it is taken to be this far ahead [m]
GATE_BEARING, GATE_AHEAD = math.radians(60.0), 3.5
# Every time that a track was seen twice as often makes up for a metre, up to so many
EVIDENCE = 4.0
# A track this far [m] from where the map puts a prop is another course's; one within two sigma of
# that and this near [m] is ours
OFF_THE_MAP, ON_THE_MAP = 6.0, 1.0
# The votes by which a picture must lead to be named, and those for which basket is which: more than
# there are in the second or two that a network may take one picture for another
CLEAR, SURE = 3.0, 6.0
# The first row is farther beyond the gate than this [m], and the red poles of two rows are at least
# and at most so far apart
ROWS_BEYOND, ROWS_APART = 1.0, (1.0, 3.3)
# A pole whose estimate has moved by more sigmas than this is something else, a gate's leg perhaps
STRAYED = 2.0
# The first marker is nearer the gate than this, the second farther [m]
PATH_BREAK = 4.5
# The bins' pictures are at most this far apart [m]
BINS_ACROSS = 1.3
# The sigma of a yaw that nobody measured [rad]
ANY_YAW = 2.0
LEVEL = [0, 1, 3]  # x, y and yaw of a pose
Level = tuple[float, float, float]
# The props that a course map holds; the others are on these
MAPPED = ("path_", "slalom_", "bin_", "torpedo_board", "octagon", "table")
# How far off a map that a run wrote may be [m]
SAVED_SIGMA = 0.4


@dataclass(frozen=True)
class PropEstimate:
    """``pose`` is ``[x, y, z, yaw]`` in odom. ``id`` is the track's behind the name; 0, with
    ``times_seen`` 0, says that only the course map tells. ``stamp`` [s] is of the last sighting."""

    name: str
    pose: np.ndarray
    covariance: np.ndarray
    times_seen: int
    stamp: float
    id: int = 0
    labels: dict[str, str] = field(default_factory=dict)


class Perception:
    """Tracks what both cameras find and names what is on our course. ``floor`` is the z of the
    pool's, if known better than from the game; ``skipped`` counts what could not be used, by what
    was wrong.

    Before a gate was passed only one within ``gate_within`` [m] of the release point is ours, and
    roughly where the start heading says it is; or one near the course map's."""

    def __init__(self, game: Game, course_map: CourseMap | None = None, gate_within: float = 7.0):
        if course_map is not None and (unknown := set(course_map.props) - set(game.prop_names())):
            raise ValueError(f"the course map has unknown props: {', '.join(sorted(unknown))}")
        self.game = game
        self.floor: float | None = None
        self.skipped: Counter = Counter()
        self._map, self._gate_within = course_map, gate_within
        self._heading: float | None = None
        self._templates = Path(get_package_share_directory("sub_vision")) / "templates"
        self.reset()

    def set_start_heading(self, heading: float | None) -> None:
        """The gate's bearing from the vehicle's heading at the release [rad]; None: unknown."""
        self._heading = None if heading is None or not math.isfinite(heading) else heading

    def reset(self, new_origin: tuple[float, float, float] | None = None) -> None:
        """Odom was re-zeroed: at a new run, which knows no more than the course map; or during one,
        with the new origin's x, y and yaw in the old frame. Then everything is carried over."""
        self._last: dict[str, View] = {}
        self._placed: dict[str, Pose] = {}  # where the map puts its props
        self._made: dict[str, tuple] = {}
        if new_origin is not None and np.isfinite(new_origin).all():
            for tracker in self._trackers():
                for track in tracker.tracks:
                    track.rebase(new_origin)
            self._start = self._gates.start = relative(self._start, new_origin)
            if self._octagon is not None:
                number, at = self._octagon
                self._octagon = number, relative(at, new_origin)
            return
        game, numbers = self.game, itertools.count(1)
        self._gates = Gates(game, self._templates, numbers)
        if self._map is not None and self._map.gate is not None:
            if apart(self._map.gate, (0.0, 0.0)) > NEAR_THE_START:
                self._gates.near_the_start = 0.0  # the vehicle starts at the course's other end
        self._poles = Poles(game.props["slalom"], self._gates, numbers)
        self._boards = Boards(game, self._templates, numbers)
        self._paths = Paths(game, numbers)
        self._crates = Crates(game, numbers)
        self._images = Hangings(game, self._gates, numbers)
        self._tables = Tables(game, numbers)
        self._objects = Objects(game, self._tables, numbers)
        self._bins = Bins(game.crates, numbers)
        # What tracks the props that a map has, by how their names start
        self._mapped = {
            "gate": self._gates,
            "path_": self._paths,
            "slalom_": self._poles,
            "bin_": self._crates,
            "torpedo_board": self._boards,
            "table": self._tables,
        }
        # In the order in which they pick from the detections: what is the gate's is not a pole and
        # not the octagon's
        first = (self._gates, self._boards, self._poles, self._images)
        self._by_camera: dict[str, tuple[PropTracker, ...]] = {
            # From ahead a crate's walls hide its picture: one that is in view is on the board
            "front": (*first, self._paths, self._tables),
            "down": (self._crates, self._paths, self._tables, self._objects),
        }
        self._start = self._gates.start = np.zeros(4)  # the vehicle's pose at the release
        self._stamp = self._now = 0.0  # of the last frame, and when the props were last asked for
        self._passed: Track | None = None  # the gate the vehicle went through
        self._before: dict[int, bool] = {}  # the gates that the camera was in front of
        self._held: dict[str, Track] = {}  # the tracks last chosen, by what for
        self._behind: dict[str, Track] = {}  # the tracks behind the names
        self._crate_ids: dict[str, int] = {}
        self._red: set[int] = set()  # the poles that rows were made of last
        self._numbers = numbers
        self._octagon: tuple[int, np.ndarray] | None = None  # its id and pose

    def _trackers(self) -> Iterable[PropTracker]:
        return dict.fromkeys(itertools.chain(*self._by_camera.values()))

    def process(
        self,
        view: View,
        detections: Collection[Detection],
        image: np.ndarray | None = None,
        looked_for: Collection[str] | None = None,
    ) -> list[Measurement]:
        """Takes in one frame. ``image`` lets it read the gate's panels and the torpedo board;
        ``looked_for`` are the labels whose networks ran on all of it, None if all did: only those
        can be missing."""
        if view.camera not in self._by_camera or not usable(view):
            self.skipped["view"] += 1
            return []
        last = self._last.get(view.camera)
        elapsed = math.inf if last is None else view.stamp - last.stamp
        if elapsed <= 0.0:
            self.skipped["out of order"] += 1
            return []
        self._last[view.camera], self._stamp = view, max(self._stamp, view.stamp)
        turning = 0.0
        if elapsed < 0.5:
            cosine = (float(np.sum(last.rotation * view.rotation)) - 1.0) / 2.0
            turning = math.acos(min(1.0, max(-1.0, cosine))) / elapsed
        # How long the frame speaks for: a camera that was silent tells nothing of that time
        period = 0.0 if last is None else min(elapsed, LONGEST_PERIOD)
        frame = Frame(view, detections, image, looked_for, turning, period, self._floor())
        if frame.skipped:
            self.skipped["detection"] += frame.skipped
        measurements = []
        for tracker in self._by_camera[view.camera]:
            measurements += tracker.process(frame)
        if view.camera == "front":
            self._note_passing(view.position)
        return measurements

    def _floor(self) -> float:
        return -self.game.pool_depth if self.floor is None else self.floor

    def _note_passing(self, position: np.ndarray) -> None:
        """Once the vehicle went through a gate that one stays ours, and is there whether it is seen
        or not."""
        if self._passed is not None:
            return
        before: dict[int, bool] = {}
        for track in self._gates.tracks:
            if not track.confirmed:
                continue
            x, y = _from(track.mean[LEVEL], position)
            under = position[2] < track.mean[2] and abs(y) < self.game.props["gate"]["half_width"]
            if self._before.get(track.id) and x > 0.0 and under:
                self._passed, track.kept = track, True
                return
            before[track.id] = x < 0.0
        self._before = before

    def fresh(self, name: str, since: float) -> int:
        """How often the prop, or what it is a part of, was seen since the stamp ``since`` [s]."""
        return self._behind[name].fresh(since) if name in self._behind else 0

    def props(self, stamp: float | None = None) -> list[PropEstimate]:
        """Every prop of our course that was confirmed, and the others as the course map has them.
        ``stamp`` [s] is now, if that is later than the last frame."""
        now = self._now = self._stamp if stamp is None else max(stamp, self._stamp)
        seen: dict[str, PropEstimate] = {}

        def add(
            name: str,
            track: Track,
            estimate: Pose | None = None,
            number: int | None = None,
            **labels: str,
        ) -> None:
            """``estimate`` is of when ``track`` was last seen; None: the track's own."""
            self._behind[name] = track
            pose, covariance = estimate or (track.mean.copy(), track.covariance(track.stamp))
            covariance = covariance.copy()
            covariance[DIAGONAL] += DRIFT * max(0.0, now - track.stamp)
            labels["recent"] = str(track.fresh(now - RECENT))
            number = track.id if number is None else number
            seen[name] = PropEstimate(
                name, pose, covariance, track.times_seen, track.stamp, number, labels
            )

        self._confirm_mapped()
        gate = self._our_gate()
        if gate is not None:
            roles = self._gates.roles_on(gate)
            add("gate", gate, **{f"{side}_panel": role for side, role in roles.items()})
        if self._map is not None and not self._placed:
            self._place({} if gate is None else {"gate": (gate.mean, gate.covariance(now))})

        entrance = self._entrance(gate)
        rows = self._rows(entrance, gate is not None)
        for name, found in rows.items():
            add(name, found.red, (found.pose, found.covariance))
        self._add_paths(add, entrance, rows)
        if (board := self._ours("torpedo_board", self._boards.tracks, entrance)) is not None:
            layout = self._boards.layout(board)
            add("torpedo_board", board, **({} if layout is None else {"layout": layout}))
            for opening in () if layout is None else self.game.openings(layout):
                add(f"opening_{opening.role}_{opening.size}", board, _on(board, (0.0, *opening.at)))
        self._add_bins(add, entrance)
        table = self._ours("table", self._tables.tracks, entrance)
        self._add_octagon(add, entrance, table)
        if table is not None:
            self._add_table(add, table)

        if self._map is not None:
            self._place({name: (p.pose, p.covariance) for name, p in seen.items()})
            for name, (pose, covariance) in self._placed.items():
                if name not in seen:
                    seen[name] = PropEstimate(name, pose, covariance, 0, now)
        return list(seen.values())

    def course_map(self) -> dict:
        """What this run knows of the course, as a course map's file has it. Raises ValueError if it
        knows no gate."""
        props = {p.name: p.pose for p in self.props()}
        gate = props.pop("gate", None)
        if gate is None:
            raise ValueError("no gate was found to place the props from")
        there = {
            name: relative(pose, gate[LEVEL])
            for name, pose in sorted(props.items())
            if name.startswith(MAPPED)
        }
        from_start = None
        if self._heading is not None:
            x, y, yaw = self._start[LEVEL]
            from_start = relative(gate, (x, y, yaw + self._heading))[LEVEL]
        return CourseMap(there, SAVED_SIGMA, from_start).to_dict()

    # Which track is which prop

    def _place(self, known: dict[str, Pose]) -> None:
        """Puts the map's props around those ``known``. While our gate is not among them it is taken
        to be where it should be, or nothing is placed: the others may be the next course's."""
        expected = None if "gate" in known else self._mapped_gate()
        if expected is None and "gate" not in known:
            self._placed = {}
        elif expected is None:
            self._placed = self._map.place(known)
        else:
            self._placed = self._map.place(known | {"gate": expected}) | {"gate": expected}

    def _confirm_mapped(self) -> None:
        """The course map is another witness: what is seen where it has such a prop need not be
        watched for longer."""
        for name, (pose, covariance) in self._placed.items():
            near = min(ON_THE_MAP, 2.0 * math.sqrt(covariance[0, 0]))
            kind = [t for start, t in self._mapped.items() if name.startswith(start)]
            for track in itertools.chain(*(t.tracks for t in kind)):
                if track.times_seen >= CONFIRM_SIGHTINGS and apart(track.mean, pose) < near:
                    track.confirmed = True

    def _mapped_gate(self) -> Pose | None:
        if self._map is None or self._map.gate is None or self._heading is None:
            return None
        return self._map.gate_at(self._start[LEVEL], self._heading)

    def _our_gate(self) -> Track | None:
        if self._passed is not None:
            return self._passed
        expected = self._mapped_gate()
        within = self._gate_within
        if self._map is not None and self._map.gate is not None:
            within = apart(self._map.gate, (0.0, 0.0)) + 3.0

        def may_be_ours(track: Track) -> bool:
            if expected is not None:
                return apart(track.mean, expected[0]) < max(3.0, 3.0 * self._map.sigma)
            aside = 0.0
            if self._heading is not None:
                x, y = track.mean[:2] - self._start[:2]
                aside = wrap(math.atan2(y, x) - self._start[3] - self._heading)
            return apart(track.mean, self._start) < within and abs(aside) < GATE_BEARING

        # No second gate stands there: the one seen most is it
        tracks = [t for t in self._gates.tracks if may_be_ours(t)]
        return self._pick("gate", tracks, lambda t: -2.0 * _doublings(t))

    def _entrance(self, gate: Track | None) -> Level:
        """Where our course begins and which way it goes on: our gate, or where that must be."""
        if gate is not None:
            return tuple(gate.mean[LEVEL].tolist())
        if "gate" in self._placed:
            return tuple(self._placed["gate"][0][LEVEL].tolist())
        x, y, _, yaw = self._start.tolist()
        yaw += self._heading or 0.0
        return x + GATE_AHEAD * math.cos(yaw), y + GATE_AHEAD * math.sin(yaw), yaw

    def _pick(
        self, what: str, tracks: Iterable[Track], off: Callable[[Track], float], across: float = 0.0
    ) -> Track | None:
        """The confirmed track that is least ``off`` [m], but not a new one for one that is about as
        good, nor one that fits worse as soon as that was lost from sight, unless it is a part of
        the same prop: that is ``across`` [m]."""
        tracks = list(tracks)
        sure = [(off(t), t) for t in tracks if t.confirmed and not t.lost]
        sure = [(miss, t) for miss, t in sure if miss < math.inf]
        held = self._held.get(what)
        if held in tracks and (not held.lost or self._stamp - held.stamp < GIVE_UP_AFTER):
            worst = off(held) - TAKE_OVER
            sure = [
                (miss, t) for miss, t in sure
                if t is held or (miss < worst and t.stamp - t.first[0] > TAKE_OVER_AFTER)
                or (held.lost and apart(t.mean, held.mean) < across)
            ]  # fmt: skip
        if not sure:
            return None
        self._held[what] = min(sure, key=lambda s: s[0])[1]
        return self._held[what]

    def _off(self, name: str, track: Track, entrance: Level) -> float:
        """How far a track is from where our prop of that name should be [m], less what the evidence
        for it makes up for. That is by the map; or else near the gate and beyond it, as the next
        course has the same props a lane away."""
        if name in self._placed:
            return self._off_the_map(track, self._placed[name][0])
        x, y = _from(entrance, track.mean)
        return math.hypot(x, y) + 2.0 * max(0.0, -x) - min(EVIDENCE, _doublings(track))

    def _off_the_map(self, track: Track, place: np.ndarray) -> float:
        miss = apart(track.mean, place)
        if miss > OFF_THE_MAP:
            return math.inf
        # Within what the map may be off by it is the evidence that counts
        return miss - min(2.0 * self._map.sigma, _doublings(track))

    def _ours(
        self, name: str, tracks: Iterable[Track], entrance: Level, across: float = 0.0
    ) -> Track | None:
        return self._pick(name, tracks, lambda t: self._off(name, t, entrance), across)

    def _until_moved(self, what: str, tracks: list[Track], make: Callable, *given):
        """What ``make`` made of the tracks last, if they are the same and what is ``given`` is, and
        none of them moved by a centimetre. That they were seen again is news a moment later."""
        these, seen = ([t.id for t in tracks], given), sum(t.times_seen for t in tracks)
        places = [t.mean[:3].tolist() for t in tracks]
        if what in self._made:
            before, seen_before, when, there, made = self._made[what]
            current = seen == seen_before or self._now - when < REMAKE_AFTER
            if before == these and current and all(map(_as_near, there, places)):
                return made
        made = make()
        self._made[what] = these, seen, self._now, places, made
        return made

    def _rows(self, entrance: Level, gate_known: bool) -> dict[str, Row]:
        names = [f"slalom_{i + 1}" for i in range(len(self.game.props["slalom"]["rows"]))]
        there = tuple(tuple(np.round(self._placed[n][0], 1)) for n in names if n in self._placed)
        poles = [
            track
            for track in self._poles.tracks
            if track.confirmed
            and not track.lost
            # From a start across the pool the course is on this side of the gate, but then mapped
            and (there or _from(entrance, track.mean)[0] > ROWS_BEYOND)
        ]
        steady = [t for t in poles if t.strayed() < STRAYED]
        if not gate_known and any(t.reading(0.5) == "red_pole" for t in steady):
            poles = steady  # the gate's legs may be among the others
        around = tuple(round(number, 2) for number in entrance)
        return self._until_moved(
            "rows", poles, lambda: self._make_rows(poles, names, entrance), there, around
        )

    def _make_rows(self, poles: list[Track], names: list[str], entrance: Level) -> dict[str, Row]:
        mapped = [name for name in names if name in self._placed]
        spacing = self.game.props["slalom"]["spacing"]
        reds = red_ones(poles, entrance[2], spacing, self._red)
        whites = [t for t in poles if t not in reds]

        def off(track: Track) -> float:
            return min(self._off(name, track, entrance) for name in mapped or ("",))

        def expected(track: Track) -> tuple[float, float]:
            if not mapped:
                return entrance[2], math.radians(30.0)
            nearest = min(mapped, key=lambda name: self._off(name, track, entrance))
            pose, covariance = self._placed[nearest]
            return float(pose[3]), math.sqrt(covariance[3, 3])

        def a_step_away(track: Track) -> bool:
            step = min(apart(track.mean, r.pose) for r in found)
            return ROWS_APART[0] < step < ROWS_APART[1]

        # From the red pole that fits best on: the others are a step from one that is ours
        found: list[Row] = []
        reds = sorted((t for t in reds if off(t) < math.inf), key=off)
        while red := next((t for t in reds if not found or a_step_away(t)), None):
            found.append(row(red, whites, expected(red), spacing))
        # A lone red pole's row is turned as the others are
        if turned := [r.pose[3] for r in found if r.whites]:
            others = math.atan2(np.sin(turned).sum(), np.cos(turned).sum()), math.radians(10.0)
            found = [r if r.whites else row(r.red, [], others, spacing) for r in found]
        found = sorted(found, key=lambda r: (-r.whites, -r.red.times_seen))[: len(names)]
        self._red = {r.red.id for r in found}
        found.sort(key=lambda r: _from(entrance, r.pose)[0])
        if len(mapped) == len(names):

            def total(some: tuple[str, ...]) -> float:
                return sum(self._off(n, r.red, entrance) for n, r in zip(some, found, strict=True))

            names = min(itertools.permutations(names, len(found)), key=total)
        return dict(sorted(zip(names, found, strict=False)))

    def _add_paths(self, add, entrance: Level, rows: dict[str, Row]) -> None:
        def along(place: np.ndarray) -> float:
            return _from(entrance, place)[0]

        def is_the_first(track: Track) -> bool:
            places = [
                self._placed[name][0] for name in ("path_1", "path_2") if name in self._placed
            ]
            if len(places) == 2:
                return apart(track.mean, places[0]) < apart(track.mean, places[1])
            return along(track.mean) < PATH_BREAK

        for name, first in (("path_1", True), ("path_2", False)):
            tracks = [t for t in self._paths.tracks if is_the_first(t) == first]
            if (track := self._ours(name, tracks, entrance)) is None:
                continue
            # Its ends look the same. It points to the next task, and on from the last
            pose, towards = track.mean.copy(), entrance[2]
            slalom = [r.pose for r in rows.values() if (along(r.pose) > along(pose)) == first]
            if name in self._placed:
                towards = float(self._placed[name][0][3])
            elif slalom:
                x, y = (slalom[0] - pose if first else pose - slalom[-1])[:2]
                towards = math.atan2(y, x)
            if math.cos(pose[3] - towards) < 0.0:
                pose[3] = wrap(pose[3] + math.pi)
            add(name, track, (pose, track.covariance(track.stamp)))

    def _add_bins(self, add, entrance: Level) -> None:
        mapped = [pose for name, (pose, _) in self._placed.items() if name.startswith("bin_")]
        middle = np.mean(mapped, axis=0) if mapped else None

        def off(track: Track) -> float:
            if middle is None:
                return self._off("", track, entrance)
            return self._off_the_map(track, middle)

        nearest = self._pick("bins", self._crates.tracks, off, BINS_ACROSS)
        if nearest is None:
            return
        # Twice as far, as that one may be false
        pictures = [
            t
            for t in self._crates.tracks
            if t.times_seen > 1 and not t.lost and apart(t.mean, nearest.mean) < 2.0 * BINS_ACROSS
        ]
        feet = self._floor() + FEET[0], FEET[1]
        found: dict[str, list[tuple[Track, Pose, int]]] = {role: [] for role in self.game.roles}
        placed, shown = self._until_moved(
            "bins", pictures, lambda: self._bins.place(pictures, feet), feet
        )
        for bin_ in placed:
            role, track = self.game.role_of[bin_.crate.art], bin_.track
            if track is None or track.times_seen < CONFIRM_SIGHTINGS:
                # It is known by the others
                track = max((b.track for b in placed if b.track), key=lambda t: t.times_seen)
            found[role].append((track, (bin_.pose, bin_.covariance), bin_.id))
        if not placed:
            rise = np.array([0.0, 0.0, np.mean([c.rim - c.picture for c in self.game.crates]), 0.0])
            for track in pictures:
                art = shown.get(track.id, track.reading(SURE))
                if not track.confirmed or art is None:
                    continue
                pose, covariance = track.mean + rise, track.covariance(track.stamp)
                pose[3], covariance[3, 3] = entrance[2], ANY_YAW**2
                found[self.game.role_of[art]].append((track, (pose, covariance), track.id))
        for role, some in found.items():
            if len(some) > 2:
                some = sorted(some, key=lambda s: -s[0].times_seen)[:2]
            names = self._bin_names(role, some)
            for name, (track, estimate, number) in zip(names, some, strict=False):
                self._crate_ids[name] = number
                add(name, track, estimate, number)

    def _bin_names(self, role: str, some: list[tuple[Track, Pose, int]]) -> tuple[str, ...]:
        """A name stays with its crate, and else goes to the one that the map means."""

        def unlike(names: tuple[str, ...]) -> float:
            total = 0.0
            for name, (_, (pose, _), number) in zip(names, some, strict=False):
                total += 10.0 * (self._crate_ids.get(name, number) != number)
                if name in self._placed:
                    total += apart(pose, self._placed[name][0])
            return total

        return min(itertools.permutations((f"bin_{role}_1", f"bin_{role}_2")), key=unlike)

    def _add_octagon(self, add, entrance: Level, table: Track | None) -> None:
        spec = self.game.props["octagon"]
        hanging = [t for t in self._images.tracks if not self._images.on_a_gate(t.mean)]
        pictures: dict[str, Track] = {}
        across = 2.0 * spec["radius"] + 0.5
        if (nearest := self._ours("octagon", hanging, entrance, across)) is not None:
            pictures = _by_art([t for t in hanging if apart(t.mean, nearest.mean) < across])
        tracks = [*pictures.values(), *([] if table is None else [table])]
        if not tracks:
            return
        above = None if table is None else (table.mean, table.covariance(table.stamp))
        shapes = [self._images.shapes[art] for art in pictures]
        at, covariance = self._until_moved(
            "octagon",
            tracks,
            lambda: fit_octagon(list(pictures.values()), shapes, above, spec["radius"]),
        )
        known = len(pictures) >= 2
        yaw = entrance[2]
        if known:
            yaw = octagon_yaw(at, {a: t.mean[:2] for a, t in pictures.items()}, spec["pictures"])
        pose = np.array([*at, 0.0, yaw])
        if self._octagon is None or apart(self._octagon[1], pose) > spec["radius"]:
            self._octagon = next(self._numbers), pose
        self._octagon = self._octagon[0], pose
        full = np.diag([0.0, 0.0, 0.01**2, 0.1**2 if known else ANY_YAW**2])
        full[:2, :2] = covariance
        latest = max(tracks, key=lambda t: t.stamp)
        labels = {"yaw": "known"} if known else {}
        add("octagon", latest, (pose, full), self._octagon[0], **labels)
        for art, track in pictures.items():
            x, y = track.mean[:2] - at
            pose, full = track.mean.copy(), track.covariance(track.stamp)
            pose[3] = math.atan2(y, x)
            full[3, 3] = np.trace(covariance) / 2.0 / max(0.5, x * x + y * y)
            role = self.game.role_of[art]
            add(f"image_{role}_{self.game.roles[role].images.index(art) + 1}", track, (pose, full))

    def _add_table(self, add, table: Track) -> None:
        add("table", table)
        if self._tables.way_round(table, SURE):
            rim = self.game.props["table"]["baskets"]["rim"]
            for art, (x, y, _) in self._tables.baskets.items():
                add(f"basket_{self.game.role_of[art]}", table, _on(table, (x, y, rim)))
        for art, track in _by_art(self._objects.tracks).items():
            pose, covariance = track.mean.copy(), track.covariance(track.stamp)
            pose[3], covariance[3, 3] = table.mean[3], ANY_YAW**2
            role = self.game.role_of[art]
            number = self.game.roles[role].objects.index(art) + 1
            add(f"object_{role}_{number}", track, (pose, covariance))


def _as_near(a: list[float], b: list[float]) -> bool:
    return math.dist(a, b) < 0.01


def _by_art(tracks: Iterable[Track]) -> dict[str, Track]:
    """Those that are known to be there, by the picture each is, once that is clear. There is one of
    each: of two that seem to be the same it is the one that was called so clearly more often."""
    found: dict[str, Track] = {}
    unclear: set[str] = set()
    for track in sorted(tracks, key=lambda t: -max(t.votes.values(), default=0.0)):
        if track.confirmed and not track.lost and (art := track.reading(CLEAR)) is not None:
            first = found.setdefault(art, track)
            if first is not track and first.votes[art] - track.votes[art] < CLEAR:
                unclear.add(art)
    return {art: track for art, track in found.items() if art not in unclear}


def _doublings(track: Track) -> float:
    """Of the sightings that confirm a track."""
    return math.log2(max(1.0, track.times_seen / CONFIRM_SIGHTINGS))


def _from(origin: Level, at: np.ndarray) -> tuple[float, float]:
    """x and y of ``at`` in the frame at ``origin``."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    x, y = float(at[0] - origin[0]), float(at[1] - origin[1])
    return c * x + s * y, c * y - s * x


def _on(track: Track, at: tuple[float, float, float]) -> Pose:
    """The pose of what is at ``at`` on a prop, turned as it is."""
    x, y, z = rot_z(track.mean[3]) @ at
    jacobian = np.eye(4)
    jacobian[0, 3], jacobian[1, 3] = -y, x
    covariance = jacobian @ track.covariance(track.stamp) @ jacobian.T
    return track.mean + np.array([x, y, z, 0.0]), covariance
