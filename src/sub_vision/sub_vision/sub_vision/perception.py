"""From detections to the props of our course, by name. No ROS here: the simulator feeds it as the
cameras' node does."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory

from sub_description.game import Game
from sub_vision.bins import Bins
from sub_vision.board import Boards
from sub_vision.course import ANY_YAW, CourseMap, Pose
from sub_vision.detection import Detection, View
from sub_vision.drift import Fix, Moment, latest
from sub_vision.frame import Frame, heading, usable
from sub_vision.gate import NEAR_THE_START, Gates
from sub_vision.lying import FEET, Crates, Objects, Paths, Tables
from sub_vision.octagon import SIDE_SIGMA, Hangings, fit_octagon, last_picture, octagon_yaw
from sub_vision.pose import apart, relative, rot_z, spread, wrap
from sub_vision.slalom import Poles, Row, red_ones, row
from sub_vision.tracker import CONFIRM_SIGHTINGS, Measurement, PropTracker, Track

__all__ = ["MAYBE_A_BIN", "Measurement", "Perception", "PropEstimate"]

# The name of what may be a crate, as long as none is known: it was seen too seldom to be believed. With
# networks that find one in 16 looks the mission stays over it, to give them some more
MAYBE_A_BIN = "maybe_bin"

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
# If it is not there after so long [s], one that is near the release is ours all the same: on every
# course of 2026 the next one's gate was 11 m or more from ours and from where the vehicle starts. So
# the gate that was passed is one that is seen again within half of that [m]
TRUST_THE_CREW, GATES_APART = 10.0, 5.5
# How far away it is a course map then still says, to so many [m]: what networks take for a gate in the
# slalom is farther. That is so near [m] to one of the rows, and no gate is
AS_FAR, A_ROW = 2.0, 1.5
# The next course has the same props a lane to the side, about as far ahead: so a metre ahead of our
# gate counts for so much of one to the side. On every course of 2026 ours are then better than the
# next one's by 2.7 m or more; by the distance alone one's bins would be the next one's
AHEAD = 0.33
# Every time that a track was seen twice as often makes up for a metre, up to so many
EVIDENCE = 4.0
# A track this far [m] from where the map puts a prop is another course's; one within two sigma of
# that and this near [m] is ours
OFF_THE_MAP, ON_THE_MAP = 6.0, 1.0
# And what may be one of them hardly farther than this. What there is only one of may be: the next
# course's is farther away than that still
ABOUT_THERE, ONE_OF_A_KIND = 1.5, 3.0
# What is this many sigma from where the map has it speaks against the map. In 77 simulated runs with
# a right one, 0.5 m off all over, one thing was at times and never two. With another course's two or
# more were in 42 of 42, after 50 to 180 s
REFUTED = 2.5
# The votes by which a picture must lead to be named, and those for which basket is which: more than
# there are in the second or two that a network may take one picture for another
CLEAR, SURE = 3.0, 6.0
# The first row is farther beyond the gate than this [m], and the red poles of two rows are at least
# and at most so far apart
ROWS_BEYOND, ROWS_APART = 1.0, (1.0, 3.3)
# A pole whose estimate has moved by more sigmas than this is something else, a gate's leg perhaps
STRAYED = 2.0
# How far away a leg is by how long it looks, as a share of that, one sigma; and so many sigmas from
# where ours should be there is none
LEG_SIGMA, NO_LEG = 0.1, 3.0
# What has moved by less than this share of the way since it was first seen, so many metres ago, is no
# leg: in simulated drives legs that were taken for poles had moved by 0.14 to 0.29 of it, and poles by
# 0.09 at most
STAYS_THERE, LEG_AFTER = 0.12, 2.0
# A red pole that was seen so many times is there, whether it is seen now or not
OFTEN = 40
# The first marker is nearer the gate than this, the second farther [m]
PATH_BREAK = 4.5
# The bins' pictures are at most this far apart [m], and a crate's rim is as high as a map has it to
# about this
BINS_ACROSS = 1.3
CRATE_HEIGHT = 0.08
# How far a camera's mount is off the drawings [rad], one sigma, and how many times that turns what is
# seen with it: the keypoints of a gate then look like those of one that is turned
MOUNT, MOUNT_TURNS = math.radians(1.0) / math.sqrt(3.0), math.sqrt(3.0)
LEVEL = [0, 1, 3]  # x, y and yaw of a pose
Level = tuple[float, float, float]
# The props that a course map holds; the others are on these
MAPPED = ("path_", "slalom_", "bin_", "torpedo_board", "octagon", "table")
WRONG_MAP = "the course map is another course's: little of what is seen is where it has it"
# How far off a map that a run wrote may be [m], but for what odometry drifted
SAVED_SIGMA = 0.3
# A gate that was not seen for this long [s] is not where it was: odometry has drifted
OUT_OF_SIGHT = 20.0
# The DVL is often silent for up to so long [s], over a prop for one, which is a few cm of the way
SILENT = 1.5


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
    roughly where the start heading says it is, or one near the course map's; after a while any that
    near and as far away as the map says, as whoever said which way may be wrong. So may the map be:
    once what is seen speaks against it, it is not gone by any more for the rest of the run."""

    def __init__(self, game: Game, course_map: CourseMap | None = None, gate_within: float = 7.0):
        if course_map is not None:
            if unknown := set(course_map.props) - set(game.prop_names()):
                raise ValueError(f"the course map has unknown props: {', '.join(sorted(unknown))}")
            if course_map.left_role not in (None, *game.roles):
                raise ValueError(f"the course map's left_role is no role: {course_map.left_role}")
        self.game = game
        self.floor: float | None = None
        self.skipped: Counter = Counter()
        self._map, self._gate_within = course_map, gate_within
        self._heading: float | None = None
        # When the DVL last measured the vehicle's way, if anybody says, and for how long it had not
        self._dvl: tuple[float, float] | None = None
        self._templates = Path(get_package_share_directory("sub_vision")) / "templates"
        self.reset()

    def set_start_heading(self, heading: float | None) -> None:
        """The gate's bearing from the vehicle's heading at the release [rad]; None: unknown."""
        self._heading = None if heading is None or not math.isfinite(heading) else heading

    def heard_dvl(self, stamp: float) -> None:
        """The DVL measured the vehicle's way at ``stamp`` [s]. Whoever says so once has to go on:
        while it does not, the props that nobody sees become unsure quickly."""
        self._dvl = stamp, self._silent(stamp)

    def _silent(self, stamp: float) -> float:
        """For how long it has been silent in all by then [s], but for what is usual."""
        if self._dvl is None:
            return 0.0
        last, before = self._dvl
        return before + max(0.0, stamp - last - SILENT)

    def reset(self, new_origin: tuple[float, float, float] | None = None) -> None:
        """Odom was re-zeroed: at a new run, which knows no more than the course map; or during one,
        with the new origin's x, y and yaw in the old frame. Then everything is carried over."""
        self._last: dict[str, View] = {}
        self._placed: dict[str, Pose] = {}  # where the map puts its props
        self._made: dict[str, tuple] = {}
        self._ahead: dict[str, float] = {}  # from each camera's yaw to what the vehicle has turned
        if new_origin is not None and np.isfinite(new_origin).all():
            self._moment = self._moment.rebased(new_origin)
            self._begun = self._begun and self._begun.rebased(new_origin)
            for tracker in self._trackers():
                for track in tracker.tracks:
                    track.rebase(new_origin)
            self._start = self._gates.start = relative(self._start, new_origin)
            self._bins.rebase(new_origin)
            self._fixes = {name: fix.rebased(new_origin) for name, fix in self._fixes.items()}
            number, fixes = self._gate_then
            self._gate_then = number, [fix.rebased(new_origin) for fix in fixes]
            self._gate_lost = self._gate_lost and self._gate_lost.rebased(new_origin)
            if self._octagon is not None:
                number, at = self._octagon
                self._octagon = number, relative(at, new_origin)
            return
        self._course = self._map  # until what is seen refutes it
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
        # And what there is on each to be seen, up to how far from its middle [m]
        slalom, octagon = game.props["slalom"], game.props["octagon"]
        baskets = game.props["table"]["baskets"]
        self._expects = (
            *((start, tracker, 0.0) for start, tracker in self._mapped.items()),
            ("slalom_", self._poles, slalom["spacing"]),
            ("octagon", self._images, octagon["radius"]),
            ("table", self._objects, baskets["x"] + baskets["size"][0] / 2.0),
        )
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
        self._moment = Moment(0.0, 0.0, 0.0)  # how far the vehicle has come by the last frame,
        self._begun: Moment | None = None  # and by the first
        self._passed: Track | None = None  # the gate the vehicle went through
        self._fixes: dict[str, Fix] = {}  # of the props that were seen
        self._gate_then: tuple[int, list[Fix]] = 0, []  # by its id, before it was long out of sight
        self._gate_lost: Fix | None = None  # the passed one's, before it was found somewhere else
        self._before: dict[int, bool] = {}  # the gates that the camera was in front of
        self._held: dict[str, Track] = {}  # the tracks last chosen, by what for
        self._behind: dict[str, Track] = {}  # the tracks behind the names
        self._crate_ids: dict[str, int] = {}
        self._swapped: set[str] = set()  # roles whose two crates the map calls the other way round
        self._red: set[int] = set()  # the poles that rows were made of last
        self._named: dict[Track, str] = {}  # the red ones, by what their rows were called in order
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
        moment = self._go_on(view)
        frame = Frame(view, detections, image, looked_for, turning, period, self._floor(), moment)
        if frame.skipped:
            self.skipped["detection"] += frame.skipped
        measurements = []
        for tracker in self._by_camera[view.camera]:
            measurements += tracker.process(frame)
        if view.camera == "front":
            self._note_passing(view.position)
        return measurements

    def _go_on(self, view: View) -> Moment:
        """The vehicle has come to where ``view`` was taken. The cameras need not look the same
        way."""
        x, y, _ = view.position.tolist()
        turned, yaw = self._moment.turned, heading(view)
        ahead = self._ahead.setdefault(view.camera, turned - yaw)
        turn = math.remainder(yaw + ahead - turned, math.tau)
        reckoned = max(0.0, self._silent(view.stamp) - self._moment.reckoned)
        self._moment = self._moment.then(view.stamp, x, y, turn, reckoned)
        self._begun = self._begun or self._moment
        return self._moment

    def _floor(self) -> float:
        return -self.game.pool_depth if self.floor is None else self.floor

    def _note_passing(self, position: np.ndarray) -> None:
        """Once the vehicle went through a gate that one stays ours, and is there whether it is seen
        or not. But it is none where the course map has a row of the slalom, which looks like a gate
        to some networks."""
        if self._passed is not None:
            return
        rows = [pose for name, (pose, _) in self._placed.items() if name.startswith("slalom_")]
        before: dict[int, bool] = {}
        for track in self._gates.tracks:
            if not track.confirmed:
                continue
            x, y = _from(track.mean[LEVEL], position)
            under = position[2] < track.mean[2] and abs(y) < self.game.props["gate"]["half_width"]
            if (
                self._before.get(track.id)
                and x > 0.0
                and under
                and all(apart(track.mean, row) > A_ROW for row in rows)
            ):
                self._passed, track.kept = track, True
                return
            before[track.id] = x < 0.0
        self._before = before

    @property
    def map_refuted(self) -> bool:
        """Whether the course map was found to be another course's, and is not gone by any more."""
        return self._course is not self._map

    def fresh(self, name: str, since: float) -> int:
        """How often the prop, or what it is a part of, was seen since the stamp ``since`` [s]."""
        return self._behind[name].fresh(since) if name in self._behind else 0

    def props(self, stamp: float | None = None) -> list[PropEstimate]:
        """Every prop of our course that was confirmed, and the others as the course map has them;
        and MAYBE_A_BIN. ``stamp`` [s] is now, if that is later than the last frame."""
        now = self._now = self._stamp if stamp is None else max(stamp, self._stamp)
        moment = self._moment.later(now)
        seen: dict[str, PropEstimate] = {}

        def add(
            name: str,
            track: Track,
            fix: Fix | None = None,
            number: int | None = None,
            **labels: str,
        ) -> None:
            """Without a ``fix`` the prop is where ``track`` is."""
            self._behind[name] = track
            fix = fix or track.fix()
            mounted = _by_the_mount(fix.pose, track.seen_from)
            fix = self._fixes[name] = Fix(fix.pose, fix.covariance + mounted, fix.moment)
            labels["recent"] = str(track.fresh(now - RECENT))
            number = track.id if number is None else number
            seen[name] = PropEstimate(
                name, fix.pose, fix.by(moment), track.times_seen, track.stamp, number, labels
            )

        gate_before, self._fixes = self._fixes.get("gate"), {}
        self._confirm_mapped()
        gate = self._our_gate()
        known = self._course is not None and self._course.left_role is not None
        told = {"left_role": self._course.left_role} if known else {}
        if gate is not None:
            roles = self._gates.roles_on(gate)
            read = {f"{side}_panel": role for side, role in roles.items()}
            add("gate", gate, **(read or told))
            self._keep_gate(gate, gate_before)
        if self._course is not None and not self._placed:
            self._place({} if gate is None else {"gate": (gate.mean, gate.covariance(moment))})

        entrance = self._entrance(gate)
        rows = self._rows(entrance, gate is not None)
        for name, found in rows.items():
            add(name, found.red, found.fix)
        self._add_paths(add, entrance, rows)
        if (board := self._ours("torpedo_board", self._boards.tracks, entrance)) is not None:
            layout = self._boards.layout(board)
            add("torpedo_board", board, **({} if layout is None else {"layout": layout}))
            for opening in () if layout is None else self.game.openings(layout):
                add(f"opening_{opening.role}_{opening.size}", board, _on(board, (0.0, *opening.at)))
        self._add_bins(add, entrance)
        if (table := self._add_octagon(add, entrance)) is not None:
            self._add_table(add, table)

        if self._course is not None:
            self._place({self._as_mapped(n): (p.pose, p.covariance) for n, p in seen.items()})
            for mapped, (pose, covariance) in self._placed.items():
                if (name := self._as_mapped(mapped)) not in seen:
                    labels = told if name == "gate" else {}
                    seen[name] = PropEstimate(name, pose, covariance, 0, now, 0, labels)
        found = list(seen.values())
        if not any(name.startswith("bin_") and p.times_seen for name, p in seen.items()):
            off = self._off_the_bins(entrance)
            tracks = (t for t in self._crates.tracks if not t.lost and off(t) < math.inf)
            best = max(tracks, key=lambda t: (t.times_seen, t.stamp), default=None)
            if best is not None:
                at = best.fix().pose, best.covariance(moment)
                found.append(PropEstimate(MAYBE_A_BIN, *at, best.times_seen, best.stamp, best.id))
        return found

    def course_map(self) -> dict:
        """What this run knows of the course, as a course map's file has it. Raises ValueError if it
        knows no gate."""
        props = {p.name: p for p in self.props()}
        if (gate := props.get("gate")) is None:
            raise ValueError("no gate was found to place the props from")
        # Each from the gate as it was seen about then, on the way out or on the way home: there are
        # metres of drift between the two
        now = self._fixes.get("gate", Fix(gate.pose, gate.covariance, self._moment))
        gates = [*self._gate_then[1], now]
        there: dict[str, Pose] = {}
        for name, fix in self._fixes.items():
            if name.startswith(MAPPED):
                ways = [fix.seen_from(g) for g in gates]
                there[self._as_mapped(name)] = min(ways, key=lambda way: spread(way[1]))
        before = self._course or CourseMap({}, SAVED_SIGMA)
        left = gate.labels.get("left_panel", gate.labels.get("left_role"))
        course = replace(before.corrected(there, SAVED_SIGMA), left_role=left)
        if gate.times_seen:
            # Straight ahead, as a map has it: not by where the crew said, which may be wrong
            (x, y, *_), at = self._start, gates[0].pose
            from_start = relative(at, (x, y, math.atan2(at[1] - y, at[0] - x)))[LEVEL]
            return replace(course, gate=from_start).to_dict()
        return replace(course, gate=before.gate, sigma=before.sigma).to_dict()

    def _keep_gate(self, gate: Track, before: Fix | None) -> None:
        """Remembers where it was ``before``, if it was seen again after a long time."""
        if self._gate_then[0] != gate.id:  # that was another one
            self._gate_then = gate.id, []
        elif before is not None and gate.stamp - before.moment.stamp > OUT_OF_SIGHT:
            self._gate_then[1].append(before)

    # Which track is which prop

    def _place(self, known: dict[str, Pose]) -> None:
        """Puts the map's props around those ``known``. While our gate is not among them, by where the
        vehicle was released as well, or nothing is placed: they may be the next course's. A map
        that most of those speak against, and not only one of them, is another course's."""
        start = None if "gate" in known else self._mapped_start()
        self._placed = {}
        if "gate" in known or start is not None:
            self._placed, off = self._course.place(known, start)
            against = sum(sigmas > REFUTED for sigmas in off.values())
            if against >= 2 and 2 * against >= len(off):
                self._course = self._course.without_props()
                self._placed, _ = self._course.place({}, start)

    def _confirm_mapped(self) -> None:
        """The course map is another witness: what is seen where it has such a prop need not be
        watched for longer, and is not given up as soon."""
        for track in itertools.chain(*(t.tracks for t in self._trackers())):
            track.expected = False
        board = self._placed.get("torpedo_board")
        self._boards.mapped = None if board is None else float(board[0][2])
        for name, (pose, covariance) in self._placed.items():
            sigma = spread(covariance)
            most = ABOUT_THERE if name.startswith(("path_", "slalom_", "bin_")) else ONE_OF_A_KIND
            near, about = min(ON_THE_MAP, 2.0 * sigma), min(most, max(0.5, 2.0 * sigma))
            for start, tracker in self._mapped.items():
                if not name.startswith(start):
                    continue
                for track in tracker.tracks:
                    if track.times_seen >= CONFIRM_SIGHTINGS and apart(track.mean, pose) < near:
                        track.confirmed = True
            for start, tracker, around in self._expects:
                if name.startswith(start):
                    for track in tracker.tracks:
                        track.expected |= apart(track.mean, pose) < around + about

    def _mapped_start(self) -> Pose | None:
        """Where the vehicle was released, and which way the crew said that the gate is from there."""
        if self._course is None or self._course.gate is None or self._heading is None:
            return None
        x, y, yaw = self._start[LEVEL]
        pose = np.array([x, y, 0.0, wrap(yaw + self._heading)])
        covariance = np.zeros((4, 4))  # the map's own errors come on top
        if self._begun is not None:
            covariance += self._moment.drift(self._begun, pose)
        return pose, covariance

    def _mapped_gate(self) -> Pose | None:
        if self._course is None or self._course.gate is None or self._heading is None:
            return None
        pose, covariance = self._course.gate_at(self._start[LEVEL], self._heading)
        if self._begun is not None:
            covariance += self._moment.drift(self._begun, pose)
        return pose, covariance

    def _our_gate(self) -> Track | None:
        if self._passed is not None:
            self._find_again(self._passed)
            return self._passed
        expected = self._mapped_gate()
        within = self._gate_within
        if self._course is not None and self._course.gate is not None:
            within = apart(self._course.gate, (0.0, 0.0)) + 3.0

        def off(track: Track) -> float:
            """How far it is from where it was said to be [m]; inf if that is another gate."""
            if expected is not None:
                miss = apart(track.mean, expected[0])
                # From a dock across the pool it is how the vehicle was pointed that counts
                return miss if miss < max(3.0, 2.5 * spread(expected[1])) else math.inf
            aside = 0.0
            if self._heading is not None:
                x, y = track.mean[:2] - self._start[:2]
                aside = wrap(math.atan2(y, x) - self._start[3] - self._heading)
            near = apart(track.mean, self._start) < within and abs(aside) < GATE_BEARING
            return 0.0 if near else math.inf

        # No second gate stands there: the one seen most is it
        gates = self._gates.tracks
        ours = self._pick("gate", gates, lambda t: off(t) - 2.0 * _doublings(t))
        if ours is None and gates and self._stamp - self._begun.stamp > TRUST_THE_CREW:
            # Whoever said which way it is was wrong
            least, most = 0.0, self._gate_within
            if expected is not None and not self.map_refuted:
                away = apart(expected[0], self._start)
                least, most = away - AS_FAR, min(most, away + AS_FAR)
            near = [t for t in gates if least < apart(t.mean, self._start) < most]
            ours = self._pick("gate", near, lambda t: -2.0 * _doublings(t))
        return ours

    def _find_again(self, gate: Track) -> None:
        """The gate that was passed is where it is seen now, though odometry has drifted by more
        than the tracker takes for one gate. What stood there before is something else that looks
        like one, such as the slalom."""

        def found(lost: Fix, within: float) -> Track | None:
            """The nearest to there, of those that turned up once it could have drifted so far."""
            off = {
                t: apart(t.mean, lost.pose)
                for t in self._gates.tracks
                if t.confirmed and t.begun.stamp > lost.moment.stamp
            }
            near = [t for t in off if off[t] < min(within, 3.0 * spread(lost.by(t.begun)))]
            return min(near, key=off.get, default=None)

        lost = gate.fix()
        if (seen := found(lost, GATES_APART)) is None and self._gate_lost is not None:
            # That may have been something else, too: then ours is nearer to where it was before
            lost = self._gate_lost
            seen = found(lost, apart(gate.mean, lost.pose) - TAKE_OVER)
        if seen is not None:
            self._gate_lost = lost
            gate.become(seen)
            self._gates.tracks.remove(seen)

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
        for it makes up for. That is by the map; or else in the lane beyond our gate."""
        if name in self._placed:
            return self._off_the_map(track, self._placed[name][0], self._course.sigma_of(name))
        x, y = _from(entrance, track.mean)
        off = abs(y) + AHEAD * abs(x) + 2.0 * max(0.0, -x)
        return off - min(EVIDENCE, _doublings(track))

    @staticmethod
    def _off_the_map(track: Track, place: np.ndarray, sigma: float) -> float:
        miss = apart(track.mean, place)
        if miss > OFF_THE_MAP:
            return math.inf
        # Within what the map may be off by it is the evidence that counts
        return miss - min(2.0 * sigma, _doublings(track))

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
        if not gate_known:
            legs = self._legs(poles)
            poles = [t for t in poles if t not in legs]
            steady = [t for t in poles if t.strayed() < STRAYED]
            if any(t.reading(0.5) == "red_pole" for t in steady):
                poles = steady  # legs may be among the others all the same
        around = tuple(round(number, 2) for number in entrance)
        return self._until_moved(
            "rows", poles, lambda: self._make_rows(poles, names, entrance), there, around
        )

    def _legs(self, poles: list[Track]) -> list[Track]:
        """Which of ``poles`` are rather legs of our gate, which nobody has recognized yet: being
        longer, those are farther away than a pole that looks the same. Where the map has either is
        by the start alone, as a leg that was taken for a pole would have turned the map."""
        start = self._mapped_start()
        if start is None or not poles:
            return []
        placed, _ = self._course.place({}, start)
        gate, around = placed.pop("gate")
        rows = [(row[:2], doubt) for name, (row, doubt) in placed.items() if "slalom" in name]
        spec = self.game.props["gate"]
        across = spec["half_width"] * rot_z(gate[3])[:2, 1]
        longer = spec["height"] / self.game.props["slalom"]["pole_height"]

        def is_one(pole: Track) -> bool:
            seen_from, at = pole.seen_from[:2], pole.mean[:2]
            came = math.dist(seen_from, pole.first[1][:2])
            if came > LEG_AFTER and pole.fixed is not None:
                if apart(at, pole.fixed[0]) < STAYS_THERE * came:
                    return False
            away = longer * (at - seen_from)
            doubt = around[:2, :2] + (LEG_SIGMA * math.hypot(*away)) ** 2 * np.eye(2)
            legs = (gate[:2] + across, gate[:2] - across)
            as_a_leg = min(_sigmas(seen_from + away - leg, doubt) for leg in legs)
            as_a_pole = (_sigmas(at - row, doubt[:2, :2]) for row, doubt in rows)
            return as_a_leg < min((NO_LEG, *as_a_pole))

        return [pole for pole in poles if is_one(pole)]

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
            self._named = {}  # by the map, which may turn out to be another course's
        else:
            names = self._in_order(names, [r.red for r in found])
        return dict(sorted(zip(names, found, strict=True)))

    def _in_order(self, names: list[str], reds: list[Track]) -> tuple[str, ...]:
        """What the rows of these poles are called: in their order, and as before. When one is lost
        from sight, as the first may be when the vehicle is about to pass it, the next is not called
        that; unless it was seen for a moment only, and is gone."""
        gone = [red for red in self._named if red not in reds and red.times_seen < OFTEN]
        if any(self._stamp - red.stamp > GIVE_UP_AFTER for red in gone):
            self._named = {}

        def renamed(some: tuple[str, ...]) -> int:
            pairs = zip(some, reds, strict=True)
            return sum(self._named.get(red, name) != name for name, red in pairs)

        chosen = min(itertools.combinations(names, len(reds)), key=renamed)
        self._named |= dict(zip(reds, chosen, strict=True))
        return chosen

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
            fix, towards = track.fix(), entrance[2]
            pose = fix.pose
            slalom = [r.pose for r in rows.values() if (along(r.pose) > along(pose)) == first]
            if name in self._placed:
                towards = float(self._placed[name][0][3])
            elif slalom:
                x, y = (slalom[0] - pose if first else pose - slalom[-1])[:2]
                towards = math.atan2(y, x)
            if math.cos(pose[3] - towards) < 0.0:
                pose[3] = wrap(pose[3] + math.pi)
            add(name, track, fix)

    def _off_the_bins(self, entrance: Level) -> Callable[[Track], float]:
        """How far a track is from where the four of them should be, as :meth:`_off`."""
        mapped = [name for name in self._placed if name.startswith("bin_")]
        if not mapped:
            return lambda track: self._off("", track, entrance)
        middle = np.mean([self._placed[name][0] for name in mapped], axis=0)
        sigma = max(map(self._course.sigma_of, mapped))
        return lambda track: self._off_the_map(track, middle, sigma)

    def _add_bins(self, add, entrance: Level) -> None:
        off = self._off_the_bins(entrance)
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
        found: dict[str, list[tuple[Track, Fix, int]]] = {role: [] for role in self.game.roles}
        # By one that was seen, if any was: those that were not are turned as those that were
        mapped = [name for name in self._placed if name.startswith("bin_")]
        yaw = None
        if mapped:
            name = next((n for n in mapped if n in self._behind), mapped[0])
            pose, covariance = self._placed[name]
            turned = wrap(float(pose[3]) + self._yaw_by_places(name))
            yaw = round(turned, 1), round(math.sqrt(covariance[3, 3]), 1)

        def place() -> tuple:
            made = latest(t.moment for t in pictures)
            return *self._bins.place(pictures, feet, made, yaw), made

        placed, shown, made = self._until_moved("bins", pictures, place, feet, yaw)
        for bin_ in placed:
            role, track = self.game.role_of[bin_.crate.art], bin_.track
            if track is None or track.times_seen < CONFIRM_SIGHTINGS:
                # It is known by the others
                track = max((b.track for b in placed if b.track), key=lambda t: t.times_seen)
            found[role].append((track, Fix(bin_.pose, bin_.covariance, made), bin_.id))
        if not placed:
            rise = np.array([0.0, 0.0, np.mean([c.rim - c.picture for c in self.game.crates]), 0.0])
            for track in pictures:
                art = shown.get(track.id, track.reading(SURE))
                if not track.confirmed or art is None:
                    continue
                pose, covariance = track.mean + rise, track.covariance()
                pose[3], covariance[3, 3] = entrance[2], ANY_YAW**2
                fix = Fix(pose, covariance, track.moment)
                found[self.game.role_of[art]].append((track, fix, track.id))
        for role, some in found.items():
            if len(some) > 2:
                some = sorted(some, key=lambda s: -s[0].times_seen)[:2]
            names = self._bin_names(role, some, bool(placed))
            # From one alone it is a guess, which places all the others
            told = {"which": "known"} if placed else {}
            for name, (track, fix, number) in zip(names, some, strict=False):
                self._crate_ids[name] = number
                add(name, track, fix, number, **told)

    def _yaw_by_places(self, name: str) -> float:
        """How much the pipeline is turned from the yaw that the course map gives for the crate
        ``name``, by where it has the two crates of each role. That yaw may be a guess, or from when a
        crate was seen without telling which one it was: it only says which end is which."""
        turns = []
        for role in self.game.roles:
            pair = [self._course.props.get(f"bin_{role}_{n}") for n in (1, 2)]
            if any(crate is None for crate in pair):
                continue
            drawn = [c.at for c in self.game.crates if self.game.role_of[c.art] == role]
            by_map, by_drawing = (math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in (pair, drawn))
            # Twice that is the same whichever of the two is called the first
            turns.append(2.0 * (by_map - by_drawing - self._course.props[name][3]))
        if not turns:
            return 0.0
        return math.atan2(sum(map(math.sin, turns)), sum(map(math.cos, turns))) / 2.0

    def _bin_names(
        self, role: str, some: list[tuple[Track, Fix, int]], known: bool
    ) -> tuple[str, ...]:
        """A name stays with its crate, and else goes to the one that the map means: two that show
        the same are a metre apart, and one stands higher. Once it is ``known`` how the four lie, it
        is noted if the map calls these two the other way round."""

        def unlike(names: tuple[str, ...]) -> float:
            """By the map's names."""
            total = 0.0
            for name, (_, fix, _) in zip(names, some, strict=False):
                if name in self._placed:
                    pose, _ = self._placed[name]
                    # Not how sure the map's place is said to be, which gives their heights too much to
                    # say: in 71 recorded searches that would have been 30 wrong names, not 18, of 284
                    sigma = self._course.sigma_of(name)
                    higher = (fix.pose[2] - pose[2]) ** 2 / (fix.covariance[2, 2] + CRATE_HEIGHT**2)
                    total += (apart(fix.pose, pose) / sigma) ** 2 + higher
            return total

        called = {number: name for name, number in self._crate_ids.items()}

        def renamed(names: tuple[str, ...]) -> int:
            """How many are called otherwise than before. The mission would drop its second marker
            into the crate that has the first."""
            pairs = zip(names, some, strict=False)
            return sum(called.get(number, name) != name for name, (*_, number) in pairs)

        def taken(names: tuple[str, ...]) -> int:
            """How many are another crate's."""
            pairs = zip(names, some, strict=False)
            return sum(self._crate_ids.get(name, number) != number for name, (*_, number) in pairs)

        either = tuple(itertools.permutations((f"bin_{role}_1", f"bin_{role}_2")))
        if known and len(some) == 2:
            self._swapped.discard(role)
            names = min(either, key=lambda names: (renamed(names), taken(names), unlike(names)))
            if names != min(either, key=unlike):
                self._swapped.add(role)
            return names
        as_mapped = {names: tuple(map(self._as_mapped, names)) for names in either}
        return min(
            either, key=lambda names: (renamed(names), taken(names), unlike(as_mapped[names]))
        )

    def _as_mapped(self, name: str) -> str:
        """What the map calls the crate of this ``name``, and the other way round. The first one to be
        seen may have had its twin's name, and a marker by now: so the names stay as they are."""
        kind, _, number = name.rpartition("_")
        swapped = kind.startswith("bin_") and kind.removeprefix("bin_") in self._swapped
        return f"{kind}_{3 - int(number)}" if swapped else name

    def _add_octagon(self, add, entrance: Level) -> Track | None:
        """Returns the table that stands under it, if that was seen."""
        spec = self.game.props["octagon"]
        across = 2.0 * spec["radius"] + 0.5
        images = [t for t in self._images.tracks if not self._images.on_a_gate(t.mean)]
        tables = [t for t in self._tables.tracks if t.confirmed and not t.lost]
        name = "octagon" if "octagon" in self._placed else "table"
        # The next course's has the same pictures, and a table like ours
        if (nearest := self._ours(name, [*images, *tables], entrance, across)) is None:
            return None
        hanging, standing = (
            [t for t in tracks if apart(t.mean, nearest.mean) < across]
            for tracks in (images, tables)
        )
        pictures = _by_art(hanging)
        table = max(standing, key=lambda t: t.times_seen, default=None)
        tracks = [*pictures.values(), *([] if table is None else [table])]
        if not tracks:
            return None
        shapes = [self._images.shapes[art] for art in pictures]

        def fit() -> tuple:
            made = latest(t.moment for t in tracks)
            above = None if table is None else (table.mean, table.covariance(made))
            hanging = list(pictures.values())
            return *fit_octagon(hanging, shapes, above, spec["radius"], made), made

        at, covariance, made = self._until_moved("octagon", tracks, fit)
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
        newest = max(tracks, key=lambda t: t.stamp)
        labels = {"yaw": "known"} if known else {}
        add("octagon", newest, Fix(pose, full, made), self._octagon[0], **labels)
        for art, track in pictures.items():
            (x, y), fix = track.mean[:2] - at, track.fix()
            fix.pose[3] = math.atan2(y, x)
            fix.covariance[3, 3] = np.trace(covariance) / 2.0 / max(0.5, x * x + y * y)
            add(self._image(art), track, fix)
        last = last_picture(at, {a: t.mean[:2] for a, t in pictures.items()}, spec)
        if last is not None:
            art, pose = last
            full = np.diag([SIDE_SIGMA**2, SIDE_SIGMA**2, self._images.height[1] ** 2, 0.1**2])
            full[:2, :2] += covariance
            add(self._image(art), newest, Fix(pose, full, made), self._octagon[0])
        return table

    def _image(self, art: str) -> str:
        role = self.game.role_of[art]
        return f"image_{role}_{self.game.roles[role].images.index(art) + 1}"

    def _add_table(self, add, table: Track) -> None:
        add("table", table)
        if self._tables.way_round(table, SURE):
            rim = self.game.props["table"]["baskets"]["rim"]
            for art, (x, y, _) in self._tables.baskets.items():
                add(f"basket_{self.game.role_of[art]}", table, _on(table, (x, y, rim)))
        for art, track in _by_art(self._objects.tracks).items():
            fix = track.fix()
            fix.pose[3], fix.covariance[3, 3] = table.mean[3], ANY_YAW**2
            role = self.game.role_of[art]
            number = self.game.roles[role].objects.index(art) + 1
            add(f"object_{role}_{number}", track, fix)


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


def _sigmas(off: np.ndarray, covariance: np.ndarray) -> float:
    return math.sqrt(off @ np.linalg.solve(covariance, off))


def _by_the_mount(pose: np.ndarray, seen_from: np.ndarray) -> np.ndarray:
    """The covariance that a camera's mount adds: to the sides and up and down, the more the farther
    away the camera was, which the tracks do not know."""
    x, y, z = (pose[:3] - seen_from).tolist()
    return MOUNT**2 * np.array(
        [
            [y * y + z * z, -x * y, -x * z, 0.0],
            [-x * y, x * x + z * z, -y * z, 0.0],
            [-x * z, -y * z, x * x + y * y, 0.0],
            [0.0, 0.0, 0.0, MOUNT_TURNS**2],
        ]
    )


def _doublings(track: Track) -> float:
    """Of the sightings that confirm a track."""
    return math.log2(max(1.0, track.times_seen / CONFIRM_SIGHTINGS))


def _from(origin: Level, at: np.ndarray) -> tuple[float, float]:
    """x and y of ``at`` in the frame at ``origin``."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    x, y = float(at[0] - origin[0]), float(at[1] - origin[1])
    return c * x + s * y, c * y - s * x


def _on(track: Track, at: tuple[float, float, float]) -> Fix:
    """What is at ``at`` on a prop, turned as it is."""
    x, y, z = rot_z(track.mean[3]) @ at
    jacobian = np.eye(4)
    jacobian[0, 3], jacobian[1, 3] = -y, x
    covariance = jacobian @ track.covariance() @ jacobian.T
    return Fix(track.mean + np.array([x, y, z, 0.0]), covariance, track.moment)
