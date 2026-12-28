"""From detections to the props of our course. No ROS here: the simulator uses it too."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field, replace

import numpy as np

from sub_description.game import Game
from sub_vision.bins import Bins
from sub_vision.board import name_board
from sub_vision.course import CourseMap
from sub_vision.detection import CAMERAS, Detection, View
from sub_vision.drift import DvlSilence, Fix, Moment, Release, Way
from sub_vision.frame import Frame
from sub_vision.laid_map import NO_MAP, Findings, LaidMap
from sub_vision.octagon import Octagon
from sub_vision.our_course import Choices, NamedProp, OurCourse
from sub_vision.our_gate import OurGate
from sub_vision.paths import name_paths
from sub_vision.slalom import Rows, name_rows
from sub_vision.table import name_table
from sub_vision.track import Track
from sub_vision.tracker import Measurement
from sub_vision.trackers import Trackers

# What may be a crate, seen too seldom to be believed: the mission stays over it
MAYBE_A_BIN = "maybe_bin"
WRONG_MAP = "the course map is another course's: little of what is seen is where it has it"
LONGEST_PERIOD = 0.5  # [s]
MOUNT_SIGMA = math.radians(1.0) / math.sqrt(3.0)
GATE_TURN_FACTOR = math.sqrt(3.0)


@dataclass(frozen=True)
class PropEstimate:
    name: str
    pose: np.ndarray  # [x, y, z, yaw] in odom
    covariance: np.ndarray
    times_seen: int  # 0: by the course map only
    stamp: float  # [s]
    id: int = 0
    labels: dict[str, str] = field(default_factory=dict)


class Perception:
    """A gate farther than ``gate_within`` [m] from the release is not ours."""

    def __init__(self, game: Game, course_map: CourseMap | None = None, gate_within: float = 7.0):
        self.game = game
        self.floor = -game.pool_depth  # [m] the pool's z in odom
        self.skipped: Counter = Counter()
        self._course_map = NO_MAP if course_map is None else course_map.checked(game)
        self._gate_within = gate_within
        self._release = Release()
        self._dvl_silence = DvlSilence()
        gate = self._course_map.gate
        if gate is not None and math.hypot(*gate[:2]) > self._release.clear_of_octagon:
            self._release.clear_of_octagon = 0.0
        self._begin()

    def set_start_heading(self, heading: float | None) -> None:
        """The gate's bearing from the vehicle's heading at the release [rad]; None: unknown."""
        is_known = heading is not None and math.isfinite(heading)
        self._release.gate_heading = heading if is_known else None

    def heard_dvl(self, stamp: float) -> None:
        """It measured the way at ``stamp`` [s]. Once told, props become unsure without it."""
        self._dvl_silence.heard(stamp)

    def reset(self, new_origin: tuple[float, float, float] | None = None) -> None:
        """Odom was re-zeroed, for a new run or to ``new_origin`` (x, y, yaw) in the old frame."""
        if new_origin is None or not np.isfinite(new_origin).all():
            self._begin()
        else:
            self._rebase(new_origin)

    def _begin(self) -> None:
        game, self._release.pose = self.game, np.zeros(4)
        self._stamp = 0.0  # [s]
        self._last: dict[str, View] = {}
        self._way = Way()
        self._trackers = trackers = Trackers(game, self._release)
        self._choices = Choices()
        self._laid_map = LaidMap(self._course_map, self._release, self._way)
        self._findings = Findings()
        self._our_gate = OurGate(
            trackers.gates,
            game.props["gate"]["half_width"],
            self._gate_within,
            self._way,
            self._laid_map,
            self._choices,
        )
        self._rows = Rows(game, trackers.poles)
        self._bins = Bins(game, trackers.crates, trackers.numbers)
        self._octagon = Octagon(game, trackers.hangings, trackers.tables, trackers.numbers)

    def _rebase(self, origin: tuple[float, float, float]) -> None:
        self._last = {}
        self._release.rebase(origin)
        self._way.rebase(origin)
        self._laid_map.places = {}
        self._trackers.rebase(origin)
        self._findings.rebase(origin)
        self._rows.rebase()
        self._bins.rebase(origin)
        self._octagon.rebase(origin)

    @property
    def map_refuted(self) -> bool:
        return self._laid_map.is_refuted

    def process(
        self,
        view: View,
        detections: Collection[Detection],
        image: np.ndarray | None = None,
        looked_for: Collection[str] | None = None,
    ) -> list[Measurement]:
        """Only labels ``looked_for`` in all of it can be missing; None: all."""
        if view.camera not in CAMERAS or not view.is_finite:
            self.skipped["view"] += 1
            return []
        last = self._last.get(view.camera)
        elapsed = math.inf if last is None else view.stamp - last.stamp
        if elapsed <= 0.0:
            self.skipped["out of order"] += 1
            return []
        self._last[view.camera], self._stamp = view, max(self._stamp, view.stamp)
        frame = Frame(
            view,
            detections,
            image=image,
            looked_for=looked_for,
            turning=_turn_between(last, view) / elapsed if elapsed < 0.5 else 0.0,
            # A silent camera tells nothing of that time
            period=0.0 if last is None else min(elapsed, LONGEST_PERIOD),
            floor=self.floor,
            moment=self._way.go_on(view, self._dvl_silence),
        )
        if frame.skipped:
            self.skipped["detection"] += frame.skipped
        measurements = self._trackers.process(frame)
        if view.camera == "front":
            self._our_gate.note_passing(view.position)
        return measurements

    def props(self, stamp: float | None = None) -> list[PropEstimate]:
        """Ours that are confirmed, the rest by the map, and MAYBE_A_BIN, at ``stamp`` [s]."""
        now = self._stamp if stamp is None else max(stamp, self._stamp)
        moment = self._way.now.later(now)
        self._trackers.expect(self._laid_map.places)
        has_passed = self._our_gate.passed is not None
        by_the_crew = {} if has_passed else self._laid_map.places_by_the_crew()
        gate = self._our_gate.find(by_the_crew.get("gate"), self._stamp)
        if not self._laid_map.places:
            around = {} if gate is None else {"gate": (gate.mean, gate.covariance(moment))}
            self._laid_map.lay(around)

        entrance = self._our_gate.entrance(gate)
        course = OurCourse(entrance, self._laid_map, self._choices, self._stamp, now)
        role = self._laid_map.course_map.left_role
        said_of_the_gate = {} if role is None else {"left_role": role}
        named = {
            name: replace(prop, fix=_by_the_mount(prop))
            for name, prop in self._named(course, gate, by_the_crew, said_of_the_gate).items()
        }
        self._findings.update({name: prop.fix for name, prop in named.items()}, gate)
        seen = {name: _estimate(name, prop, moment) for name, prop in named.items()}
        self._laid_map.lay({name: (p.pose, p.covariance) for name, p in seen.items()})
        only_mapped = [
            PropEstimate(name, *place, 0, now, labels=said_of_the_gate if name == "gate" else {})
            for name, place in self._laid_map.places.items()
            if name not in seen
        ]
        return [*seen.values(), *only_mapped, *self._maybe_a_bin(course, seen, moment)]

    def _named(self, course: OurCourse, gate: Track | None, by_the_crew, said_of_the_gate):
        trackers, named = self._trackers, {}
        if gate is not None:
            roles = trackers.gates.roles_on(gate)
            read = {f"{side}_panel": role for side, role in roles.items()}
            named["gate"] = NamedProp(gate, gate.fix(), read or said_of_the_gate)
        rows = self._rows.find(course, by_the_crew if gate is None else {})
        named |= name_rows(rows)
        named |= name_paths(trackers.paths, course, rows)
        named |= name_board(trackers.boards, self.game, course)
        named |= self._bins.find(course, self.floor)
        octagon, table = self._octagon.find(course)
        named |= octagon
        if table is not None:
            named |= name_table(table, trackers.tables, trackers.objects, self.game)
        return named

    def _maybe_a_bin(
        self, course: OurCourse, seen: dict[str, PropEstimate], moment: Moment
    ) -> list[PropEstimate]:
        if any(name.startswith("bin_") for name in seen):
            return []
        if (track := self._bins.maybe_one(course)) is None:
            return []
        return [_estimate(MAYBE_A_BIN, NamedProp(track, track.fix()), moment)]

    def course_map(self) -> dict:
        gate = next((prop for prop in self.props() if prop.name == "gate"), None)
        if gate is None:
            raise ValueError("no gate was found to place the props from")
        fix = Fix(gate.pose, gate.covariance, self._way.now)
        course = self._findings.corrected(self._laid_map.course_map, fix, self._release)
        left_role = gate.labels.get("left_panel", gate.labels.get("left_role"))
        return replace(course, left_role=left_role).to_dict()


def _turn_between(a: View, b: View) -> float:
    cosine = (float(np.sum(a.rotation * b.rotation)) - 1.0) / 2.0
    return math.acos(min(1.0, max(-1.0, cosine)))


def _by_the_mount(prop: NamedProp) -> Fix:
    """With the error of the camera's mount, which tracks do not know: it grows with distance."""
    fix = prop.fix
    r = fix.pose[:3] - prop.track.seen_from
    covariance = np.diag([0.0, 0.0, 0.0, GATE_TURN_FACTOR**2])
    covariance[:3, :3] = r @ r * np.eye(3) - np.outer(r, r)
    return replace(fix, covariance=fix.covariance + MOUNT_SIGMA**2 * covariance)


def _estimate(name: str, prop: NamedProp, now: Moment) -> PropEstimate:
    fix, track = prop.fix, prop.track
    covariance = fix.covariance_by(now)
    return PropEstimate(
        name, fix.pose, covariance, track.times_seen, track.stamp, prop.id, prop.labels
    )
