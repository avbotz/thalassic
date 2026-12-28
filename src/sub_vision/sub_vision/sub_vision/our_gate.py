from __future__ import annotations

import math

import numpy as np

from sub_vision.course import Pose
from sub_vision.drift import Way
from sub_vision.gate import Gates
from sub_vision.laid_map import LaidMap
from sub_vision.our_course import Choices
from sub_vision.pose import apart, in_frame, spread, wrap, x_y_yaw
from sub_vision.track import Track

MAX_BEARING_ERROR = math.radians(60.0)
TRUST_THE_CREW = 10.0  # [s]
DISTANCE_TOLERANCE = 2.0  # [m]
MAX_BEYOND_THE_MAP = 3.0  # [m]
NEAR_THE_MAP = 3.0  # [m]
NEAR_THE_MAP_SIGMAS = 2.5
MAX_DRIFT = 5.5  # [m]
MOST_DRIFT_SIGMAS = 3.0
NEAR_A_ROW = 1.5  # [m]
ASSUMED_DISTANCE = 3.5  # [m]
GAIN_PER_DOUBLING = 2.0  # [m]


class OurGate:
    """The one passed stays ours. Before, it is one near the release and where crew or map say."""

    def __init__(
        self,
        gates: Gates,
        half_width: float,
        within: float,
        way: Way,
        laid_map: LaidMap,
        choices: Choices,
    ):
        self.passed: Track | None = None
        self._gates, self._half_width, self._within = gates, half_width, within
        self._release, self._way = gates.release, way
        self._laid_map, self._choices = laid_map, choices
        self._seen_from_the_front: set[int] = set()

    def note_passing(self, position: np.ndarray) -> None:
        if self.passed is not None:
            return
        rows = [pose for pose, _ in self._laid_map.places_of("slalom").values()]
        before = set()
        for track in self._gates.tracks:
            if not track.confirmed:
                continue
            ahead, aside = in_frame(x_y_yaw(track.mean), position)
            if ahead < 0.0:
                before.add(track.id)
            is_through = position[2] < track.mean[2] and abs(aside) < self._half_width
            if (
                track.id in self._seen_from_the_front
                and ahead > 0.0
                and is_through
                and all(apart(track.mean, row) > NEAR_A_ROW for row in rows)
            ):
                self.passed, track.kept = track, True
                return
        self._seen_from_the_front = before

    def find(self, expected: Pose | None, stamp: float) -> Track | None:
        if self.passed is not None:
            self._find_again(self.passed)
            return self.passed
        gates = self._gates.tracks
        # No second gate stands there: the one seen most is it
        ours = self._choices.pick(
            "gate", gates, lambda t: self._off(t, expected) - GAIN_PER_DOUBLING * t.doublings, stamp
        )
        if ours is None and gates and stamp - self._way.begun.stamp > TRUST_THE_CREW:
            ours = self._choices.pick(
                "gate", self._as_far_as(expected), lambda t: -GAIN_PER_DOUBLING * t.doublings, stamp
            )
        return ours

    def _off(self, track: Track, expected: Pose | None) -> float:
        if expected is not None:
            place, covariance = expected
            miss = apart(track.mean, place)
            # From a dock across the pool the vehicle's heading counts
            most = max(NEAR_THE_MAP, NEAR_THE_MAP_SIGMAS * spread(covariance))
            return miss if miss < most else math.inf
        release, aside = self._release, 0.0
        if release.gate_heading is not None:
            x, y = track.mean[:2] - release.pose[:2]
            aside = wrap(math.atan2(y, x) - release.pose[3] - release.gate_heading)
        within, mapped = self._within, self._laid_map.course_map.gate
        if mapped is not None:
            within = math.hypot(*mapped[:2]) + MAX_BEYOND_THE_MAP
        is_near = apart(track.mean, release.pose) < within and abs(aside) < MAX_BEARING_ERROR
        return 0.0 if is_near else math.inf

    def _as_far_as(self, expected: Pose | None) -> list[Track]:
        release, least, most = self._release.pose, 0.0, self._within
        if expected is not None and not self._laid_map.is_refuted:
            away = apart(expected[0], release)
            least, most = away - DISTANCE_TOLERANCE, min(most, away + DISTANCE_TOLERANCE)
        return [t for t in self._gates.tracks if least < apart(t.mean, release) < most]

    def _find_again(self, gate: Track) -> None:
        lost = gate.fix()
        off = {
            t: apart(t.mean, lost.pose)
            for t in self._gates.tracks
            if t.confirmed and t.begun.stamp > lost.moment.stamp
        }

        def may_have_drifted(track: Track) -> bool:
            sigma = spread(lost.covariance_by(track.begun))
            return off[track] < min(MAX_DRIFT, MOST_DRIFT_SIGMAS * sigma)

        if (seen := min(filter(may_have_drifted, off), key=off.get, default=None)) is not None:
            gate.become(seen)
            self._gates.tracks.remove(seen)

    def entrance(self, gate: Track | None) -> tuple[float, float, float]:
        if gate is not None:
            return x_y_yaw(gate.mean)
        if "gate" in self._laid_map.places:
            return x_y_yaw(self._laid_map.places["gate"][0])
        x, y, yaw = x_y_yaw(self._release.pose)
        yaw += self._release.gate_heading or 0.0
        return x + ASSUMED_DISTANCE * math.cos(yaw), y + ASSUMED_DISTANCE * math.sin(yaw), yaw
