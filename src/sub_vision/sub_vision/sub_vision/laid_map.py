"""The course map during a run: laid over odom by what is seen, or refuted by it."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from sub_vision.course import CourseMap, Pose, kind_of
from sub_vision.drift import Fix, Release, Way
from sub_vision.pose import relative, spread, wrap, x_y_yaw
from sub_vision.track import Track

MAPPED_KINDS = frozenset(("path", "slalom", "bin", "torpedo", "octagon", "table"))
REFUTED_SIGMAS = 2.5
SAVED_SIGMA = 0.3  # [m]
OUT_OF_SIGHT_AFTER = 20.0  # [s]
NO_MAP = CourseMap({}, SAVED_SIGMA)


class LaidMap:
    def __init__(self, course_map: CourseMap, release: Release, way: Way):
        self.course_map = self._given = course_map
        self.places: dict[str, Pose] = {}
        self._release, self._way = release, way

    @property
    def is_refuted(self) -> bool:
        return self.course_map is not self._given

    def places_of(self, kind: str) -> dict[str, Pose]:
        return {name: pose for name, pose in self.places.items() if kind_of(name) == kind}

    def lay(self, seen: Mapping[str, Pose]) -> None:
        """A map that most of them, and at least two, speak against is another course's."""
        release = None if "gate" in seen else self._release_by_the_crew()
        self.places = {}
        if "gate" not in seen and release is None:
            return
        self.places, off = self.course_map.place(seen, release)
        against = sum(sigmas > REFUTED_SIGMAS for sigmas in off.values())
        if against >= 2 and 2 * against >= len(off):
            self.course_map = self.course_map.without_props()
            self.places, _ = self.course_map.place({}, release)

    def places_by_the_crew(self) -> dict[str, Pose]:
        release = self._release_by_the_crew()
        return {} if release is None else self.course_map.place({}, release)[0]

    def _release_by_the_crew(self) -> Pose | None:
        if self.course_map.gate is None or self._release.gate_heading is None:
            return None
        x, y, yaw = x_y_yaw(self._release.pose)
        pose = np.array([x, y, 0.0, wrap(yaw + self._release.gate_heading)])
        covariance = np.zeros((4, 4))
        if self._way.begun is not None:
            covariance += self._way.now.drift(self._way.begun, pose)
        return pose, covariance


class Findings:
    def __init__(self):
        self._fixes: dict[str, Fix] = {}
        self._gate_id = 0
        self._earlier_gates: list[Fix] = []

    def update(self, fixes: dict[str, Fix], gate: Track | None) -> None:
        before = self._fixes.get("gate")
        if gate is not None and gate.id != self._gate_id:
            self._gate_id, self._earlier_gates = gate.id, []
        elif gate is not None and before is not None:
            if gate.stamp - before.moment.stamp > OUT_OF_SIGHT_AFTER:
                self._earlier_gates.append(before)
        self._fixes = fixes

    def rebase(self, origin: tuple[float, float, float]) -> None:
        self._fixes = {name: fix.rebased(origin) for name, fix in self._fixes.items()}
        self._earlier_gates = [fix.rebased(origin) for fix in self._earlier_gates]

    def corrected(self, course_map: CourseMap, gate: Fix, release: Release) -> CourseMap:
        gates = [*self._earlier_gates, self._fixes.get("gate", gate)]
        seen: dict[str, Pose] = {}
        for name, fix in self._fixes.items():
            if kind_of(name) in MAPPED_KINDS:
                # The way out and the way home are metres of drift apart
                ways = [fix.seen_from(gate) for gate in gates]
                seen[name] = min(ways, key=lambda way: spread(way[1]))
        corrected = course_map.corrected(seen, SAVED_SIGMA)
        if "gate" not in self._fixes:
            return replace(corrected, gate=course_map.gate, sigma=course_map.sigma)
        (x, y, _), at = x_y_yaw(release.pose), gates[0].pose
        from_release = relative(at, (x, y, math.atan2(at[1] - y, at[0] - x)))
        return replace(corrected, gate=from_release[[0, 1, 3]])
