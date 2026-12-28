"""The path markers, whose ends look the same."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping

import numpy as np

from sub_description.game import Game, lying
from sub_vision.estimate import LastingErrors
from sub_vision.frame import Features, Found, Frame, Sighting, Thing
from sub_vision.lying import Lying
from sub_vision.our_course import NamedProp, OurCourse
from sub_vision.pose import apart, rot_z, wrap
from sub_vision.slalom import Row
from sub_vision.track import Track

FIRST_MARKER_WITHIN = 4.5  # [m]


class Paths(Lying):
    labels = frozenset(("path",))
    spacing = 1.5
    height_limits = (-0.15, 0.95)
    reach = 1.5
    above_feet_sigma = 0.03
    errors = LastingErrors(stretch=(0.02, 0.02), own=8)

    def __init__(self, game: Game, numbers: Iterator[int]):
        super().__init__(numbers)
        path = game.props["path"]
        self.size, self.above_feet = path["length"], path["height"]
        corners = lying((0.0, 0.0, 0.0), path["width"], path["length"])
        # Its corners either way round
        self._ways = [
            Features([Thing("path", corners, np.roll(corners, i, axis=0), middle=np.zeros(3))], [0])
            for i in (0, 2)
        ]
        self._features = self._ways[0]

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        for d in frame.untaken(self.labels):
            if frame.keypoints[d] is None:
                state = self.guess(frame, d, self._features.outline[0])
            else:
                state = self._by_corners(frame, d)
            if state is not None:
                if any(self._is_the_other_way_round(track, state) for track in self.tracks):
                    state[3] = wrap(state[3] + math.pi)
                yield state, [(d, self._features, 0)]

    def _is_the_other_way_round(self, track: Track, state: np.ndarray) -> bool:
        return apart(track.mean, state) < self.spacing and math.cos(track.mean[3] - state[3]) < 0.0

    def _by_corners(self, frame: Frame, d: int) -> np.ndarray | None:
        rays, is_visible = frame.keypoints[d]
        z, _ = self.rests(frame)
        found = [self.meets(frame, ray, z) for ray in rays[is_visible]]
        if len(found) < 2 or any(at is None for at in found):
            return None
        found, corners = np.array(found), self._features.things[0].keypoints[is_visible]
        a, b = corners - corners.mean(axis=0), found - found.mean(axis=0)
        yaw = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a[:, :2] * b[:, :2]).sum())
        return np.array([*(found - corners @ rot_z(yaw).T).mean(axis=0)[:2], z, yaw])

    def sighting(self, frame: Frame, state: np.ndarray, found: Found) -> Sighting:
        [(d, *_)] = found
        if frame.keypoints[d] is None:
            return super().sighting(frame, state, found)
        corners = self._features.things[0].outline @ rot_z(state[3]).T + state[:3]
        seen = (corners - frame.camera.position) @ frame.camera.rotation
        expected, rays = seen[:, :2] / seen[:, 2:], frame.keypoints[d][0]
        off = [np.abs(expected - np.roll(rays, i, axis=0)).sum() for i in (0, 2)]
        way = self._ways[int(np.argmin(off))]
        return super().sighting(frame, state, [(d, way, 0)])


def name_paths(paths: Paths, course: OurCourse, rows: Mapping[str, Row]) -> dict[str, NamedProp]:
    """One points to the next task, the other on from the last: the slalom is between the two."""

    def is_first(track: Track) -> bool:
        if "path_1" in course.places and "path_2" in course.places:
            first, second = (course.places[name][0] for name in ("path_1", "path_2"))
            return apart(track.mean, first) < apart(track.mean, second)
        return course.ahead(track.mean) < FIRST_MARKER_WITHIN

    named = {}
    for name, wants_first in (("path_1", True), ("path_2", False)):
        tracks = [t for t in paths.tracks if is_first(t) == wants_first]
        if (track := course.ours(name, tracks)) is None:
            continue
        fix = track.fix()
        x, y = fix.pose[:2]
        slalom = [
            row.pose
            for row in rows.values()
            if (course.ahead(row.pose) > course.ahead(fix.pose)) == wants_first
        ]
        towards = course.entrance[2]
        if name in course.places:
            towards = float(course.places[name][0][3])
        elif slalom:
            towards = (
                math.atan2(slalom[0][1] - y, slalom[0][0] - x)
                if wants_first
                else math.atan2(y - slalom[-1][1], x - slalom[-1][0])
            )
        if math.cos(fix.pose[3] - towards) < 0.0:
            fix.pose[3] = wrap(fix.pose[3] + math.pi)
        named[name] = NamedProp(track, fix)
    return named
