"""Tracks of all that looks like a prop: ours, the next course's, and false ones."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from sub_vision.estimate import Estimate
from sub_vision.frame import MAX_SIGMAS, Features, Found, Frame
from sub_vision.kind import Faces, Kind
from sub_vision.matching import Boxes
from sub_vision.pose import apart, wrap
from sub_vision.track import Track

MAX_NEW_DISTANCE = 20.0  # [m]
CONFIRMED_FIT_FACTOR = 1.7
NAME_VOTE_LEAD = 3.0
WRONG_NAME_COST = 14.0  # [chi²]
MISSED_INSIDE_BY = 1.0
VIEWS_APART = 0.25  # [m]
FORGET_AFTER = 15.0  # [s]
MAX_DISPUTES = 4
MAX_PASSED_OVER = 5
SQUARE = 0.25  # [rad], that a flat prop may be turned though it seems to face the camera


@dataclass(frozen=True)
class Measurement:
    """``[x, y, z, yaw]`` in odom by one frame, the track's where that does not tell."""

    pose: np.ndarray
    covariance: np.ndarray
    detections: tuple[int, ...]


@dataclass(frozen=True)
class _Expected:
    """What the frame should show, a row for each thing on each track."""

    tracks: list[Track]
    features: list[Features]
    first: np.ndarray
    track_of: np.ndarray
    boxes: Boxes
    blur: np.ndarray  # [px m]
    distances: np.ndarray  # [m]


class PropTracker(Kind):
    most = 8
    remembers_views = False
    last_stays = False

    def __init__(self, numbers: Iterator[int]):
        self.tracks: list[Track] = []
        self._numbers = numbers

    def process(self, frame: Frame) -> list[Measurement]:
        measurements = self._follow(frame) if self.tracks else []
        for state, found in self.find(frame):
            if (made := self._take(state, found, frame)) is not None:
                measurements.append(made)
        self._unite(frame)
        self.tracks = [
            t
            for t in self.tracks
            if t.confirmed or not (t.lost or frame.stamp - t.stamp > FORGET_AFTER)
        ]
        return measurements

    def _follow(self, frame: Frame) -> list[Measurement]:
        among = frame.untaken(self.labels)
        can_miss = not self.labels.isdisjoint(frame.looked_for)
        if (len(among) == 0 and not can_miss) or not (tracks := self._near_the_image(frame)):
            return []
        if not self.turns:
            for track in tracks:
                track.mean[3] = frame.heading
        expected = self._expect(tracks, frame)
        measurements, unseen = [], []
        found = self._found(expected, frame, among)
        for i, track in enumerate(tracks):
            made = self._measure(track, found[i], frame, track.states) if found[i] else None
            if made is None:
                unseen.append(i)
            else:
                measurements.append(made)
        if can_miss:
            self._note_missed(expected, unseen, frame)
        return measurements

    def _near_the_image(self, frame: Frame) -> list[Track]:
        camera = frame.camera
        seen = (np.array([t.mean[:3] for t in self.tracks]) - camera.position) @ camera.rotation
        wide, high = np.maximum(-frame.bounds[:2], frame.bounds[2:])
        near = []
        for track, (x, y, z) in zip(self.tracks, seen.tolist(), strict=True):
            variances = track.estimates[0].covariance.diagonal().tolist()
            size = self.features(track, frame).radius + 3.0 * math.sqrt(sum(variances[:3]))
            if max(-z, (abs(x) - wide * z) / 1.5, (abs(y) - high * z) / 1.5) < size:
                near.append(track)
        return near

    def _expect(self, tracks: list[Track], frame: Frame) -> _Expected:
        features = [self.features(t, frame) for t in tracks]
        counts = [len(f.things) for f in features]
        track_of = np.repeat(np.arange(len(tracks)), counts)
        states = np.array([t.mean for t in tracks])
        covariances = np.array([t.covariance(frame.moment) for t in tracks])
        boxes = Boxes.expected(
            states[track_of],
            covariances[track_of],
            np.concatenate([f.outline for f in features]),
            frame.camera,
        )
        distances, facing = np.array([self.view(s, frame.camera.position) for s in states]).T
        if self.faces is Faces.FRONT:
            boxes.are_ahead &= facing[track_of] > 0.2
        distances = distances[track_of]
        blur = np.sqrt(boxes.variance.max(axis=1)) * distances
        first = np.cumsum([0, *counts[:-1]])
        return _Expected(tracks, features, first, track_of, boxes, blur, distances)

    def _found(self, expected: _Expected, frame: Frame, among: np.ndarray) -> list[Found]:
        boxes, focal, track_of = expected.boxes, frame.camera.focal, expected.track_of
        # A picture taken for the one beside it is farther aside than its panel hangs
        hung = np.concatenate([f.loose for f in expected.features])
        aside = 1.3 / MAX_SIGMAS * self.errors.loose * focal / expected.distances[hung]
        boxes.variance[hung, ::2] += aside[:, None] ** 2
        # One too unsure to tell its things apart is put together by find()
        possible = boxes.are_ahead & (3.0 * expected.blur < self.same_label_spacing * focal)
        against = 0.0
        if self.votes_by_label:
            is_unsure = 3.0 * expected.blur > 2.0 * self.spacing * focal
            is_misnamed = _misnamed(expected.tracks, frame, among)[:, track_of]
            against = np.where(is_misnamed, np.where(is_unsure, np.inf, WRONG_NAME_COST), 0.0)
        else:
            codes = np.concatenate([f.codes for f in expected.features])
            possible = possible & (frame.codes[among][:, None] == codes)
        possible = possible & self.are_as_large(boxes.edges, frame, among)
        found: list[Found] = [[] for _ in expected.tracks]
        for d, row in boxes.pairs(frame, among, possible, against):
            i = track_of[row]
            found[i].append((d, expected.features[i], row - expected.first[i]))
        if self.same_label_spacing < math.inf:
            for i, its in enumerate(found):
                # One that explains few of the detections there is a step to the side
                if _count_inside(boxes.edges[expected.first[i]], frame, among) > 2 * len(its):
                    found[i] = []
        return found

    def _note_missed(self, expected: _Expected, unseen: list[int], frame: Frame) -> None:
        boxes, whole = expected.boxes, expected.first
        margin = (
            MISSED_INSIDE_BY * np.sqrt(boxes.variance[whole]) / frame.camera.focal * (1, 1, -1, -1)
        )
        is_inside = (boxes.edges[whole] - margin - frame.bounds) * (1, 1, -1, -1) > 0.0
        is_clear = boxes.are_ahead[whole] & is_inside.all(axis=1)
        only = self.last_stays and sum(t.confirmed and not t.lost for t in self.tracks) == 1
        for i in unseen:
            track = expected.tracks[i]
            # A network that never found it cannot miss it
            is_looked_for = not track.labels.isdisjoint(frame.looked_for)
            if not is_clear[i] or (only and track.confirmed) or not is_looked_for:
                continue
            if self.is_hard_to_miss(track, frame.camera.position):
                track.missed(frame)

    def _measure(
        self,
        track: Track,
        found: Found,
        frame: Frame,
        states: list[np.ndarray],
        afresh: bool = False,
    ) -> Measurement | None:
        """``afresh`` forgets what it knew, unless ``found`` does not fit either."""
        distance = self.view(states[0], frame.camera.position)[0]
        worst = self.worst_rms_px(distance, frame.camera.focal) * (
            CONFIRMED_FIT_FACTOR if track.confirmed else 1.0
        )
        unknown = self._anywhere(states, frame) if afresh else None
        seen = self.sightings(track, found, frame, states)
        fit = track.update(states, seen, frame, self, worst, unknown)
        if fit is None:
            return None
        its = [d for d, *_ in found]
        for d in its:
            frame.free[d] = False
        track.labels.update(frame.detections[d].label for d in its)
        if self.remembers_views:
            self._remember_view(track, frame, its[0])
        return Measurement(*fit.alone(), tuple(frame.index[d] for d in its))

    def _remember_view(self, track: Track, frame: Frame, d: int) -> None:
        at = frame.camera.position
        if not track.views or math.dist(track.views[-1][0], at) > VIEWS_APART:
            track.views.append((at, frame.sides(d)))

    def _take(self, state: np.ndarray, found: Found, frame: Frame) -> Measurement | None:
        distance = float(np.linalg.norm(state[:3] - frame.camera.position))
        if not self.is_possible_at(state, frame) or distance > MAX_NEW_DISTANCE:
            return None
        states = self._both_ways(state, frame)
        track = min(self.tracks, key=lambda t: apart(t.mean, state), default=None)
        if track is not None and apart(track.mean, state) < self.spacing:
            return self._correct(track, states, found, frame, distance)
        track = Track(next(self._numbers), self._anywhere(states, frame), frame)
        made = self._measure(track, found, frame, states)
        sigma = math.sqrt(np.trace(track.covariance()[:2, :2]))
        if made is None or sigma > 0.4 * distance + 0.2:
            return None
        self.tracks.append(track)
        if len(self.tracks) > self.most:
            self.tracks.remove(min(self.tracks, key=_worth))
        return made

    def _correct(
        self,
        track: Track,
        states: list[np.ndarray],
        found: Found,
        frame: Frame,
        distance: float,
    ) -> Measurement | None:
        is_taken = track.moment is frame.moment
        if not is_taken:
            if not self.turns:
                track.mean[3] = states[0][3]
            as_turned = [
                min(states, key=lambda s: abs(wrap(s[3] - e.mean[3]))) for e in track.estimates
            ]
            if (made := self._measure(track, found, frame, as_turned)) is not None:
                return made
        # From afar it says nothing against a nearer look
        if distance >= self.reach:
            return None
        seen = len(self.sighting(frame, states[0], found).rays)
        track.against += seen * (not is_taken or seen > track.explained)
        if track.against < MAX_DISPUTES * seen:
            return None
        return self._measure(track, found, frame, states, afresh=True)

    def _both_ways(self, state: np.ndarray, frame: Frame) -> list[np.ndarray]:
        """A flat prop looks the same turned as far to the other side of the line of sight."""
        if not self.is_flat:
            return [state]
        x, y = state[:2] - frame.camera.position[:2]
        towards = math.atan2(y, x)
        if math.cos(state[3] - towards) < 0.0:
            towards += math.pi
        turned = math.remainder(state[3] - towards, math.tau)
        turned = math.copysign(max(SQUARE, abs(turned)), turned)
        return [np.array([*state[:3], wrap(towards + turn)]) for turn in (turned, -turned)]

    def _anywhere(self, states: list[np.ndarray], frame: Frame) -> list[Estimate]:
        level = 0.5 * float(np.linalg.norm(states[0][:3] - frame.camera.position)) + 1.0
        height, sigma = self.rests(frame)
        turn = 1.5 if self.turns else 1e-3
        if len(states) > 1:
            turn = abs(wrap(states[1][3] - states[0][3])) / 2.0
        around = np.diag(np.square((level, level, sigma, turn)))
        along = np.zeros((4, self.errors.count))
        return [Estimate(np.array((*s[:2], height, s[3])), around, along) for s in states]

    def _unite(self, frame: Frame) -> None:
        """Two are of one prop if one began with a view that misled. The older's id stays."""
        for seen in [t for t in self.tracks if t.moment is frame.moment]:
            for other in self.tracks:
                if other.moment is frame.moment or apart(other.mean, seen.mean) >= self.spacing:
                    continue
                other.passed_over += 1
                if other.passed_over >= MAX_PASSED_OVER:
                    stays, goes = sorted((seen, other), key=lambda t: (not t.kept, t.id))
                    if stays is other:
                        stays.become(seen)
                    self.tracks.remove(goes)
                    break


def _misnamed(tracks: list[Track], frame: Frame, among: np.ndarray) -> np.ndarray:
    """``(N, M)``: detections called otherwise than tracks surely were."""
    names = [track.votes.reading(NAME_VOTE_LEAD) for track in tracks]
    labels = [frame.detections[d].label for d in among]
    misnamed = [[name not in (None, label) for name in names] for label in labels]
    return np.reshape(misnamed, (len(among), len(tracks)))


def _count_inside(box: np.ndarray, frame: Frame, among: np.ndarray) -> int:
    middles = (frame.edges[among][:, :2] + frame.edges[among][:, 2:]) / 2.0
    return int(((middles > box[:2]) & (middles < box[2:])).all(axis=1).sum())


def _worth(track: Track) -> tuple:
    return track.kept, track.confirmed and not track.lost, track.times_seen, track.stamp
