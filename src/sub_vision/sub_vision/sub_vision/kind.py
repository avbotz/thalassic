"""What a kind of prop is like, and how an image shows it."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from enum import Enum, auto

import numpy as np

from sub_vision.estimate import LastingErrors
from sub_vision.frame import BOX_AXES, BOX_PX, Features, Found, Frame, Sighting, Thing
from sub_vision.matching import Boxes
from sub_vision.pose import rot_z
from sub_vision.track import Track

# Sigma of a keypoint: pixels, or a share of the thing's size
KEYPOINT_PX = 5.0
KEYPOINT_FRACTION = 0.01
MIN_FACING = 0.3

Rows = tuple[np.ndarray, ...]


class Faces(Enum):
    ALL_AROUND = auto()
    FRONT = auto()
    FRONT_AND_BACK = auto()


class Kind:
    labels: frozenset[str]
    votes_by_label = False  # networks take its labels for each other
    spacing: float  # [m]
    stands_on_floor = False  # on the floor, which its heights are then from, not the surface
    height: tuple[float, float]  # [m]
    height_limits: tuple[float, float]  # [m]
    turns = True
    faces = Faces.ALL_AROUND
    size = 0.0  # [m]
    same_label_spacing = math.inf  # [m]
    things_to_confirm = 1
    reach: float  # [m]
    errors = LastingErrors()
    cut_box_factor = 3.0
    _features: Features

    @property
    def is_flat(self) -> bool:
        return self.faces is not Faces.ALL_AROUND

    def features(self, track: Track | None, frame: Frame) -> Features:
        return self._features

    def keypoint_px(self, distance: float, focal: float) -> float:
        return max(KEYPOINT_PX, KEYPOINT_FRACTION * self.size * focal / distance)

    def worst_rms_px(self, distance: float, focal: float) -> float:
        return math.inf

    def rests(self, frame: Frame) -> tuple[float, float]:
        height, sigma = self.height
        return height + self.stands_on_floor * frame.floor, sigma

    def is_possible_at(self, state: np.ndarray, frame: Frame) -> bool:
        (low, high), floor = self.height_limits, frame.floor
        low, high = (low + floor, high + floor) if self.stands_on_floor else (max(low, floor), high)
        is_blank = self.faces is Faces.FRONT and self.view(state, frame.camera.position)[1] <= 0.0
        return low <= state[2] <= high and not is_blank

    def view(self, state: np.ndarray, position: np.ndarray) -> tuple[float, float]:
        x, y, z, yaw = state.tolist()
        x, y, z = position[0] - x, position[1] - y, position[2] - z
        distance = math.sqrt(x * x + y * y + z * z) + 1e-6
        return distance, -(x * math.cos(yaw) + y * math.sin(yaw)) / distance

    def is_hard_to_miss(self, track: Track, position: np.ndarray) -> bool:
        distance, facing = self.view(track.mean, position)
        return distance < self.reach and (abs(facing) > 0.5 or not self.is_flat)

    def are_as_large(self, edges: np.ndarray, frame: Frame, among: np.ndarray) -> np.ndarray:
        return np.ones((len(among), len(edges)), dtype=bool)

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        for d in frame.untaken(self.labels):
            features = self.features(None, frame)
            state = self.guess(frame, d, features.outline[0])
            if state is not None:
                yield state, [(d, features, 0)]

    def guess(
        self, frame: Frame, d: int, outline: np.ndarray, yaw: float | None = None
    ) -> np.ndarray | None:
        camera, edges, is_whole = frame.camera, frame.edges[d], np.isfinite(frame.sigma[d])
        # The height says more: a width shrinks as the thing turns
        axis = 1 if is_whole[1] and is_whole[3] else 0
        if not (is_whole[axis] and is_whole[2 + axis]):
            return None
        yaw = frame.heading if yaw is None else yaw
        turned = outline @ rot_z(yaw).T
        depth = np.ptp(turned @ camera.rotation[:, axis]) / (edges[2 + axis] - edges[axis])
        ray = np.array([(edges[0] + edges[2]) / 2.0, (edges[1] + edges[3]) / 2.0, 1.0])
        middle = (turned.max(axis=0) + turned.min(axis=0)) / 2.0
        return np.array([*(camera.position + camera.rotation @ ray * depth - middle), yaw])

    def sighting(self, frame: Frame, state: np.ndarray, found: Found) -> Sighting:
        outlines = np.array([features.outline[k] for _, features, k in found])
        states = np.repeat(state[None], len(found), axis=0)
        boxes = Boxes.expected(states, np.zeros((len(found), 4, 4)), outlines, frame.camera)
        distance, facing = self.view(state, frame.camera.position)
        poor = 1.0 / max(abs(facing), MIN_FACING) if self.is_flat else 1.0
        legible = min(1.0, self.reach / distance)
        rows, votes = [], Counter()
        for (d, features, k), edges, points in zip(found, boxes.edges, boxes.points, strict=True):
            thing, first = features.things[k], features.offsets[k]
            if frame.keypoints[d] is not None and thing.keypoints is not None:
                sigma = poor * self.keypoint_px(distance, frame.camera.focal)
                rows.append(_by_keypoints(frame, d, thing, first, sigma))
            elif thing.middle is not None:
                rows.append(_by_middle(frame, d, thing, first, edges))
            else:
                rows.append(_by_edges(frame, d, thing, first, points, poor, self.cut_box_factor))
            vote = frame.detections[d].label if self.votes_by_label else thing.votes
            if vote is not None:
                votes[vote] += legible * frame.detections[d].score
        columns = [np.concatenate(column) for column in zip(*rows, strict=True)]
        things = frozenset(int(features.offsets[k]) for _, features, k in found)
        return Sighting(*columns, things, votes)

    def sightings(
        self, track: Track, found: Found, frame: Frame, states: list[np.ndarray]
    ) -> list[Sighting]:
        first, *others = [self.sighting(frame, state, found) for state in states]
        return [first, *(replace(seen, sigma=first.sigma) for seen in others)]


def _by_keypoints(frame: Frame, d: int, thing: Thing, first: int, sigma: float) -> Rows:
    rays, are_visible = frame.keypoints[d]
    i = np.flatnonzero(are_visible & np.isfinite(thing.keypoints[:, 0]))
    offsets = first + (2 * i[:, None] + (0, 1)).ravel()
    parts = np.repeat(np.broadcast_to(thing.part, len(thing.keypoints))[i], 2)
    points, axis = np.repeat(thing.keypoints[i], 2, axis=0), np.tile((0, 1), len(i))
    return points, axis, rays[i].ravel(), np.full(2 * len(i), sigma), offsets, parts


def _by_edges(
    frame: Frame, d: int, thing: Thing, first: int, points: np.ndarray, poor: float, cut: float
) -> Rows:
    is_whole = np.isfinite(frame.sigma[d])
    e = np.flatnonzero(is_whole)
    sigma = frame.sigma[d][e] * poor * (1.0 if is_whole.all() else cut)
    parts = np.full(len(e), thing.part if np.ndim(thing.part) == 0 else -1)
    return points[e], BOX_AXES[e], frame.edges[d][e], sigma, first + e, parts


def _by_middle(frame: Frame, d: int, thing: Thing, first: int, expected: np.ndarray) -> Rows:
    low, high = frame.edges[d][:2], frame.edges[d][2:]
    half = (expected[2:] - expected[:2]) / 2.0
    is_whole = np.isfinite(frame.sigma[d])
    middle = np.where(
        is_whole[:2] & ~is_whole[2:],
        low + half,
        np.where(is_whole[2:] & ~is_whole[:2], high - half, (low + high) / 2),
    )
    extent = half * frame.camera.focal
    rough = np.where(is_whole[:2] | is_whole[2:], 0.3 * extent, extent)
    is_uncut = is_whole[:2] & is_whole[2:]
    sigma = np.where(is_uncut, frame.sigma[d][:2], np.hypot(BOX_PX, rough))
    axis = np.arange(2)
    points, parts = np.tile(thing.middle, (2, 1)), np.full(2, thing.part)
    return points, axis, middle, sigma, first + axis, parts
