"""One image's detections as rays, for the trackers to take what is theirs, and what each kind of
prop shows."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

import cv2
import numpy as np

from sub_vision.detection import KEYPOINTS, LABELS, Detection, View
from sub_vision.drift import Moment
from sub_vision.pose import Camera

# A box's edge or a keypoint this near the image's border may be cut off [px]
EDGE_PX = 6.0
MIN_KEYPOINT_SCORE = 0.5
# There are never more things in view with one label, or in all: of more the best are taken
MOST_ALIKE, MOST = 20, 60
# No detection is this far out of the image [px]
FARTHEST_PX = 1e5
# Sigma of a box's edge: pixels, and a fraction of the box's size
BOX_PX, BOX_FRACTION = 4.0, 0.02
# The camera's attitude and pose lag the image by up to this [s]: points are off by the turn rate
# times it
LATENCY = 0.01
_CODES = {label: i for i, label in enumerate(LABELS)}
# The image axis of a box's edges x1, y1, x2, y2
BOX_AXES = np.array([0, 1, 0, 1])


def usable(view: View) -> bool:
    numbers = (view.rotation, view.position, view.matrix, view.distortion, view.stamp)
    return (
        # Positions [m], pixels and stamps [s] are all far below that
        all((np.abs(n) < 1e10).all() for n in numbers)
        and 10.0 < view.matrix[0, 0] < 1e5
        and np.abs(view.rotation @ np.transpose(view.rotation) - np.eye(3)).max() < 0.01
        and np.abs(view.position).max() < 1e4
    )


def heading(view: View) -> float:
    """The yaw of what is ahead in a front camera's image, or up in a down camera's."""
    ahead = view.rotation @ ((0, 0, 1) if view.camera == "front" else (0, -1, 0))
    return math.atan2(ahead[1], ahead[0])


@dataclass(frozen=True)
class Sighting:
    """Points of a prop found in an image, a row for each image coordinate: where it is on the prop,
    the image axis it is measured on (0: x, 1: y), its ray, its sigma [px], which of the track's
    offsets it carries, and which loose part of the prop it is on (-1: none). ``things`` are those on
    the prop that were found, by their first offsets."""

    points: np.ndarray  # (N, 3)
    axis: np.ndarray
    rays: np.ndarray
    sigma: np.ndarray
    offsets: np.ndarray
    parts: np.ndarray
    things: frozenset[int]
    votes: Counter = field(default_factory=Counter)  # for what the prop shows


class Frame:
    """The usable detections of one image, as arrays with a row each. ``free`` are those no tracker
    has taken yet."""

    def __init__(
        self,
        view: View,
        detections: Iterable[Detection],
        image: np.ndarray | None = None,
        looked_for: Collection[str] | None = None,
        turning: float = 0.0,
        period: float = 1.0,
        floor: float = -2.15,
        moment: Moment | None = None,
    ):
        """Without a ``moment`` the vehicle has been at odom's origin, and not turned."""
        self.view, self.image, self.period, self.floor = view, image, period, floor
        self.stamp = view.stamp
        self.moment = moment or Moment(view.stamp, 0.0, 0.0)
        self.camera = Camera(view.rotation, view.position, float(view.matrix[0, 0]))
        self.jitter = turning * LATENCY * self.camera.focal
        self.looked_for = frozenset(LABELS if looked_for is None else looked_for)
        self.heading = heading(view)

        detections = list(detections)
        kept = [i for i, d in enumerate(detections) if self._usable(d)]
        if len(kept) > MOST_ALIKE:
            alike: Counter = Counter()
            for i in sorted(kept, key=lambda i: -detections[i].score):
                label = detections[i].label
                if alike[label] == MOST_ALIKE or alike.total() == MOST:
                    kept.remove(i)
                else:
                    alike[label] += 1
        self.skipped = len(detections) - len(kept)
        self.index = kept
        self.detections = [detections[i] for i in kept]
        self.codes = np.array([_CODES[d.label] for d in self.detections], dtype=int)
        self.free = [True] * len(kept)

        width, height = view.size
        limits = np.array([[EDGE_PX, EDGE_PX], [width - EDGE_PX, height - EDGE_PX]])
        # Corners and the middles of the sides, of which a curved lens has either farther in
        border = np.array([(x, y) for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0)])
        border = limits[0] + border * (limits[1] - limits[0])
        boxes = np.array([d.box for d in self.detections], dtype=float).reshape(-1, 4)
        middle = (boxes[:, :2] + boxes[:, 2:]) / 2.0
        edges = np.repeat(middle[:, None], 4, axis=1)
        edges[:, range(4), BOX_AXES] = boxes
        none = np.zeros((0, 2))
        points = [none if d.keypoints is None else d.keypoints[:, :2] for d in self.detections]
        rays = self._undistort(np.concatenate([border, edges.reshape(-1, 2), *points]))
        x, y = rays[: len(border)].reshape(3, 3, 2).transpose(2, 0, 1)
        # x1, y1, x2, y2 of what is in the image for sure
        self.bounds = np.array([x[0].max(), y[:, 0].max(), x[2].min(), y[:, 2].min()])
        ends = len(border) + edges.shape[0] * 4
        self.edges = rays[len(border) : ends].reshape(-1, 4, 2)[:, range(4), BOX_AXES]
        size = np.tile(boxes[:, 2:] - boxes[:, :2], 2)
        cut = np.hstack([boxes[:, :2] < limits[0], boxes[:, 2:] > limits[1]])
        self.sigma = np.where(cut, np.inf, BOX_PX + BOX_FRACTION * size)
        # Rays, and which are in view
        self.keypoints: list[tuple[np.ndarray, np.ndarray] | None] = []
        for d, p in zip(self.detections, points, strict=True):
            if d.keypoints is None:
                self.keypoints.append(None)
                continue
            inside = (p > limits[0]).all(axis=1) & (p < limits[1]).all(axis=1)
            visible = inside & (d.keypoints[:, 2] >= MIN_KEYPOINT_SCORE)
            self.keypoints.append((rays[ends : ends + len(p)], visible))
            ends += len(p)

    def _undistort(self, pixels: np.ndarray) -> np.ndarray:
        return cv2.undistortPoints(pixels[:, None], self.view.matrix, self.view.distortion)[:, 0]

    def _usable(self, d: Detection) -> bool:
        box = np.asarray(d.box, dtype=float).ravel().tolist()
        if d.label not in _CODES or len(box) != 4:
            return False
        # Nor is nan less than anything
        if not all(abs(number) < FARTHEST_PX for number in (*box, d.score)):
            return False
        if d.keypoints is not None:
            # A row for each: x, y, score, and what later models may add
            shape = np.shape(d.keypoints)
            if len(shape) != 2 or shape[0] != len(KEYPOINTS[d.label]) or shape[1] < 3:
                return False
            if not (np.abs(d.keypoints) < FARTHEST_PX).all():
                return False
        (x1, y1, x2, y2), (width, height) = box, self.view.size
        inside = x2 > 0.0 and y2 > 0.0 and x1 < width and y1 < height
        return inside and x2 - x1 > 2.0 and y2 - y1 > 2.0

    def sides(self, d: int) -> np.ndarray:
        """The middles of a box's sides, left, top, right and bottom, as rays in odom that are as
        long as the focal length [px]."""
        x1, y1, x2, y2 = self.edges[d].tolist()
        x, y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rays = np.array([(x1, y, 1.0), (x, y1, 1.0), (x2, y, 1.0), (x, y2, 1.0)])
        return self.camera.focal * rays @ self.camera.rotation.T

    def left(self, labels: Collection[str]) -> np.ndarray:
        """The free detections of these labels."""
        left = (i for i, d in enumerate(self.detections) if self.free[i] and d.label in labels)
        return np.fromiter(left, dtype=int)


@dataclass(frozen=True)
class Thing:
    """Something a detector finds on a prop, in the prop's frame. Its box touches ``outline``;
    ``keypoints`` are the label's, nan where they are not known. It ``votes`` for what the prop
    shows when it is found there. ``middle`` is given for a thing whose turn in the image is not
    known: then only the middle of its box counts, and ``outline`` says about how large that is.
    ``part`` is the loose part of the prop that it is on, or a number for each keypoint."""

    label: str
    outline: np.ndarray
    keypoints: np.ndarray | None = None
    votes: str | None = None
    middle: np.ndarray | None = None
    part: int | np.ndarray = -1


class Features:
    """What a prop shows, the first being the whole of it. Every thing has offsets of its own, four
    for its box's edges or two for each keypoint; ``offsets`` numbers their first ones."""

    def __init__(self, things: list[Thing], offsets: list[int]):
        self.things = things
        self.codes = codes(t.label for t in things)
        self.outline = np.array([np.resize(t.outline, (8, 3)) for t in things])
        self.offsets = np.array(offsets)
        self.loose = np.array([np.ndim(t.part) == 0 and t.part >= 0 for t in things])
        self.radius = float(np.linalg.norm(self.outline, axis=2).max())  # [m]


def codes(labels: Iterable[str]) -> np.ndarray:
    return np.array([_CODES[label] for label in labels])


def diamond(at, width: float, height: float) -> np.ndarray:
    """The outline of a round picture across the prop: the middles of its box's sides."""
    x, y, z = at
    w, h = width / 2.0, height / 2.0
    return np.array([(x, y + w, z), (x, y, z + h), (x, y - w, z), (x, y, z - h)])


def lying(at, length: float, width: float) -> np.ndarray:
    """Corners of a level rectangle, ``length`` along the prop's x: upper left first and clockwise
    as seen from above."""
    x, y, z = at
    u, w = length / 2.0, width / 2.0
    return np.array([(x + u, y + w, z), (x + u, y - w, z), (x - u, y - w, z), (x - u, y + w, z)])


def disc(at, diameter: float) -> np.ndarray:
    """The outline of a level round thing."""
    a = np.arange(8) * np.pi / 4.0
    return np.asarray(at) + np.column_stack([np.cos(a), np.sin(a), 0.0 * a]) * diameter / 2.0


def rectangle(at, width: float, height: float) -> np.ndarray:
    """Corners, upper left first and clockwise as looked at along the prop's x."""
    x, y, z = at
    w, h = width / 2.0, height / 2.0
    return np.array([(x, y + w, z + h), (x, y - w, z + h), (x, y - w, z - h), (x, y + w, z - h)])
