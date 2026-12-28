"""One image's detections as rays, and what props show."""

from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass

import numpy as np

from sub_vision.detection import LABELS, Detection, View
from sub_vision.drift import Moment
from sub_vision.pose import Camera

EDGE_PX = 6.0
MIN_KEYPOINT_SCORE = 0.5
# Sigma of a box's edge: pixels, and a share of its size
BOX_PX = 4.0
BOX_FRACTION = 0.02
SHIFT_SIGMA_PX = 4.0
MAX_SIGMAS = 4.0
POSE_LATENCY = 0.01  # [s]
BOX_AXES = np.array([0, 1, 0, 1])  # of x1, y1, x2, y2
_CODES = {label: i for i, label in enumerate(LABELS)}


@dataclass(frozen=True)
class Sighting:
    """A row for each image coordinate of a point."""

    points: np.ndarray  # (N, 3) on the prop
    axis: np.ndarray  # of the image, 0: x, 1: y
    rays: np.ndarray
    sigma: np.ndarray  # [px]
    offsets: np.ndarray  # which of the track's lasting errors
    parts: np.ndarray  # loose ones, -1: none
    things: frozenset[int]
    votes: defaultdict[str, float]


@dataclass(frozen=True)
class Keypoints:
    """A row for each of a detection's."""

    pixels: np.ndarray
    rays: np.ndarray
    are_visible: np.ndarray


class Frame:
    def __init__(
        self,
        view: View,
        detections: Iterable[Detection],
        *,
        image: np.ndarray | None,
        looked_for: Collection[str] | None,
        turning: float,  # [rad/s]
        period: float,  # [s]
        floor: float,  # [m]
        moment: Moment,
    ):
        self.view, self.image, self.period, self.floor = view, image, period, floor
        self.stamp, self.moment, self.heading = view.stamp, moment, view.heading
        self.camera = Camera(view.rotation, view.position, float(view.matrix[0, 0]))
        self.jitter = turning * POSE_LATENCY * self.camera.focal  # [px]
        self.looked_for = frozenset(LABELS if looked_for is None else looked_for)

        detections = list(detections)
        self.index = [i for i, d in enumerate(detections) if self._is_usable(d)]
        self.skipped = len(detections) - len(self.index)
        self.detections = [detections[i] for i in self.index]
        self.codes = np.array([_CODES[d.label] for d in self.detections], dtype=int)
        self.free = [True] * len(self.detections)
        self._measure()

    def _is_usable(self, d: Detection) -> bool:
        (x1, y1, x2, y2), (width, height) = d.box, self.view.size
        inside = x2 > 0.0 and y2 > 0.0 and x1 < width and y1 < height
        return d.label in _CODES and inside and x2 - x1 > 2.0 and y2 - y1 > 2.0

    def _measure(self) -> None:
        """``sigma`` [px] is inf where the image cuts a box."""
        size = np.array(self.view.size)
        low, high = np.full(2, EDGE_PX), size - EDGE_PX
        # A curved lens has either farther in.
        thirds = np.array([(x, y) for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0)])
        border = low + thirds * (high - low)
        boxes = np.array([d.box for d in self.detections], dtype=float).reshape(-1, 4)
        sides = np.repeat(((boxes[:, :2] + boxes[:, 2:]) / 2.0)[:, None], 4, axis=1)
        sides[:, range(4), BOX_AXES] = boxes
        given = [d.keypoints for d in self.detections if d.keypoints is not None]
        pixels = [keypoints[:, :2] for keypoints in given]
        border, sides, *rays = self._rays(border, sides.reshape(-1, 2), *pixels)

        x, y = border.reshape(3, 3, 2).transpose(2, 0, 1)
        self.bounds = np.array([x[0].max(), y[:, 0].max(), x[2].min(), y[:, 2].min()])
        self.edges = sides.reshape(-1, 4, 2)[:, range(4), BOX_AXES]
        extent = np.tile(boxes[:, 2:] - boxes[:, :2], 2)
        is_cut = np.hstack([boxes[:, :2] < low, boxes[:, 2:] > high])
        self.sigma = np.where(is_cut, np.inf, BOX_PX + BOX_FRACTION * extent)
        in_view = [
            ((k[:, :2] > low) & (k[:, :2] < high)).all(axis=1) & (k[:, 2] >= MIN_KEYPOINT_SCORE)
            for k in given
        ]
        measured = map(Keypoints, pixels, rays, in_view, strict=True)
        self.keypoints = [None if d.keypoints is None else next(measured) for d in self.detections]

    def _rays(self, *pixels: np.ndarray) -> list[np.ndarray]:
        rays = self.view.rays(np.concatenate(pixels))
        return np.split(rays, np.cumsum([len(some) for some in pixels[:-1]]))

    def sides(self, d: int) -> np.ndarray:
        """Middles of its box's left, top, right, bottom: rays in odom, a focal length [px] long."""
        x1, y1, x2, y2 = self.edges[d].tolist()
        x, y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rays = np.array([(x1, y, 1.0), (x, y1, 1.0), (x2, y, 1.0), (x, y2, 1.0)])
        return self.camera.focal * rays @ self.camera.rotation.T

    def untaken(self, labels: Collection[str]) -> np.ndarray:
        left = (i for i, d in enumerate(self.detections) if self.free[i] and d.label in labels)
        return np.fromiter(left, dtype=int)


@dataclass(frozen=True)
class Thing:
    """On a prop, in its frame. The box touches ``outline``."""

    label: str
    outline: np.ndarray
    keypoints: np.ndarray | None = None
    votes: str | None = None
    middle: np.ndarray | None = None
    part: int = -1
    part_of_keypoint: np.ndarray | None = None  # None: all of them on ``part``


class Features:
    """The first thing is the whole prop. ``offsets`` are each thing's first: four for a box's
    edges, two per keypoint.
    """

    def __init__(self, things: list[Thing], offsets: list[int]):
        self.things = things
        self.codes = codes(t.label for t in things)
        self.outline = np.array([np.resize(t.outline, (8, 3)) for t in things])
        self.offsets = np.array(offsets)
        self.loose = np.array([t.part >= 0 for t in things])
        self.radius = float(np.linalg.norm(self.outline, axis=2).max())  # [m]


Found = list[tuple[int, Features, int]]


def codes(labels: Iterable[str]) -> np.ndarray:
    return np.array([_CODES[label] for label in labels])


def diamond(at, width: float, height: float) -> np.ndarray:
    x, y, z = at
    w, h = width / 2.0, height / 2.0
    return np.array([(x, y + w, z), (x, y, z + h), (x, y - w, z), (x, y, z - h)])


def disc(at, diameter: float) -> np.ndarray:
    a = np.arange(8) * np.pi / 4.0
    return np.asarray(at) + np.column_stack([np.cos(a), np.sin(a), 0.0 * a]) * diameter / 2.0
