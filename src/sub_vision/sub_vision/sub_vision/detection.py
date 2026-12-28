"""What a detector, network or simulator, reports. No ROS here."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

CAMERAS = ("front", "down")
# Of a picture or a sheet as it is meant to be looked at
CORNERS = ("upper_left", "upper_right", "lower_right", "lower_left")

_PICTURES_ON_GATE_AND_OCTAGON = ("compass", "hammer_and_wrench", "buoy", "sos")
_PICTURES_IN_BINS_AND_ON_TORPEDO_BOARD = ("fire", "blood", "fire_truck", "ambulance")
_PICTURES_ON_OBJECTS = ("nut_bolt", "plug", "pill", "bandage")
_PICTURES_IN_BASKETS = ("warning", "helmet")

# By label, in a model's order. Boxes are around a picture's print, and an opening's ring
KEYPOINTS: dict[str, tuple[str, ...]] = {
    "gate": (
        *CORNERS,
        *(f"left_panel_{c}" for c in CORNERS),
        *(f"right_panel_{c}" for c in CORNERS),
    ),
    "path": CORNERS,
    "red_pole": ("top", "bottom"),
    "white_pole": ("top", "bottom"),
    "torpedo_board": CORNERS,
    "opening": (),
    "table": CORNERS,
    "crate": CORNERS,
    # Of the square that each picture is printed on
    **dict.fromkeys(
        (
            *_PICTURES_ON_GATE_AND_OCTAGON,
            *_PICTURES_IN_BINS_AND_ON_TORPEDO_BOARD,
            *_PICTURES_ON_OBJECTS,
            *_PICTURES_IN_BASKETS,
        ),
        CORNERS,
    ),
}
LABELS = tuple(KEYPOINTS)


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: np.ndarray  # [px] x1, y1, x2, y2
    keypoints: np.ndarray | None = None  # (K, 3): x, y [px] and score, in KEYPOINTS[label]'s order


@dataclass(frozen=True)
class View:
    camera: str
    stamp: float  # [s]
    rotation: np.ndarray  # from the camera's optical frame (x right, y down, z ahead) to odom
    position: np.ndarray  # [m], the camera's in odom
    matrix: np.ndarray
    distortion: np.ndarray
    size: tuple[int, int]  # width, height

    @property
    def is_finite(self) -> bool:
        numbers = (self.rotation, self.position, self.matrix, self.distortion, self.stamp)
        return all(np.isfinite(n).all() for n in numbers)

    @property
    def heading(self) -> float:
        """[rad] the yaw of what is ahead in a front image, or up in a down one."""
        ahead = self.rotation @ ((0, 0, 1) if self.camera == "front" else (0, -1, 0))
        return math.atan2(ahead[1], ahead[0])

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """``(N, 2)`` as x and y in the camera's axes, one metre ahead."""
        return cv2.undistortPoints(pixels[:, None], self.matrix, self.distortion)[:, 0]

    def pixels(self, points: np.ndarray) -> np.ndarray:
        """Of ``points`` ``(N, 3)`` in the camera's axes."""
        still = np.zeros(3)
        return cv2.projectPoints(points, still, still, self.matrix, self.distortion)[0][:, 0]
