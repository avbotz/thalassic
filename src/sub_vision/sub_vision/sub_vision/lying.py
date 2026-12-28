"""What lies flat and is mostly seen from above."""

from __future__ import annotations

import math

import numpy as np

from sub_vision.frame import Frame
from sub_vision.matching import Boxes
from sub_vision.pose import rot_z
from sub_vision.tracker import PropTracker

# [m] of the props' feet above the floor, up to a pipe's thickness; and its sigma
FEET = 0.03
FEET_SIGMA = 0.04
MAX_SIZE_RATIO = 3.0


class Lying(PropTracker):
    """Its height is known better than its size in the image: it is where its ray meets that."""

    stands_on_floor = True
    above_feet = 0.0  # [m]
    above_feet_sigma = 0.0

    def rests(self, frame: Frame) -> tuple[float, float]:
        height = frame.floor + FEET + self.above_feet
        return height, math.hypot(FEET_SIGMA, self.above_feet_sigma)

    def guess(
        self, frame: Frame, d: int, outline: np.ndarray, yaw: float | None = None
    ) -> np.ndarray | None:
        yaw = frame.heading if yaw is None else yaw
        middle = rot_z(yaw) @ ((outline.max(axis=0) + outline.min(axis=0)) / 2.0)
        is_whole, edges = np.isfinite(frame.sigma[d]), frame.edges[d]
        # Of a box from the side only the upper edge may tell
        is_low_only = is_whole[:2] & ~is_whole[2:]
        ray = np.where(is_low_only, edges[:2], (edges[:2] + edges[2:]) / 2.0)
        at = self.meets(frame, ray, self.rests(frame)[0] + middle[2])
        if at is None:
            return None
        state = np.array([*(at - middle), yaw])
        box = Boxes.expected(state[None], np.zeros((1, 4, 4)), outline[None], frame.camera)
        return state if self.are_as_large(box.edges, frame, np.array([d])).all() else None

    def are_as_large(self, edges: np.ndarray, frame: Frame, among: np.ndarray) -> np.ndarray:
        found, is_whole = frame.edges[among], np.isfinite(frame.sigma[among]).all(axis=1)
        # The diagonals, as its turn is unknown
        size, expected = (np.hypot(*(e[:, 2:] - e[:, :2]).T) for e in (found, edges))
        is_small = is_whole[:, None] & (size[:, None] * MAX_SIZE_RATIO < expected)
        return ~is_small & (size[:, None] < MAX_SIZE_RATIO * expected)

    @staticmethod
    def meets(frame: Frame, ray: np.ndarray, z: float) -> np.ndarray | None:
        direction = frame.camera.rotation @ (*ray, 1.0)
        down = z - frame.camera.position[2]
        if down > -0.1 or direction[2] > -0.05:
            return None
        return frame.camera.position + direction * down / direction[2]
