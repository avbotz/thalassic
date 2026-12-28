from __future__ import annotations

from typing import NamedTuple

import numpy as np

# Boxes in base_link [m], x, y and z from and to: the frame, and the tube on top
HULL = (
    ((-0.46, 0.49), (-0.36, 0.36), (-0.21, 0.13)),
    ((-0.34, 0.34), (-0.15, 0.15), (0.13, 0.38)),
)
CORNERS = np.array([[x, y, z, 1.0] for xs, ys, zs in HULL for x in xs for y in ys for z in zs]).T
EDGES = np.array(
    [
        (box + i, box + i + bit)
        for box in (0, 8)
        for bit in (1, 2, 4)
        for i in range(8)
        if not i & bit
    ]
).T


def section(pose: np.ndarray) -> np.ndarray | None:
    """Rows of y, z where the hull's edges go through the plane x = 0."""
    corners = pose @ CORNERS
    a, b = corners[:3, EDGES[0]], corners[:3, EDGES[1]]
    through = (a[0] < 0) != (b[0] < 0)
    if not through.any():
        return None
    a, b = a[:, through], b[:, through]
    return (a + (b - a) * a[0] / (a[0] - b[0]))[1:].T


class Crossing(NamedTuple):
    way: int  # 1 along x, -1 against it
    y: float  # [m]
    z: float
    lowest: float  # [m]
    highest: float


class Passage:
    """Through x = 0 once all of the hull is: being shaken back and forth is not."""

    def __init__(self):
        self._side = 0
        self._crossing: tuple[float, ...] | None = None

    def __call__(self, before: np.ndarray, now: np.ndarray) -> Crossing | None:
        corners = now @ CORNERS
        a, b = before[:3, 3], now[:3, 3]
        if (a[0] < 0) != (b[0] < 0):
            _, y, z = a + (b - a) * a[0] / (a[0] - b[0])
            self._crossing = y, z, corners[2].min(), corners[2].max()
        side = int(corners[0].min() > 0) - int(corners[0].max() < 0)
        if not side:
            return None
        came, self._side = self._side, side
        crossing, self._crossing = self._crossing, None
        return Crossing(side, *crossing) if came == -side and crossing else None
