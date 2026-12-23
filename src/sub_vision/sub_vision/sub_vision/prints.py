"""What is printed on the props, to compare with an image: in ``templates/``, upright and cut where
the print ends, ``gate_<role>.png`` for the gate's panels and ``torpedo_board_<layout>.png`` for the
torpedo board's sheets. A new game needs its own."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load(path: Path) -> np.ndarray:
    picture = cv2.imread(str(path))
    if picture is None:
        raise ValueError(f"no picture {path}")
    return picture


def flatten(image: np.ndarray, corners: np.ndarray, side: int) -> np.ndarray:
    """What is between four ``corners`` ``(4, 2)`` in the image [px], upper left first and
    clockwise, as a square picture."""
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * 2 * side
    transform = cv2.getPerspectiveTransform(np.float32(corners), square)
    # Taken twice as large and then reduced, for less noise
    large = cv2.warpPerspective(image, transform, (2 * side, 2 * side))
    return cv2.resize(large, (side, side), interpolation=cv2.INTER_AREA)
