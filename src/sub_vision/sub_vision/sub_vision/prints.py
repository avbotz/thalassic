"""The game's printed pictures, in ``templates/``: upright, and cut where the print ends."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from ament_index_python.packages import get_package_share_directory


def load(name: str, side: int) -> np.ndarray:
    path = Path(get_package_share_directory("sub_vision")) / "templates" / f"{name}.png"
    picture = cv2.imread(str(path))
    if picture is None:
        raise ValueError(f"no picture {path}")
    return cv2.resize(picture, (side, side), interpolation=cv2.INTER_AREA)


def flatten(image: np.ndarray, corners: np.ndarray, side: int) -> np.ndarray:
    """``corners`` ``(4, 2)`` [px] are upper left first and clockwise."""
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * 2 * side
    transform = cv2.getPerspectiveTransform(np.float32(corners), square)
    # Twice as large and then reduced, for less noise
    large = cv2.warpPerspective(image, transform, (2 * side, 2 * side))
    return cv2.resize(large, (side, side), interpolation=cv2.INTER_AREA)


def likeness(image: np.ndarray, printed: np.ndarray) -> np.ndarray:
    return cv2.matchTemplate(image, printed, cv2.TM_CCOEFF_NORMED)
