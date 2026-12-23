"""What a detector reports, whether a neural network or the simulator, and the view it was seen in. No ROS here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A square picture's or a sheet's corners, as it is meant to be looked at
CORNERS = ("upper_left", "upper_right", "lower_right", "lower_left")

# Everything a detector may find, with the order of its keypoints where a model gives them. A box is around the thing itself:
# for a picture, its printed art (not the white square it is on); for an opening, the ring around it.
KEYPOINTS: dict[str, tuple[str, ...]] = {
    "gate": (
        *CORNERS,
        *(f"left_panel_{c}" for c in CORNERS),
        *(f"right_panel_{c}" for c in CORNERS),
    ),
    # The marker's corners, the end towards the next task unknown: either way round
    "path": CORNERS,
    "red_pole": ("top", "bottom"),
    "white_pole": ("top", "bottom"),
    "torpedo_board": CORNERS,
    "opening": (),
    "table": CORNERS,
    "crate": CORNERS,  # the rim
    # Pictures: the corners of the square they are printed on
    **dict.fromkeys(
        (
            *(
                "compass",
                "hammer_and_wrench",
                "buoy",
                "sos",
            ),  # on the gate's panels and in the octagon
            *("fire", "blood", "fire_truck", "ambulance"),  # in the bins and on the torpedo board
            *("nut_bolt", "plug", "pill", "bandage"),  # on the octagon's objects
            *("warning", "helmet"),  # in the baskets
        ),
        CORNERS,
    ),
}
LABELS = tuple(KEYPOINTS)


@dataclass(frozen=True)
class Detection:
    """In image pixels: ``box`` is ``[x1, y1, x2, y2]`` and ``keypoints``, if the model gives them, ``(K, 3)`` rows of
    ``[x, y, score]`` in ``KEYPOINTS[label]``'s order."""

    label: str
    score: float
    box: np.ndarray
    keypoints: np.ndarray | None = None


@dataclass(frozen=True)
class View:
    """Where and how a frame was taken. ``rotation`` takes the camera's optical frame (x right, y down, z ahead) to odom and
    ``position`` is the camera's, there; ``size`` is width, height."""

    camera: str  # front or down
    stamp: float  # [s]
    rotation: np.ndarray
    position: np.ndarray
    matrix: np.ndarray
    distortion: np.ndarray
    size: tuple[int, int]
