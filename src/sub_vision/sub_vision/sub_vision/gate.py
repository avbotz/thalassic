"""The gate: its pose from gate_pose's keypoints, and which role's images hang on each side."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sub_vision import pose

NAME = "gate"
MODEL = "gate_pose.onnx"

# The simulator's gate (gate.obj), in gate_pose's keypoint order. Gate frame: x through the gate, y
# left, z up, origin at the middle of the top bar. The panels' corners are UL, UR, LR, LL seen
# from the front.
KEYPOINTS = np.array(
    [
        (0.0, 1.475, 0.025),
        (0.0, -1.475, 0.025),
        (0.0, -1.47, -1.542),
        (0.0, 1.47, -1.542),
        (0.0, 0.8733, -0.006),
        (0.0, 0.5622, -0.006),
        (0.0, 0.5622, -0.317),
        (0.0, 0.8733, -0.317),
        (0.0, -0.7143, -0.006),
        (0.0, -1.0248, -0.006),
        (0.0, -1.0248, -0.317),
        (0.0, -0.7143, -0.317),
    ]
)
LEFT_PANEL, RIGHT_PANEL = slice(4, 8), slice(8, 12)
ROLES = ("SURVEY", "SEARCH")

MIN_KEYPOINT_SCORE = 0.5
# Keypoints this close to the image's edge may be off it
EDGE_PX = 2.0
# Keypoint noise; one-sided views have biases this does not cover, so they only place the gate
SIGMA_PX = 10.0
MAX_RMS_PX = 25.0
MIN_PANEL_PX = 16
_TEMPLATE_PX = 32


@dataclass(frozen=True)
class Measurement:
    """``fit.state`` is ``[x, y, z, yaw]`` in odom; yaw is only measured with both sides of the
    gate in view. ``role_vote`` > 0 is evidence of SURVEY on the left."""

    fit: pose.Fit
    yaw_measured: bool
    role_vote: float


def _normalized(image: np.ndarray) -> np.ndarray:
    image = cv2.resize(image, (_TEMPLATE_PX, _TEMPLATE_PX), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) - image.mean(axis=(0, 1))
    return image / (image.std() + 1e-6)


class Gate:
    def __init__(self, templates: Path):
        self._templates = {
            role: _normalized(cv2.imread(str(templates / f"gate_{role.lower()}.png")))
            for role in ROLES
        }

    def visible(self, keypoints: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
        width, height = image_size
        x, y, score = keypoints.T
        return (
            (score >= MIN_KEYPOINT_SCORE)
            & (x > EDGE_PX)
            & (x < width - EDGE_PX)
            & (y > EDGE_PX)
            & (y < height - EDGE_PX)
        )

    def measure(
        self,
        keypoints: np.ndarray,
        rays: np.ndarray,
        visible: np.ndarray,
        camera: pose.Camera,
        image: np.ndarray,
        yaw: float | None,
    ) -> Measurement | None:
        """``rays`` are the keypoints undistorted and normalized. ``yaw`` is the tracked gate's,
        for views of one side; None if there is no gate yet."""
        sides = KEYPOINTS[visible, 1]
        yaw_measured = (sides > 0.3).sum() >= 2 and (sides < -0.3).sum() >= 2
        if not yaw_measured and yaw is None:
            return None
        fit = pose.fit(
            KEYPOINTS[visible], rays[visible], camera, SIGMA_PX, None if yaw_measured else yaw
        )
        if fit is None or fit.rms_px > MAX_RMS_PX:
            return None
        return Measurement(fit, yaw_measured, self._role_vote(keypoints, visible, image))

    def _role_vote(self, keypoints: np.ndarray, visible: np.ndarray, image: np.ndarray) -> float:
        vote = 0.0
        for panel, sign in ((LEFT_PANEL, 1.0), (RIGHT_PANEL, -1.0)):
            corners = np.ascontiguousarray(keypoints[panel, :2], dtype=np.float32)
            if not visible[panel].all() or np.ptp(corners[:, 0]) < MIN_PANEL_PX:
                continue
            square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * _TEMPLATE_PX
            warped = cv2.warpPerspective(
                image, cv2.getPerspectiveTransform(corners, square), (_TEMPLATE_PX, _TEMPLATE_PX)
            )
            panel_image = _normalized(warped)
            survey, search = (float((panel_image * self._templates[r]).mean()) for r in ROLES)
            vote += sign * (survey - search)
        return vote
