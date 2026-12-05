"""Pose of an upright, planar prop from its keypoints. The IMU levels the camera, so only the prop's
yaw and position in odom are unknown."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Prop frame to plane coordinates for IPPE: the prop's x = 0 plane is the plane's z = 0
_PLANE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(angle):
    return np.remainder(angle + np.pi, 2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class Camera:
    """The camera's pose in odom when the image was taken, and its focal length [px]."""

    rotation: np.ndarray
    position: np.ndarray
    focal: float


@dataclass(frozen=True)
class Fit:
    """``state`` is ``[x, y, z, yaw]`` of the prop in odom; ``covariance`` is over the fitted part
    of it: all four, or ``[x, y, z]`` with yaw held."""

    state: np.ndarray
    covariance: np.ndarray
    rms_px: float


def _residuals(state, points, rays, camera: Camera) -> np.ndarray:
    in_camera = (points @ rot_z(state[3]).T + state[:3] - camera.position) @ camera.rotation
    return camera.focal * (in_camera[:, :2] / in_camera[:, 2:] - rays).ravel()


def _refine(state, points, rays, camera: Camera, free: int) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt over the first ``free`` entries of ``state``; also the final Jacobian."""
    state = state.copy()
    damping = 1e-3
    residuals = _residuals(state, points, rays, camera)
    jacobian = np.empty((len(residuals), free))
    for _ in range(30):
        for i in range(free):
            step = np.zeros(4)
            step[i] = 1e-6
            jacobian[:, i] = (_residuals(state + step, points, rays, camera) - residuals) / 1e-6
        normal = jacobian.T @ jacobian
        step = np.zeros(4)
        step[:free] = np.linalg.solve(
            normal + damping * np.diag(np.diag(normal)), -jacobian.T @ residuals
        )
        trial = _residuals(state + step, points, rays, camera)
        if trial @ trial < residuals @ residuals:
            state, residuals, damping = state + step, trial, damping * 0.3
            if np.abs(step).max() < 1e-6:
                break
        else:
            damping *= 10.0
    return state, jacobian


def fit(
    points: np.ndarray,
    rays: np.ndarray,
    camera: Camera,
    sigma_px: float,
    yaw: float | None = None,
) -> Fit | None:
    """The prop pose that best reprojects ``points`` (``(N, 3)`` in the prop frame, all on its
    x = 0 plane, N >= 4) onto ``rays`` (undistorted, normalized). ``yaw`` holds the prop's yaw.

    None if every solution puts a point behind the camera.
    """
    if len(points) < 4:
        return None
    # IPPE's two solutions (a planar target's flip ambiguity) seed the fit
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        np.ascontiguousarray(points @ _PLANE), rays, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE
    )
    free = 4 if yaw is None else 3
    best = None
    for rvec, tvec in zip(rvecs, tvecs, strict=True):
        in_odom = camera.rotation @ cv2.Rodrigues(rvec)[0] @ _PLANE.T
        seed = np.r_[
            camera.rotation @ tvec[:, 0] + camera.position,
            np.arctan2(in_odom[1, 0], in_odom[0, 0]) if yaw is None else yaw,
        ]
        state, jacobian = _refine(seed, points, rays, camera, free)
        depth = ((points @ rot_z(state[3]).T + state[:3] - camera.position) @ camera.rotation)[:, 2]
        if (depth <= 0.0).any():
            continue
        residuals = _residuals(state, points, rays, camera)
        if best is None or residuals @ residuals < best[2] @ best[2]:
            best = (state, jacobian, residuals)
    if best is None:
        return None
    state, jacobian, residuals = best
    state[3] = wrap(state[3])
    try:
        covariance = sigma_px**2 * np.linalg.inv(jacobian.T @ jacobian)
    except np.linalg.LinAlgError:
        return None
    return Fit(state, covariance, float(np.sqrt(np.mean(residuals.reshape(-1, 2) ** 2) * 2.0)))
