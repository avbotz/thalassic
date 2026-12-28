"""Props' ``[x, y, z, yaw]`` in odom: they stand upright, and the IMU levels the camera."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

HUBER = 1.5  # [sigma], beyond which a residual pulls no harder: 6 px on a keypoint
MOST_STEPS = 20
_YAWS = np.radians(np.arange(-180.0, 180.0, 5.0))
_YAW_BASIS = np.column_stack([np.ones(len(_YAWS)), np.cos(_YAWS), np.sin(_YAWS)])


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(angle):
    return np.remainder(angle + np.pi, 2.0 * np.pi) - np.pi


def mean_angle(angles) -> float:
    return math.atan2(np.sin(angles).sum(), np.cos(angles).sum())


def apart(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def spread(covariance: np.ndarray) -> float:
    return math.sqrt(np.linalg.eigvalsh(covariance[:2, :2])[-1])


def turn_covariance(covariance: np.ndarray, yaw: float) -> np.ndarray:
    """Of ``[x, y, z, yaw]``, turned by ``yaw`` with all around it."""
    rotation = np.eye(4)
    rotation[:3, :3] = rot_z(yaw)
    return rotation @ covariance @ rotation.T


def at_arm(covariance: np.ndarray, x: float, y: float) -> np.ndarray:
    lever = np.eye(4)
    lever[0, 3], lever[1, 3] = -y, x
    return lever @ covariance @ lever.T


def x_y_yaw(pose: np.ndarray) -> tuple[float, float, float]:
    x, y, _, yaw = pose.tolist()
    return x, y, yaw


def in_frame(origin, place) -> tuple[float, float]:
    """x and y of ``place`` in the frame at ``origin`` ``(x, y, yaw)``."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    x, y = float(place[0] - origin[0]), float(place[1] - origin[1])
    return c * x + s * y, c * y - s * x


def relative(pose: np.ndarray, origin) -> np.ndarray:
    """``[x, y, z, yaw]`` in the level frame at ``origin`` ``(x, y, yaw)``."""
    x, y, yaw = origin
    return np.array([*(rot_z(-yaw) @ (pose[:3] - (x, y, 0.0))), wrap(pose[3] - yaw)])


@dataclass(frozen=True)
class Camera:
    """In odom, when the image was taken; ``focal`` is in pixels."""

    rotation: np.ndarray
    position: np.ndarray
    focal: float


@dataclass(frozen=True)
class Fit:
    state: np.ndarray  # [x, y, z, yaw] of the prop in odom
    covariance: np.ndarray
    rms_px: float


def project(
    state: np.ndarray, points: np.ndarray, across: np.ndarray, camera: Camera
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``points`` ``(N, 3)`` as normalized rays on ``across`` ``(N, 3)``, their Jacobian by
    ``state`` ``(N, 4)``, and their depths.
    """
    c, s = math.cos(state[3]), math.sin(state[3])
    offset = points @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    from_camera = offset + (state[:3] - camera.position)
    ahead = camera.rotation[:, 2]
    depth = from_camera @ ahead
    ray = np.einsum("ij,ij->i", from_camera, across) / depth
    jacobian = np.empty((len(points), 4))
    jacobian[:, :3] = (across - ray[:, None] * ahead) / depth[:, None]
    jacobian[:, 3] = jacobian[:, 1] * offset[:, 0] - jacobian[:, 0] * offset[:, 1]
    return ray, jacobian, depth


def _seeds(points, rays, across, weights, camera: Camera) -> list[np.ndarray]:
    """For a given yaw the position is linear, and the rest is linear in its cosine and sine."""
    a = (across - rays[:, None] * camera.rotation[:, 2]) * weights[:, None]
    b = np.empty((len(points), 3))
    b[:, 0] = a[:, 2] * points[:, 2]
    b[:, 1] = a[:, 0] * points[:, 0] + a[:, 1] * points[:, 1]
    b[:, 2] = a[:, 1] * points[:, 0] - a[:, 0] * points[:, 1]
    solution = np.linalg.solve(a.T @ a, a.T @ b)
    left_over = b - a @ solution
    cost = np.einsum("ij,ij->i", _YAW_BASIS @ (left_over.T @ left_over), _YAW_BASIS)
    yaws = _YAWS[(cost < np.roll(cost, 1)) & (cost <= np.roll(cost, -1))]
    return [
        np.array([*(camera.position - solution @ (1.0, math.cos(psi), math.sin(psi))), psi])
        for psi in yaws
    ]


def _refine(state, points, rays, across, weights, camera: Camera):
    """Levenberg-Marquardt with Huber weights, residuals in sigmas; None if a point is behind."""

    def evaluate(at):
        ray, jacobian, depth = project(at, points, across, camera)
        residuals = (rays - ray) * weights
        size = np.abs(residuals)
        cost = np.where(size < HUBER, size**2, 2.0 * HUBER * size - HUBER**2).sum()
        return cost if (depth > 0.0).all() else np.inf, residuals, jacobian * weights[:, None]

    damping = 1e-3
    cost, residuals, jacobian = evaluate(state)
    if not np.isfinite(cost):
        return None
    for _ in range(MOST_STEPS):
        weighted = jacobian * np.minimum(1.0, HUBER / np.maximum(np.abs(residuals), 1e-9))[:, None]
        normal = weighted.T @ jacobian
        damped = normal + np.diag(damping * np.diag(normal))
        step = np.linalg.solve(damped, weighted.T @ residuals)
        trial = state + step
        new = evaluate(trial)
        if new[0] < cost:
            (cost, residuals, jacobian), state, damping = new, trial, damping * 0.1
            if np.abs(step).max() < 1e-5:
                break
        elif damping > 1e3:
            break
        else:
            damping *= 10.0
    return state, cost, normal, residuals


def fit(
    points: np.ndarray, rays: np.ndarray, camera: Camera, sigma_px: float | np.ndarray
) -> Fit | None:
    """From ``points`` ``(N, 3)`` in the prop's frame and their undistorted, normalized ``rays``
    ``(N, 2)``.
    """
    sigma = np.broadcast_to(np.asarray(sigma_px, dtype=float), rays.shape)
    axis = np.tile([0, 1], len(points))
    return solve(np.repeat(points, 2, axis=0), axis, rays.ravel(), sigma.ravel(), camera)


def solve(
    points: np.ndarray, axis: np.ndarray, rays: np.ndarray, sigma: np.ndarray, camera: Camera
) -> Fit | None:
    """As :func:`fit`: ``rays[i]`` is ``points[i]``'s on image axis ``axis[i]`` (0: x, 1: y)."""
    if len(points) < 4 or not np.isfinite(rays).all():
        return None
    weights = camera.focal / sigma
    across = camera.rotation.T[axis]
    try:
        fits = [
            _refine(seed, points, rays, across, weights, camera)
            for seed in _seeds(points, rays, across, weights, camera)
        ]
        fits = [f for f in fits if f is not None]
        if not fits:
            return None
        state, _, normal, residuals = min(fits, key=lambda f: f[1])
        covariance = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(state).all() or not (np.diag(covariance) > 0.0).all():
        return None
    state[3] = wrap(state[3])
    pixels = residuals * camera.focal / weights
    return Fit(state, covariance, float(np.sqrt(2.0 * np.mean(pixels**2))))
