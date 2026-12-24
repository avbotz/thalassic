"""Where a prop is, from points on it found in an image. Props stand upright and the IMU levels the
camera, so only the prop's position and yaw in odom are unknown."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Residuals beyond this many sigma pull no harder than one there (Huber): about 6 px on a keypoint
HUBER = 1.5
# A second yaw whose cost is this near the best one's cannot be told from it (chi², 1 degree of
# freedom, 99%)
AMBIGUOUS = 6.6
_YAWS = np.radians(np.arange(-180.0, 180.0, 5.0))
_YAW_BASIS = np.column_stack([np.ones(len(_YAWS)), np.cos(_YAWS), np.sin(_YAWS)])


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(angle):
    return np.remainder(angle + np.pi, 2.0 * np.pi) - np.pi


def apart(a, b) -> float:
    """Between two places, whatever their heights [m]."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def spread(covariance: np.ndarray) -> float:
    """The largest sigma of a place across the water [m], which missions go by."""
    return math.sqrt(float(np.linalg.eigvalsh(covariance[:2, :2])[-1]))


def relative(pose: np.ndarray, origin) -> np.ndarray:
    """``pose`` ``[x, y, z, yaw]`` in a level frame that is at ``origin`` ``(x, y, yaw)``."""
    x, y, yaw = origin
    return np.array([*(rot_z(-yaw) @ (pose[:3] - (x, y, 0.0))), wrap(pose[3] - yaw)])


@dataclass(frozen=True)
class Camera:
    """The camera's pose in odom when the image was taken, and its focal length [px]."""

    rotation: np.ndarray
    position: np.ndarray
    focal: float


@dataclass(frozen=True)
class Fit:
    """``state`` is ``[x, y, z, yaw]`` of the prop in odom; ``covariance`` is over the fitted part
    of it: all four, or ``[x, y, z]`` with yaw held. ``other`` is a second state that explains the
    points about as well: a flat thing seen from afar may be turned either way."""

    state: np.ndarray
    covariance: np.ndarray
    rms_px: float
    other: np.ndarray | None = None


def project(
    state: np.ndarray, points: np.ndarray, across: np.ndarray, camera: Camera
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the prop's ``points`` ``(N, 3)`` are along ``across`` ``(N, 3)``, the image axis in
    odom that each is measured on: as normalized rays, with their Jacobian by ``state`` ``(N, 4)``
    and the points' depths."""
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


def _seeds(points, rays, across, weights, camera: Camera, yaw: float | None) -> list[np.ndarray]:
    """In closed form: for a given yaw, putting the points on their rays is linear in the position,
    and what is left over is linear in the yaw's cosine and sine, so its cost over all yaws takes
    one small matrix."""
    a = (across - rays[:, None] * camera.rotation[:, 2]) * weights[:, None]
    b = np.empty((len(points), 3))
    b[:, 0] = a[:, 2] * points[:, 2]
    b[:, 1] = a[:, 0] * points[:, 0] + a[:, 1] * points[:, 1]
    b[:, 2] = a[:, 1] * points[:, 0] - a[:, 0] * points[:, 1]
    solution = np.linalg.solve(a.T @ a, a.T @ b)
    if yaw is None:
        left_over = b - a @ solution
        cost = np.einsum("ij,ij->i", _YAW_BASIS @ (left_over.T @ left_over), _YAW_BASIS)
        yaws = _YAWS[(cost < np.roll(cost, 1)) & (cost <= np.roll(cost, -1))]
    else:
        yaws = [yaw]
    return [
        np.array([*(camera.position - solution @ (1.0, math.cos(psi), math.sin(psi))), psi])
        for psi in yaws
    ]


def _refine(state, points, rays, across, weights, camera: Camera, free: int):
    """Levenberg-Marquardt with Huber weights over the first ``free`` entries of ``state``. Returns
    the state, the cost, the normal matrix and the residuals [sigma]; None when a point falls behind
    the camera."""

    def evaluate(at):
        ray, jacobian, depth = project(at, points, across, camera)
        residuals = (rays - ray) * weights
        size = np.abs(residuals)
        cost = np.where(size < HUBER, size**2, 2.0 * HUBER * size - HUBER**2).sum()
        return (
            cost if (depth > 0.0).all() else np.inf,
            residuals,
            jacobian[:, :free] * weights[:, None],
        )

    damping = 1e-3
    cost, residuals, jacobian = evaluate(state)
    if not np.isfinite(cost):
        return None
    for _ in range(20):
        weighted = jacobian * np.minimum(1.0, HUBER / np.maximum(np.abs(residuals), 1e-9))[:, None]
        normal = weighted.T @ jacobian
        damped = normal + np.diag(damping * np.diag(normal))
        step = np.linalg.solve(damped, weighted.T @ residuals)
        trial = state.copy()
        trial[:free] += step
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
    points: np.ndarray,
    rays: np.ndarray,
    camera: Camera,
    sigma_px: float | np.ndarray,
    yaw: float | None = None,
) -> Fit | None:
    """The prop pose that best reprojects ``points`` (``(N, 3)`` in the prop frame) onto ``rays``
    (``(N, 2)``, undistorted and normalized). ``sigma_px`` broadcasts to ``rays``. ``yaw`` holds the
    prop's yaw.

    None if the points do not fix the pose, or every solution puts one behind the camera."""
    sigma = np.broadcast_to(np.asarray(sigma_px, dtype=float), rays.shape)
    axis = np.tile([0, 1], len(points))
    return solve(np.repeat(points, 2, axis=0), axis, rays.ravel(), sigma.ravel(), camera, yaw)


def solve(
    points: np.ndarray,
    axis: np.ndarray,
    rays: np.ndarray,
    sigma: np.ndarray,
    camera: Camera,
    yaw: float | None = None,
) -> Fit | None:
    """As :func:`fit`, from single image coordinates: ``rays[i]`` is ``points[i]``'s on ``axis[i]``
    (0: x, 1: y). A few wrong ones do not throw it."""
    free = 4 if yaw is None else 3
    if len(points) < free or not np.isfinite(rays).all():
        return None
    weights = camera.focal / sigma
    across = camera.rotation.T[axis]
    try:
        fits = [
            _refine(seed, points, rays, across, weights, camera, free)
            for seed in _seeds(points, rays, across, weights, camera, yaw)
        ]
        fits = sorted((f for f in fits if f is not None), key=lambda f: f[1])
        if not fits:
            return None
        state, cost, normal, residuals = fits[0]
        covariance = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(state).all() or not (np.diag(covariance) > 0.0).all():
        return None
    state[3] = wrap(state[3])
    pixels = residuals * camera.focal / weights
    other = next((s for s, c, *_ in fits[1:] if c - cost < AMBIGUOUS), None)
    return Fit(state, covariance, float(np.sqrt(2.0 * np.mean(pixels**2))), other)
