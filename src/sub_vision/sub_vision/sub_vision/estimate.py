"""An iterated Kalman filter over ``[x, y, z, yaw]`` in odom."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sub_vision.frame import MAX_SIGMAS, SHIFT_SIGMA_PX, Frame, Sighting
from sub_vision.pose import HUBER, project, relative, rot_z, wrap

LASTING_SHARE = 0.8
JITTER_PX = 2.0
SETTLED = 0.02  # [m, rad]
MOST_LINEARIZATIONS = 8
FEW_COORDINATES = 8
MIN_FITTING_SHARE = 0.6
# How fast a detector's errors fade: with time [s], and as the view turns [rad]
SHARED_FADE = 60.0
OWN_FADE = 15.0
VIEW_FADE = 0.7
SHARED_OFFSETS = 4


@dataclass(frozen=True)
class LastingErrors:
    """The filter allows for these without estimating them (Schmidt-Kalman)."""

    # Sigma along each image axis: large across, as a width does not say how a prop is turned
    stretch: tuple[float, float] = (0.06, 0.015)
    own: int = 4
    parts: int = 0
    loose: float = 0.0  # [m]

    @property
    def first_part(self) -> int:
        return SHARED_OFFSETS + self.own

    @property
    def count(self) -> int:
        return self.first_part + self.parts

    def left_after(self, seconds: float, turned: float) -> np.ndarray:
        left = np.full(self.count, math.exp(-seconds / OWN_FADE - turned / VIEW_FADE))
        left[:SHARED_OFFSETS] = math.exp(-seconds / SHARED_FADE)
        left[self.first_part :] = 1.0
        return left


@dataclass(eq=False)
class Estimate:
    mean: np.ndarray  # [x, y, z, yaw]
    covariance: np.ndarray
    along: np.ndarray
    cost: float = 0.0  # -2 log likelihood

    def later(self, drifted: np.ndarray, left: np.ndarray) -> Estimate:
        return Estimate(self.mean, self.covariance + drifted, self.along * left, self.cost)

    def odds(self, best: Estimate) -> float:
        return 1.0 / (1.0 + math.exp(min(50.0, (self.cost - best.cost) / 2.0)))

    def rebase(self, origin: tuple[float, float, float]) -> None:
        turn = rot_z(-origin[2])
        self.mean = relative(self.mean, origin)
        self.covariance[:3] = turn @ self.covariance[:3]
        self.covariance[:, :3] = self.covariance[:, :3] @ turn.T
        self.along[:3] = turn @ self.along[:3]


@dataclass(frozen=True)
class Fitted:
    mean: np.ndarray
    covariance: np.ndarray
    along: np.ndarray
    surprise: float
    rms: float  # [px]
    scatter: float
    jacobian: np.ndarray
    residuals: np.ndarray
    variance: np.ndarray  # [px²]

    def alone(self) -> tuple[np.ndarray, np.ndarray]:
        weighted = self.jacobian / self.variance[:, None]
        covariance = np.linalg.inv(weighted.T @ self.jacobian + np.eye(4))
        return self.mean + covariance @ (weighted.T @ self.residuals), covariance


@dataclass(frozen=True, eq=False)
class _Step:
    at: np.ndarray
    loose: np.ndarray
    step: np.ndarray
    strain: float  # [chi²]
    misfit: float  # [chi²]
    looser: np.ndarray
    covariance: np.ndarray
    jacobian: np.ndarray
    residuals: np.ndarray
    unexpected: np.ndarray
    by_state: np.ndarray
    gain: np.ndarray
    noise: np.ndarray
    offsets: np.ndarray  # [px]


class Update:
    def __init__(self, old: Estimate, seen: Sighting, frame: Frame, errors: LastingErrors):
        self._old, self._seen, self._errors, self._camera = old, seen, errors, frame.camera
        n = len(seen.rays)
        self._rows = np.arange(n)
        self._across = frame.camera.rotation.T[seen.axis]
        self._per_axis = np.maximum(np.bincount(seen.axis, minlength=2), 1)
        self._stretch = np.take(errors.stretch, seen.axis) * frame.camera.focal
        self._variance = seen.sigma**2
        self._known = np.linalg.inv(old.covariance)
        self._offsets = np.zeros((n, old.along.shape[1]))
        self._offsets[self._rows, seen.axis] = SHIFT_SIGMA_PX
        self._offsets[self._rows, SHARED_OFFSETS + seen.offsets] = LASTING_SHARE * seen.sigma
        jitter = JITTER_PX**2 + frame.jitter**2
        self._together = (seen.axis[:, None] == seen.axis) * jitter
        self._on_parts = np.flatnonzero(seen.parts >= 0)
        self._part = errors.first_part + seen.parts[self._on_parts]

    def run(self, start: np.ndarray, scatter: float) -> Fitted | None:
        n, old = len(self._rows), self._old
        turn = wrap(start[3] - old.mean[3])
        start = np.array([*start[:3], old.mean[3] + turn])
        first = self._linearized(start, np.ones(n))
        if first is None:
            return None
        most = scatter * (n + MAX_SIGMAS * math.sqrt(2.0 * n))
        if first.misfit > most and not self._mostly_fits(first, scatter):
            return None
        best, mean = self._settled(first)
        # From close by the first misfit is a poor guess: a pole a metre away went to one at three
        if (n <= FEW_COORDINATES and best.strain > most) or not np.isfinite(mean).all():
            return None
        mean[3] = math.remainder(mean[3], math.tau)
        errors, variance = self._left_over(best)
        larger = first.misfit / n
        if n >= FEW_COORDINATES:
            squared = np.minimum(errors**2 / self._variance, MAX_SIGMAS**2)
            larger = float(squared.sum()) / (n - len(mean))
        return Fitted(
            mean=mean,
            covariance=best.covariance,
            along=old.along - best.gain @ (best.jacobian @ old.along + best.offsets),
            surprise=best.misfit / scatter + self._log_spread(best),
            rms=math.sqrt(2.0 * float(errors @ errors) / n),
            scatter=larger,
            jacobian=best.jacobian,
            residuals=best.residuals,
            variance=variance,
        )

    def _linearized(self, at: np.ndarray, loose: np.ndarray) -> _Step | None:
        seen, focal, rows = self._seen, self._camera.focal, self._rows
        rays, jacobian, depth = project(at, seen.points, self._across, self._camera)
        if not depth.min() > 0.0:
            return None
        jacobian *= focal
        residuals = focal * (seen.rays - rays)
        offsets = self._offsets_at(at, rays, jacobian)
        both = self._old.along @ offsets.T
        said = self._known @ both
        noise = offsets @ offsets.T - both.T @ said + self._together
        noise[rows, rows] += self._variance * (loose - LASTING_SHARE**2)
        away = at - self._old.mean
        terms = np.empty((len(rows), 5))
        terms[:, 0], terms[:, 1:] = residuals - away @ said, jacobian + said.T
        solved = np.linalg.solve(noise, terms)
        weighted, pulled = solved[:, 1:], self._known @ away
        covariance = np.linalg.inv(self._known + terms[:, 1:].T @ weighted)
        gradient = weighted.T @ terms[:, 0] - pulled
        step = covariance @ gradient
        misfit = float(away @ pulled + terms[:, 0] @ solved[:, 0])
        # Huber: a point still far off afterwards gets the variance that explains it
        left = np.abs(solved[:, 0] - weighted @ step) * np.sqrt(self._variance) * loose
        covariance = (covariance + covariance.T) / 2.0
        return _Step(
            at=at,
            loose=loose,
            step=step,
            strain=misfit + HUBER**2 * float((loose - 1.0).sum()),
            misfit=misfit - float(gradient @ step),
            looser=np.maximum(1.0, left / HUBER),
            covariance=covariance,
            jacobian=jacobian,
            residuals=residuals,
            unexpected=terms[:, 0],
            by_state=terms[:, 1:],
            gain=covariance @ weighted.T,
            noise=noise,
            offsets=offsets,
        )

    def _offsets_at(self, at: np.ndarray, rays: np.ndarray, jacobian: np.ndarray) -> np.ndarray:
        axis, offsets = self._seen.axis, self._offsets.copy()
        # By the expected rays: the measured ones' noise would pull the distance
        middle = np.bincount(axis, rays, 2) / self._per_axis
        offsets[self._rows, 2 + axis] = self._stretch * (rays - middle[axis])
        if len(hung := self._on_parts):
            c, s = math.cos(at[3]), math.sin(at[3])
            aside_on_the_prop = c * jacobian[hung, 1] - s * jacobian[hung, 0]
            offsets[hung, self._part] = self._errors.loose * aside_on_the_prop
        return offsets

    def _mostly_fits(self, first: _Step, scatter: float) -> bool:
        by_state = first.by_state
        innovation = first.unexpected + by_state @ (first.at - self._old.mean)
        spread = np.einsum("ij,jk,ik->i", by_state, self._old.covariance, by_state)
        largest = MAX_SIGMAS**2 * scatter * (spread + np.diag(first.noise))
        return (
            len(self._rows) > FEW_COORDINATES
            and np.mean(innovation**2 < largest) >= MIN_FITTING_SHARE
        )

    def _settled(self, first: _Step) -> tuple[_Step, np.ndarray]:
        """From a flat prop that faces the camera a full step may end anywhere."""
        best, step = first, first.step
        for _ in range(MOST_LINEARIZATIONS):
            small = np.abs(step).max() < SETTLED
            if small and (step is not best.step or np.abs(best.looser - best.loose).max() < 0.3):
                break
            there = self._linearized(best.at + step, best.looser)
            if there is None or not there.strain <= best.strain:
                step = step / 4.0
            else:
                best, step = there, there.step
        return best, best.at + step if np.abs(step).max() < SETTLED else best.at.copy()

    def _left_over(self, best: _Step) -> tuple[np.ndarray, np.ndarray]:
        errors, variance = best.residuals.copy(), self._variance * best.loose
        for part in set(self._part.tolist()):
            on = self._on_parts[self._part == part]
            aside = best.offsets[on, part]
            errors[on] -= aside * float(aside @ errors[on]) / max(1e-9, float(aside @ aside))
            variance[on] += aside**2
        return errors, variance

    def _log_spread(self, best: _Step) -> float:
        noise, before, after = (
            np.linalg.slogdet(m)[1] for m in (best.noise, self._old.covariance, best.covariance)
        )
        return float(noise + before - after)
