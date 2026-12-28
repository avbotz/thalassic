"""Which detections are which things: by the expected boxes, or from scratch."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from sub_vision.frame import BOX_AXES, MAX_SIGMAS, SHIFT_SIGMA_PX, Features, Found, Frame
from sub_vision.pose import Camera, solve

if TYPE_CHECKING:
    from sub_vision.kind import Kind

MAX_MISFIT = MAX_SIGMAS**2  # [chi²]
MAX_RIVALS = 6
# [chi²] on average, each thing by its worst edge
WORST_OF_TWO = 4.0
WORST_OF_MORE = 6.0


@dataclass
class Boxes:
    edges: np.ndarray  # (M, 4) x1, y1, x2, y2 as rays
    variance: np.ndarray  # (M, 4) of the edges [px²]
    points: np.ndarray  # (M, 4, 3) of the outlines, at the edges
    are_ahead: np.ndarray  # (M,)

    @classmethod
    def expected(cls, states, covariances, outlines, camera: Camera) -> Boxes:
        """``outlines`` ``(M, P, 3)`` on props at ``states`` ``(M, 4)``."""
        c, s = np.cos(states[:, 3, None]), np.sin(states[:, 3, None])
        x, y, z = np.moveaxis(outlines, 2, 0)
        offset = np.stack([x * c - y * s, x * s + y * c, z], axis=2)
        seen = (offset + (states[:, None, :3] - camera.position)) @ camera.rotation
        depth = seen[..., 2]
        are_ahead = (depth > 0.1).all(axis=1)
        depth = np.where(are_ahead[:, None], depth, 1.0)
        rays = seen[..., :2] / depth[..., None]
        at = np.concatenate([rays.argmin(axis=1), rays.argmax(axis=1)], axis=1)
        row = np.arange(len(states))[:, None]
        edges = rays[row, at, BOX_AXES]
        offset, depth = offset[row, at], depth[row, at]
        jacobian = np.empty((*edges.shape, 4))
        jacobian[..., :3] = camera.rotation.T[BOX_AXES] - edges[..., None] * camera.rotation[:, 2]
        jacobian[..., 3] = jacobian[..., 1] * offset[..., 0] - jacobian[..., 0] * offset[..., 1]
        jacobian *= (camera.focal / depth)[..., None]
        variance = np.einsum("mei,mij,mej->me", jacobian, covariances, jacobian)
        return cls(edges, variance, outlines[row, at], are_ahead)

    def _misfit(self, frame: Frame, among: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(N, M, 4)``: [chi²], and the variances [px²]."""
        total = (
            self.variance + np.minimum(frame.sigma[among], 1e4)[:, None] ** 2 + SHIFT_SIGMA_PX**2
        )
        off = (frame.edges[among][:, None] - self.edges) * frame.camera.focal
        return off**2 / total, total

    def capped_misfit(self, frame: Frame, among: np.ndarray, possible: np.ndarray) -> np.ndarray:
        """``(N, M)``: of each detection's worst edge [chi²]."""
        worst = self._misfit(frame, among)[0].max(axis=2)
        fits = self.are_ahead & possible
        return np.where(fits, np.minimum(worst, MAX_MISFIT), MAX_MISFIT)

    def pairs(
        self,
        frame: Frame,
        among: np.ndarray,
        possible: np.ndarray,
        against: float | np.ndarray = 0.0,
    ) -> list[tuple[int, int]]:
        if len(among) == 0 or not possible.any():
            return []
        off, total = self._misfit(frame, among)
        near = off.max(axis=2) < MAX_MISFIT
        cost = np.where(possible & near, (off + np.log(total)).sum(axis=2) + against, np.inf)
        pairs = []
        for flat in np.argsort(cost, axis=None)[: np.isfinite(cost).sum()]:
            i, m = np.unravel_index(flat, cost.shape)
            if np.isfinite(cost[i, m]):
                pairs.append((int(among[i]), int(m)))
                cost[i], cost[:, m] = np.inf, np.inf
        return pairs


@dataclass(frozen=True)
class _Assembled:
    state: np.ndarray  # [x, y, z, yaw]
    found: Found
    misfit: float  # [chi²]


class _Assembly:
    def __init__(self, kind: Kind, frame: Frame, among, features: Features, loose: float):
        self._kind, self._frame, self._among = kind, frame, among
        self._features, self._loose = features, loose
        self._around = np.diag([loose**2, loose**2, loose**2, 0.0])
        self._same_label = frame.codes[among][:, None] == features.codes

    def _boxes(self, states: list[np.ndarray], covariance: np.ndarray) -> Boxes:
        outlines = np.tile(self._features.outline, (len(states), 1, 1))
        each = np.repeat(states, len(self._features.things), axis=0)
        return Boxes.expected(each, covariance[None], outlines, self._frame.camera)

    def guesses(self, turns: tuple[float, ...]) -> list[np.ndarray]:
        frame, features = self._frame, self._features
        guesses = [
            self._kind.guess(frame, d, features.outline[k], frame.heading + turn)
            for d in self._among
            for k in np.flatnonzero(features.codes == frame.codes[d])
            for turn in turns
        ]
        return [guess for guess in guesses if guess is not None]

    def likeliest(self, guesses: list[np.ndarray]) -> list[np.ndarray]:
        possible = np.tile(self._same_label, len(guesses))
        misfit = self._boxes(guesses, self._around).capped_misfit(
            self._frame, self._among, possible
        )
        by_thing = misfit.reshape(len(self._among), -1, len(self._features.things))
        cost = by_thing.min(axis=2).sum(axis=0)
        bearings = np.array(guesses)[:, :3] - self._frame.camera.position
        distances = np.linalg.norm(bearings, axis=1)
        bearings /= distances[:, None]

        def is_elsewhere(i: int) -> np.ndarray:
            aside = np.linalg.norm(bearings - bearings[i], axis=1) * distances[i]
            return aside > 2.0 * self._loose

        chosen = [int(cost.argmin())]
        left = (cost < cost[chosen[0]] + MAX_MISFIT / 2.0) & is_elsewhere(chosen[0])
        while left.any():
            if len(chosen) > MAX_RIVALS:
                return []
            chosen.append(int(np.where(left, cost, np.inf).argmin()))
            left &= is_elsewhere(chosen[-1])
        return [guesses[i] for i in chosen]

    def exactly(self, state: np.ndarray) -> _Assembled | None:
        frame, covariance = self._frame, self._around
        found: Found = []
        for _ in range(3):
            boxes = self._boxes([state], covariance)
            before, possible = found, boxes.are_ahead & self._same_label
            pairs = boxes.pairs(frame, self._among, possible)
            if not pairs:
                return None
            found = [(d, self._features, k) for d, k in pairs]
            if found == before:
                break
            seen = self._kind.sighting(frame, state, found)
            fit = solve(seen.points, seen.axis, seen.rays, seen.sigma, frame.camera)
            if fit is None:
                return None
            state, covariance = fit.state, fit.covariance
        there = self._boxes([state], np.zeros((4, 4)))
        misfit = there.capped_misfit(frame, self._among, self._same_label)
        return _Assembled(state, found, float(misfit.min(axis=1).sum()))

    def fits_well(self, made: _Assembled) -> bool:
        """Fitting best there is not enough: two lamps on a wall do, too."""
        things = len(made.found)
        own = made.misfit - MAX_MISFIT * (len(self._among) - things)
        return things == 1 or own <= things * (WORST_OF_TWO if things == 2 else WORST_OF_MORE)


def assemble(
    kind: Kind,
    frame: Frame,
    among: np.ndarray,
    features: Features,
    loose: float,
    turns: tuple[float, ...] = (0.0,),
) -> tuple[np.ndarray, Found] | None:
    """None if it may be elsewhere. ``loose`` [m]: how far off a guess by one detection may be."""
    assembly = _Assembly(kind, frame, among, features, loose)
    if not (guesses := assembly.guesses(turns)) or not (places := assembly.likeliest(guesses)):
        return None
    first = assembly.exactly(places[0])
    if first is None or (len(places) > 1 and len(first.found) == 1):
        return None
    others = [assembly.exactly(place) for place in places[1:]]
    made = sorted((m for m in (first, *others) if m is not None), key=lambda m: m.misfit)
    best, *rivals = made
    elsewhere = (m.misfit for m in rivals if math.dist(m.state[:3], best.state[:3]) > loose)
    if min(elsewhere, default=math.inf) < best.misfit + MAX_MISFIT / 2.0:
        return None
    return (best.state, best.found) if assembly.fits_well(best) else None
