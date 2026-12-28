"""Where all four crates are, by the pictures seen in some."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from sub_description.game import Crate
from sub_vision.drift import Moment
from sub_vision.lying import FEET, FEET_SIGMA
from sub_vision.pose import apart, at_arm, rot_z, wrap
from sub_vision.track import Track

CRATE_SIGMA = 0.03  # [m]
MAX_PICTURE_OFFSET = 0.10  # [m]
MAX_CRATE_OFFSET = 0.45  # [m]
MOST_PICTURES = 6  # those seen most: there are four, and false ones
DRIFT_BETWEEN_LOOKS = 0.25  # [m]
# [chi²] against a way to place them
MAX_MISREAD_COST = 8.0
MAX_LEFT_OUT_COST = 10.0
COINCIDENCE_COST = 6.0
CLEAR_LEAD = 9.0
CLEAR_PICTURE_LEAD = 6.0
MAX_MAP_YAW_COST = 2.0 * CLEAR_LEAD

YawAndSigma = tuple[float, float]


@dataclass(frozen=True)
class Placed:
    crate: Crate
    id: int
    pose: np.ndarray  # [x, y, z, yaw]: its rim's middle, the pipeline's yaw
    covariance: np.ndarray
    track: Track | None


@dataclass(frozen=True)
class _Way:
    against: float  # [chi²]
    tracks: tuple[Track, ...]
    crates: tuple[int, ...]


@dataclass(frozen=True)
class _Fit:
    misfit: float  # [chi²]
    misfit_level: float
    pose: np.ndarray  # [x, y, z, yaw] of its middle, at the feet
    covariance: np.ndarray
    tracks: dict[int, Track]


def _left_out(track: Track) -> float:
    return COINCIDENCE_COST + min(MAX_LEFT_OUT_COST, float(track.times_seen))


class Pipeline:
    """Two pictures can be placed several ways, which differ in height and yaw. Once one way is
    clear every picture has its role for good.
    """

    def __init__(self, crates: tuple[Crate, ...], numbers: Iterator[int]):
        self._crates, self._numbers = crates, numbers
        self._pictures = np.array([(*crate.at, crate.picture) for crate in crates])
        self._apart = [[apart(a.at, b.at) for b in crates] for a in crates]
        self._crate_of: dict[int, int] = {}
        self._places: np.ndarray | None = None
        self._ids: dict[int, int] = {}

    def place(
        self, tracks: list[Track], floor: float, now: Moment, yaw: YawAndSigma | None
    ) -> tuple[list[Placed], dict[int, str | None]]:
        """None while it is unclear which pictures these are."""
        tracks = sorted(tracks, key=lambda t: -t.times_seen)[:MOST_PICTURES]
        if not (fits := self._fits(tracks, floor + FEET, now, yaw)):
            return [], {}
        shown = self._shown(fits)
        best = min(fits, key=lambda f: f.misfit)
        accident = COINCIDENCE_COST if yaw is None else 0.0
        if best.misfit + CLEAR_LEAD > sum(map(_left_out, tracks)) - COINCIDENCE_COST - accident:
            return [], shown
        best = self._clear_one(best, [f for f in fits if f.misfit < best.misfit + CLEAR_LEAD])
        if best is None:
            return [], shown
        crate_of = {track.id: crate for crate, track in best.tracks.items()}
        if any(crate_of.get(number, crate) != crate for number, crate in self._crate_of.items()):
            self._ids.clear()
        self._crate_of, self._places = crate_of, self._places_by(best)
        pushed = self._pushed_aside(best, [t for t in tracks if t.id not in crate_of])
        seen = best.tracks | pushed
        for crate, track in seen.items():
            track.votes.settled, track.confirmed = self._crates[crate].art, True
        return self._placed(best, seen, now), shown

    def rebase(self, origin: tuple[float, float, float]) -> None:
        """``origin`` is the new odom's (x, y, yaw) in this one."""
        if self._places is not None:
            self._places = (self._places - (*origin[:2], 0.0)) @ rot_z(origin[2])

    def _shown(self, fits: list[_Fit]) -> dict[int, str | None]:
        shown: dict[int, str | None] = {}
        most = min(f.misfit_level for f in fits) + CLEAR_PICTURE_LEAD
        for fit in (f for f in fits if f.misfit_level <= most):
            for i, track in fit.tracks.items():
                art = self._crates[i].art
                shown[track.id] = art if shown.get(track.id, art) == art else None
        return shown

    def _clear_one(self, best: _Fit, likely: list[_Fit]) -> _Fit | None:
        places = self._places_by(best)
        if all(np.abs(self._places_by(f) - places).max() <= MAX_PICTURE_OFFSET for f in likely):
            return best
        return min(filter(self._has_stayed, likely), key=lambda f: f.misfit, default=None)

    def _has_stayed(self, fit: _Fit) -> bool:
        if self._places is None:
            return False
        return np.abs((self._places_by(fit) - self._places)[:, :2]).max() < DRIFT_BETWEEN_LOOKS

    def _places_by(self, fit: _Fit) -> np.ndarray:
        return self._pictures @ rot_z(fit.pose[3]).T + fit.pose[:3]

    def _fits(
        self, tracks: list[Track], feet: float, now: Moment, yaw: YawAndSigma | None
    ) -> list[_Fit]:
        seen = {track.id: _weighed(track, now) for track in tracks}
        fits: list[_Fit] = []
        least = math.inf
        for way in sorted(self._ways(tracks), key=lambda way: way.against):
            if way.against > least + CLEAR_LEAD:
                break
            if (fit := self._fit(way, [seen[t.id] for t in way.tracks], feet, yaw)) is not None:
                fits.append(fit)
                least = min(least, fit.misfit)
        return fits

    def _ways(self, tracks: list[Track]) -> Iterator[_Way]:
        for n in range(2, min(len(tracks), len(self._crates)) + 1):
            for some in itertools.combinations(tracks, n):
                left_out = sum(_left_out(t) for t in tracks if t not in some)
                for crates in self._crates_as_far_apart_as(some):
                    arts = [self._crates[i].art for i in crates]
                    misread = sum(map(_misread, some, arts, strict=True))
                    yield _Way(left_out + misread, some, crates)

    def _crates_as_far_apart_as(self, tracks: tuple[Track, ...]) -> Iterator[tuple[int, ...]]:
        pairs = [
            (i, j, apart(tracks[i].mean, tracks[j].mean))
            for i, j in itertools.combinations(range(len(tracks)), 2)
        ]
        for crates in itertools.permutations(range(len(self._crates)), len(tracks)):
            if all(
                abs(self._apart[crates[i]][crates[j]] - distance) < 2.0 * MAX_PICTURE_OFFSET
                for i, j, distance in pairs
            ):
                yield crates

    def _fit(
        self, way: _Way, seen: list[tuple], feet: float, mapped: YawAndSigma | None
    ) -> _Fit | None:
        there = self._pictures[list(way.crates)]
        x, y, z, level, upright = np.array(seen).T
        here = np.column_stack([x, y, z])
        a_mean, b_mean = level @ there[:, :2] / level.sum(), level @ here[:, :2] / level.sum()
        a, b = there[:, :2] - a_mean, here[:, :2] - b_mean
        turned = level @ (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        yaw = math.atan2(turned, level @ (a * b).sum(axis=1))
        turn = rot_z(yaw)[:2, :2]
        off = np.hypot(*(b - a @ turn.T).T)
        if off.max() > MAX_PICTURE_OFFSET:
            return None
        height = _height_of_feet(here[:, 2] - there[:, 2], upright, feet)
        if height is None:
            return None
        z, z_variance, misfit_upright = height
        misfit = float(way.against + level @ off**2)
        yaw_variance = 1.0 / max(1e-9, float(level @ (a**2).sum(axis=1)))
        if mapped is not None:
            said, sigma = mapped
            away = math.remainder(yaw - said, math.tau) ** 2 / (sigma**2 + yaw_variance)
            misfit += min(MAX_MAP_YAW_COST, away)
        aside = 1.0 / level.sum()
        covariance = np.diag([aside, aside, z_variance, yaw_variance])
        return _Fit(
            misfit + misfit_upright,
            misfit,
            np.array([*(b_mean - turn @ a_mean), z, wrap(yaw)]),
            at_arm(covariance, *(turn @ -a_mean)),
            dict(zip(way.crates, way.tracks, strict=True)),
        )

    def _pushed_aside(self, fit: _Fit, left_out: list[Track]) -> dict[int, Track]:
        places, pushed = self._places_by(fit), {}
        for i, crate in enumerate(self._crates):
            if i in fit.tracks:
                continue
            for track in left_out:
                is_near = apart(track.mean, places[i]) < MAX_CRATE_OFFSET
                if is_near and track.confirmed and _misread(track, crate.art) == 0.0:
                    pushed.setdefault(i, track)
        return pushed

    def _placed(self, fit: _Fit, tracks: dict[int, Track], now: Moment) -> list[Placed]:
        placed, own = [], np.diag([CRATE_SIGMA**2] * 3 + [0.0])
        for i, crate in enumerate(self._crates):
            x, y = rot_z(fit.pose[3])[:2, :2] @ crate.at
            covariance = at_arm(fit.covariance, x, y) + own
            pose = fit.pose + np.array([x, y, crate.rim, 0.0])
            track = tracks.get(i)
            if track is not None:
                pose[:2], covariance[:2], covariance[:, :2] = track.mean[:2], 0.0, 0.0
                covariance[:2, :2] = track.covariance(now)[:2, :2]
            if i not in self._ids:
                self._ids[i] = track.id if track is not None else next(self._numbers)
            placed.append(Placed(crate, self._ids[i], pose, covariance, track))
        return placed


def _weighed(track: Track, now: Moment) -> tuple[float, ...]:
    """x, y, z, and their weights across the water and upwards [1/m²]."""
    x, y, z, _ = np.diag(track.covariance(now)) + CRATE_SIGMA**2
    return *track.mean[:3], 2.0 / (x + y), 1.0 / z


def _misread(track: Track, art: str) -> float:
    return min(MAX_MISREAD_COST, track.votes.against(art))


def _height_of_feet(
    heights: np.ndarray, weights: np.ndarray, feet: float
) -> tuple[float, float, float] | None:
    """Its z [m], variance and misfit [chi²]; None if a picture is too far off."""
    prior = 1.0 / FEET_SIGMA**2
    z = (weights @ heights + feet / FEET_SIGMA**2) / (weights.sum() + prior)
    if np.abs(heights - z).max() > MAX_PICTURE_OFFSET + 2.0 / math.sqrt(weights.min()):
        return None
    misfit = float(weights @ (heights - z) ** 2 + ((z - feet) / FEET_SIGMA) ** 2)
    return z, 1.0 / weights.sum(), misfit
