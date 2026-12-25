"""The bins: four crates at known places along a pipeline, found by the pictures seen in them."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from sub_description.game import Crate
from sub_vision.drift import Moment
from sub_vision.pose import apart, rot_z, wrap
from sub_vision.tracker import Track

# How well the crates keep their places [m], and the most a picture may be off to be the crate's
PLACE_SIGMA, MAX_OFF = 0.03, 0.10
# One that somebody pushed aside is still within this of its place [m]
PUSHED = 0.45
# What a picture was called speaks against another crate (chi²) by as many votes as it leads by, but
# no more than this: for a second or two, and from close up, a model may take one for the other. And
# a picture that no crate shows is an error, the less likely (chi²) the more often it was seen. That
# a third or a fourth one is where a crate should be is no accident either
MISREAD, LEFT_OUT, NO_ACCIDENT = 8.0, 10.0, 6.0
# Another way to place them must be this much worse (chi²) for crates nobody has seen to be believed,
# and this much for what the pictures are to be
CLEARLY, SHOWN = 9.0, 6.0
# From one placing to the next the crates seem to move by less, as odometry drifts [m]
STAYED = 0.25
# The pictures seen most are looked at, up to so many: there are four, and false ones
MOST = 6
# How much the pipeline's yaw by the course map speaks against another one at most (chi²): the map may
# have it the other way round
BY_THE_MAP = 2.0 * CLEARLY


@dataclass(frozen=True)
class Placed:
    """One of the crates: its rim's middle and the pipeline's yaw, with the track of its picture if
    that was seen."""

    crate: Crate
    id: int
    pose: np.ndarray
    covariance: np.ndarray
    track: Track | None


@dataclass(frozen=True)
class _Fit:
    """``cost`` is how much speaks against it (chi²), and ``seen_so`` how much of that is not by the
    pictures' heights."""

    cost: float
    seen_so: float
    pose: np.ndarray  # [x, y, z, yaw] of the pipeline's middle, at its feet
    covariance: np.ndarray
    tracks: dict[int, Track]  # by crate

    def places(self, crates) -> np.ndarray:
        """The pictures' places."""
        there = np.array([(*c.at, c.picture) for c in crates])
        return there @ rot_z(self.pose[3]).T + self.pose[:3]


def _left_out(track: Track) -> float:
    return NO_ACCIDENT + min(LEFT_OUT, float(track.times_seen))


def _misread(track: Track, art: str) -> float:
    """How much what a picture was called speaks against its being ``art`` (chi²)."""
    if track.settled is not None:
        return 0.0 if track.settled == art else MISREAD
    other = max((n for what, n in track.votes.items() if what != art), default=0.0)
    return min(MISREAD, max(0.0, other - track.votes[art]))


class Bins:
    """Two pictures can be placed several ways, which differ in the crates' heights, and by a quarter
    of a turn or more in the pipeline's yaw. Once one way is clear every picture is there for sure, as
    good a witness as time, and has its role for good: from close up a model took one for the
    other."""

    def __init__(self, crates: tuple[Crate, ...], numbers: Iterator[int]):
        self._crates, self._numbers = crates, numbers
        self._apart = [[apart(a.at, b.at) for b in crates] for a in crates]
        self._of: dict[int, int] = {}  # the crate of each picture's track, when last placed
        self._were: np.ndarray | None = None  # and the places of the pictures then
        self._ids: dict[int, int] = {}  # the crates' own

    def place(
        self,
        tracks: list[Track],
        feet: tuple[float, float],
        now: Moment | None = None,
        yaw: tuple[float, float, float] | None = None,
    ) -> tuple[list[Placed], dict[int, str | None]]:
        """All four crates, or none while it is not clear which pictures these are; and what each
        picture shows, by its track's number, if all likely ways to place them agree on it, else
        None: how far apart two are tells whether they show the same. ``feet`` is the height that
        the pipeline stands at, and its sigma, and ``yaw`` how the course map has it turned, its
        sigma, and after how much it is the same again: half a turn, if the map cannot tell the ends
        apart. The covariances are as of ``now``, None: as of when each was last seen."""
        tracks = sorted(tracks, key=lambda t: -t.times_seen)[:MOST]
        if not (fits := self._fits(tracks, feet, now, yaw)):
            return [], {}
        best = min(fits, key=lambda f: f.cost)
        shown: dict[int, str | None] = {}
        # Their heights are known last, and say little of what they show
        alike = min(f.seen_so for f in fits) + SHOWN
        for fit in (f for f in fits if f.seen_so <= alike):
            for i, track in fit.tracks.items():
                art = self._crates[i].art
                shown[track.id] = art if shown.get(track.id, art) == art else None
        # Two of anything may be as far apart as two crates are, but hardly where the map has them too
        accident = NO_ACCIDENT if yaw is None else 0.0
        if best.cost + CLEARLY > sum(map(_left_out, tracks)) - NO_ACCIDENT - accident:
            return [], shown
        places = best.places(self._crates)
        likely = [f for f in fits if f.cost < best.cost + CLEARLY]
        if any(np.abs(f.places(self._crates) - places).max() > MAX_OFF for f in likely):
            # As it was before, if it was clear then: by where the crates were, and not by the tracks of
            # their pictures, as one of those may have strayed since
            likely = [f for f in likely if self._stayed(f)]
            if not likely:
                return [], shown
            best = min(likely, key=lambda f: f.cost)
        of = {track.id: crate for crate, track in best.tracks.items()}
        if any(of.get(number, crate) != crate for number, crate in self._of.items()):
            self._ids.clear()
        self._of, self._were = of, best.places(self._crates)
        which = best.tracks | self._pushed(best, [t for t in tracks if t.id not in of])
        for crate, track in which.items():
            track.settled, track.confirmed = self._crates[crate].art, True
        return self._placed(best, which, now), shown

    def rebase(self, origin: tuple[float, float, float]) -> None:
        """Odom has a new origin: ``x, y, yaw`` in the old frame."""
        if self._were is not None:
            self._were = (self._were - (*origin[:2], 0.0)) @ rot_z(origin[2])

    def _stayed(self, fit: _Fit) -> bool:
        if self._were is None:
            return False
        return np.abs((fit.places(self._crates) - self._were)[:, :2]).max() < STAYED

    def _fits(
        self,
        tracks: list[Track],
        feet: tuple[float, float],
        now: Moment | None,
        yaw: tuple[float, float, float] | None,
    ) -> list[_Fit]:
        """The ways to place two or more of the pictures that are not much worse than the best."""
        ways = []
        for n in range(2, min(len(tracks), len(self._crates)) + 1):
            for some in itertools.combinations(tracks, n):
                left_out = sum(_left_out(t) for t in tracks if t not in some)
                for crates in self._ways(some):
                    shown = zip(some, crates, strict=True)
                    misread = sum(_misread(t, self._crates[i].art) for t, i in shown)
                    ways.append((left_out + misread, some, crates))
        fits: list[_Fit] = []
        least = math.inf
        # Of each picture its place, and the weights of that across the water and upwards
        seen = {}
        for track in tracks:
            x, y, z, _ = np.diag(track.covariance(now)) + PLACE_SIGMA**2
            seen[track.id] = (*track.mean[:3], 2.0 / (x + y), 1.0 / z)
        for cost, some, crates in sorted(ways, key=lambda way: way[0]):
            if cost > least + CLEARLY:
                break
            if (fit := self._fit(some, seen, crates, feet, yaw, cost)) is not None:
                fits.append(fit)
                least = min(least, fit.cost)
        return fits

    def _ways(self, tracks: tuple[Track, ...]) -> Iterator[tuple[int, ...]]:
        """The crates that pictures so far apart may be in."""
        pairs = [
            (i, j, apart(tracks[i].mean, tracks[j].mean))
            for i, j in itertools.combinations(range(len(tracks)), 2)
        ]
        for crates in itertools.permutations(range(len(self._crates)), len(tracks)):
            if all(abs(self._apart[crates[i]][crates[j]] - d) < 2.0 * MAX_OFF for i, j, d in pairs):
                yield crates

    def _fit(self, tracks, seen: dict[int, tuple], crates, feet, mapped, cost) -> _Fit | None:
        """Least squares of the pipeline's place and yaw, alone in closed form. ``cost`` is what
        speaks against it already."""
        there = np.array([(*self._crates[i].at, self._crates[i].picture) for i in crates])
        x, y, z, level, upright = np.array([seen[t.id] for t in tracks]).T
        here = np.column_stack([x, y, z])
        a_mean, b_mean = level @ there[:, :2] / level.sum(), level @ here[:, :2] / level.sum()
        a, b = there[:, :2] - a_mean, here[:, :2] - b_mean
        turned = level @ (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        yaw = math.atan2(turned, level @ (a * b).sum(axis=1))
        off = np.hypot(*(b - a @ rot_z(yaw)[:2, :2].T).T)
        height = here[:, 2] - there[:, 2]
        z = (upright @ height + feet[0] / feet[1] ** 2) / (upright.sum() + 1.0 / feet[1] ** 2)
        too_high = MAX_OFF + 2.0 / math.sqrt(upright.min())
        if off.max() > MAX_OFF or np.abs(height - z).max() > too_high:
            return None
        cost = float(cost + level @ off**2)
        by_height = float(upright @ (height - z) ** 2 + ((z - feet[0]) / feet[1]) ** 2)
        yaw_variance = 1.0 / max(1e-9, float(level @ (a**2).sum(axis=1)))
        if mapped is not None:
            said, sigma, again = mapped
            away = math.remainder(yaw - said, again) ** 2 / (sigma**2 + yaw_variance)
            cost += min(BY_THE_MAP, away)
        xy = b_mean - rot_z(yaw)[:2, :2] @ a_mean
        # Of the middle of the pictures seen, which is what the yaw turns about
        aside = 1.0 / level.sum()
        covariance = np.diag([aside, aside, 1.0 / upright.sum(), yaw_variance])
        arm = rot_z(yaw)[:2, :2] @ -a_mean
        turn = np.eye(4)
        turn[0, 3], turn[1, 3] = -arm[1], arm[0]
        return _Fit(
            cost + by_height,
            cost,
            np.array([*xy, z, wrap(yaw)]),
            turn @ covariance @ turn.T,
            dict(zip(crates, tracks, strict=True)),
        )

    def _pushed(self, fit: _Fit, left_out: list[Track]) -> dict[int, Track]:
        """The crates that stand aside of their places: a picture of theirs is seen there."""
        places, pushed = fit.places(self._crates), {}
        for i, crate in enumerate(self._crates):
            if i in fit.tracks:
                continue
            for track in left_out:
                near = apart(track.mean, places[i]) < PUSHED
                if near and track.confirmed and _misread(track, crate.art) == 0.0:
                    pushed.setdefault(i, track)
        return pushed

    def _placed(self, fit: _Fit, tracks: dict[int, Track], now: Moment | None) -> list[Placed]:
        placed, own = [], np.diag([PLACE_SIGMA**2] * 3 + [0.0])
        for i, crate in enumerate(self._crates):
            x, y = rot_z(fit.pose[3])[:2, :2] @ crate.at
            jacobian = np.eye(4)
            jacobian[0, 3], jacobian[1, 3] = -y, x
            covariance = jacobian @ fit.covariance @ jacobian.T + own
            pose = fit.pose + np.array([x, y, crate.rim, 0.0])
            track = tracks.get(i)
            if track is not None:
                # Where it was seen beats where it should be
                pose[:2], covariance[:2], covariance[:, :2] = track.mean[:2], 0.0, 0.0
                covariance[:2, :2] = track.covariance(now)[:2, :2]
            number = self._ids.setdefault(i, track.id if track is not None else next(self._numbers))
            placed.append(Placed(crate, number, pose, covariance, track))
        return placed
