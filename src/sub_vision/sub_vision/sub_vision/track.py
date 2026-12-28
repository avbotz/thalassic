from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from sub_vision.drift import Fix, Moment
from sub_vision.estimate import SHARED_OFFSETS, Estimate, Fitted, Update
from sub_vision.frame import Frame, Sighting
from sub_vision.pose import at_arm, rot_z

if TYPE_CHECKING:
    from sub_vision.kind import Kind

CONFIRM_SIGHTINGS = 5
CONFIRM_AFTER = 1.0  # [s]
CONFIRM_STILL_AFTER = 3.0  # [s]
CONFIRM_APART = 0.2  # [m]
CONFIRM_TURNED = math.radians(3.0)
LOST_AFTER = 1.0  # [s]
REGAIN_FACTOR = 3.0
LOST_AFTER_IF_EXPECTED = 10.0  # [s]
MOST_VIEWS = 8
ONE_BOX = 4
FALSE_BOX_SHARE = 0.1
MIN_ODDS = 0.003
SAME_WAY = 0.02  # [rad]
SCATTER_GAIN = 0.1
VOTE_EVERY = 0.25  # [s]
MOST_AT_ONCE = 2.9  # votes after a silence: a network that seldom finds it is a witness too


class Votes:
    def __init__(self, stamp: float):
        self.counts: Counter = Counter()
        self.settled: str | None = None
        self._last = stamp  # [s]

    def add(self, votes: Mapping[str, float], stamp: float, period: float) -> None:
        if not votes:
            return
        # Since the last votes, not the last sighting: a board's pictures are not in every frame
        silent = max(stamp - self._last, period)
        share = min(MOST_AT_ONCE, silent / VOTE_EVERY) / max(1.0, sum(votes.values()))
        for what, weight in votes.items():
            self.counts[what] += share * weight
        self._last = max(self._last, stamp)

    def reading(self, margin: float) -> str | None:
        if self.settled is not None:
            return self.settled
        ranked = [*self.counts.most_common(2), (None, 0.0), (None, 0.0)]
        return ranked[0][0] if ranked[0][1] - max(0.0, ranked[1][1]) >= margin else None

    def lead(self, what: str, other: str) -> float:
        return self.counts[what] - self.counts[other]

    def against(self, what: str) -> float:
        if self.settled is not None:
            return 0.0 if self.settled == what else math.inf
        others = (votes for other, votes in self.counts.items() if other != what)
        return max(0.0, max(others, default=0.0) - self.counts[what])

    @property
    def most(self) -> float:
        return max(self.counts.values(), default=0.0)

    def merge(self, other: Votes) -> None:
        self.counts.update(other.counts)
        self.settled = self.settled or other.settled
        self._last = max(self._last, other._last)

    def clear(self) -> None:
        self.counts.clear()
        self.settled = None


@dataclass(frozen=True)
class Viewpoint:
    stamp: float  # [s]
    position: np.ndarray
    axis: np.ndarray

    def is_apart(self, position: np.ndarray, axis: np.ndarray) -> bool:
        moved = math.dist(position, self.position) >= CONFIRM_APART
        return moved or axis @ self.axis < math.cos(CONFIRM_TURNED)


class Track:
    def __init__(self, number: int, estimates: list[Estimate], frame: Frame):
        self.id = number
        self.estimates = estimates  # likeliest first: two if a flat prop may be turned either way
        self.stamp = frame.stamp  # [s]
        self.moment = frame.moment
        self.begun = frame.moment
        self.camera = frame.view.camera
        self.seen_from = frame.camera.position
        self.first = Viewpoint(frame.stamp, frame.camera.position, frame.camera.rotation[:, 2])
        self.views: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=MOST_VIEWS)

        self.times_seen = 0
        self.confirmed = False
        self.lost = False
        self.unseen = 0.0  # 1: lost
        self.kept = False
        self.expected = False
        self._was_seen_from_elsewhere = False

        self.labels: set[str] = set()
        self.shown: frozenset[int] = frozenset()
        self.votes = Votes(frame.stamp)
        self.scatter = 1.0
        self.explained = 0
        self.against = 0
        self.passed_over = 0

    @property
    def mean(self) -> np.ndarray:
        """``[x, y, z, yaw]`` in odom."""
        return self.estimates[0].mean

    @property
    def states(self) -> list[np.ndarray]:
        return [estimate.mean for estimate in self.estimates]

    @property
    def age(self) -> float:
        return self.stamp - self.first.stamp

    @property
    def doublings(self) -> float:
        return math.log2(max(1.0, self.times_seen / CONFIRM_SIGHTINGS))

    def covariance(self, now: Moment | None = None) -> np.ndarray:
        best, spread = self.estimates[0], max(1.0, self.scatter)
        covariance = best.covariance * spread
        for other in self.estimates[1:]:
            away, odds = other.mean - best.mean, other.odds(best)
            away[3] = math.remainder(away[3], math.tau)
            covariance = (1.0 - odds) * covariance
            covariance += odds * (other.covariance * spread + np.outer(away, away))
        return covariance if now is None else covariance + now.drift(self.moment, best.mean)

    def fix(self) -> Fix:
        return Fix(self.mean.copy(), self.covariance(), self.moment)

    def fix_of(self, place: tuple[float, float, float]) -> Fix:
        x, y, z = rot_z(self.mean[3]) @ place
        covariance = at_arm(self.covariance(), x, y)
        return Fix(self.mean + np.array([x, y, z, 0.0]), covariance, self.moment)

    def update(
        self,
        states: list[np.ndarray],
        sightings: list[Sighting],
        frame: Frame,
        kind: Kind,
        worst: float,
        afresh: list[Estimate] | None = None,
    ) -> Fitted | None:
        """None, with nothing changed, if it is over ``worst`` [px] RMS off or where none can be."""
        if len(sightings[0].rays) < 2:
            return None
        begins = afresh is not None or self.times_seen == 0
        ways = zip(afresh or self.estimates, states, sightings, strict=True)
        made = self._fitted(ways, frame, kind, begins)
        # One way round may look better by chance: the odds tell of the other
        if not made or min(fit.rms for _, fit, _ in made) > worst:
            return None
        if afresh:
            self._forget(frame.moment)
        best, fit, seen = min(made, key=lambda way: way[0].cost)
        self.estimates = [best]
        for other, *_ in made:
            turned = abs(math.remainder(other.mean[3] - best.mean[3], math.tau))
            if other is not best and turned > SAME_WAY and other.odds(best) > MIN_ODDS:
                self.estimates.append(other)
        self.scatter += SCATTER_GAIN * (fit.scatter - self.scatter)
        self.explained = len(seen.rays)
        self.against = max(0, self.against - len(seen.rays))
        self._note(frame, seen, kind.things_to_confirm)
        return fit

    def _fitted(self, ways, frame: Frame, kind: Kind, begins: bool) -> list:
        position = frame.camera.position
        turned = math.dist(position, self.seen_from) / max(0.3, math.dist(self.mean[:3], position))
        is_same_camera = frame.view.camera == self.camera and not begins
        elapsed = max(0.0, frame.stamp - self.stamp) if is_same_camera else math.inf
        left = kind.errors.left_after(elapsed, turned)
        news = 1.0 - float(left[SHARED_OFFSETS]) ** 2
        drifted = frame.moment.drift(self.moment, self.mean)
        scatter = 1.0 if begins else max(1.0, self.scatter)
        made = []
        for known, state, seen in ways:
            old = known.later(drifted, left)
            fit = Update(old, seen, frame, kind.errors).run(state, scatter)
            if fit is None or not kind.is_possible_at(fit.mean, frame):
                continue
            covariance = fit.covariance
            if len(seen.rays) <= ONE_BOX and not begins:
                covariance = covariance + FALSE_BOX_SHARE * (old.covariance - covariance)
            cost = old.cost + news * fit.surprise
            made.append((Estimate(fit.mean, covariance, fit.along, cost), fit, seen))
        return made

    def _forget(self, now: Moment) -> None:
        self.scatter, self.against, self.begun = 1.0, 0, now
        self.votes.clear()

    def _note(self, frame: Frame, seen: Sighting, needs: int) -> None:
        camera = frame.camera
        self._was_seen_from_elsewhere |= self.first.is_apart(camera.position, camera.rotation[:, 2])
        self.stamp, self.moment = max(self.stamp, frame.stamp), frame.moment
        self.camera, self.seen_from = frame.view.camera, camera.position
        self.times_seen += 1
        self.passed_over = 0
        self.unseen = max(0.0, self.unseen - REGAIN_FACTOR * frame.period / LOST_AFTER)
        self.lost = self.lost and self.unseen > 0.0
        self.votes.add(seen.votes, frame.stamp, frame.period)
        if not self.confirmed:
            self.shown |= seen.things
            wait = CONFIRM_AFTER if self._was_seen_from_elsewhere else CONFIRM_STILL_AFTER
            witnesses = len(self.shown) + self.expected
            often_enough = self.times_seen >= CONFIRM_SIGHTINGS
            self.confirmed = self.age >= wait and often_enough and witnesses >= needs

    def missed(self, frame: Frame) -> None:
        if self.kept:
            return
        patience = LOST_AFTER
        if self.expected:
            patience = LOST_AFTER_IF_EXPECTED * (1.0 + self.doublings)
        self.unseen = min(1.0, self.unseen + frame.period / patience)
        self.lost = self.lost or self.unseen >= 1.0

    def become(self, other: Track) -> None:
        self.estimates, self.stamp, self.moment = other.estimates, other.stamp, other.moment
        self.camera, self.seen_from = other.camera, other.seen_from
        self.times_seen += other.times_seen
        self.views.extend(other.views)
        self.labels |= other.labels
        self.shown |= other.shown
        self.votes.merge(other.votes)
        self.confirmed, self.lost = self.confirmed or other.confirmed, other.lost
        self.unseen, self.scatter = other.unseen, other.scatter
        self.against = self.passed_over = 0

    def rebase(self, origin: tuple[float, float, float]) -> None:
        """``origin`` is the new odom's (x, y, yaw) in this one."""
        turn, shift = rot_z(-origin[2]), np.array([origin[0], origin[1], 0.0])
        self.begun, self.moment = self.begun.rebased(origin), self.moment.rebased(origin)
        for estimate in self.estimates:
            estimate.rebase(origin)
        self.seen_from = turn @ (self.seen_from - shift)
        for i, (position, sides) in enumerate(self.views):
            self.views[i] = turn @ (position - shift), sides @ turn.T
        first = self.first
        self.first = Viewpoint(first.stamp, turn @ (first.position - shift), turn @ first.axis)
