"""Where static props are in odom, each estimated from every image it was found in. A kind of prop
has a track for each thing that looks like it: our course's, the next one's, and false ones until
they are found out."""

from __future__ import annotations

import itertools
import math
from bisect import bisect_left
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from sub_vision.drift import Fix, Moment
from sub_vision.frame import BOX_AXES, BOX_PX, Features, Frame, Sighting
from sub_vision.pose import (
    HUBER,
    Camera,
    apart,
    project,
    relative,
    rot_z,
    solve,
    spread,
    wrap,
)

# Detections of one thing are off by much the same in every frame, which no number of frames
# averages away: all its points by a shift [px] and a stretch along each image axis (the camera's
# attitude and focal length, a detector's loose boxes), and each point by an offset of its own,
# LASTING of its sigma. The filter does not estimate these but knows what they do to the pose (a
# Schmidt-Kalman filter): estimated, they seemed known after a few frames, and made the yaw of a
# flat prop surer than it was. They fade with time [s] and as the view turns [rad] or closes in.
SHIFT_PX, LASTING = 4.0, 0.8
SHARED = 4
SHARED_FADE, OWN_FADE, VIEW_FADE = 60.0, 15.0, 0.7
# Pixels all points jump by together from frame to frame, with the vehicle still
JITTER_PX = 2.0
# The sigma of a keypoint: pixels, or a fraction of the thing's size
KEYPOINT_PX, KEYPOINT_FRACTION = 5.0, 0.01
# What a confirmed track is found by may fit so much worse than what a new one starts from
FOLLOWED = 1.7
# An update has settled when the pose moves by less than this [m, rad], and is linearized at most so
# often
SETTLED, LOOKS = 0.02, 8
# A detection's edge belongs to a thing within this many sigma
GATE = 4.0
# So many sightings of one box, which has up to so many image coordinates, are of something else that
# happens to be there. No single one makes a track much surer than it was: else a false one from close by,
# where the true picture is larger than the image, settles where a prop is, and all that follow and are
# right do not fit. Two things that are to each other as they should be are no accident
FALSE, ONE_BOX = 0.1, 4
# What was called one name by so many votes more than another is that. A detection with another name
# may be of it all the same, as networks take one for another now and then, but something else that is
# up to 2.6 sigma aside, which two edges show, is the likelier one [chi²]
CALLED, MISCALLED = 3.0, 14.0
# Confirming takes this long [s], this many sightings, and either viewpoints this far apart [m, rad]
# or longer still
CONFIRM_AFTER, CONFIRM_SIGHTINGS, CONFIRM_STILL = 1.0, 5, 3.0
CONFIRM_APART = (0.2, math.radians(3.0))
# Not seen for this long where it should be [s]: it is not there. Being seen makes up for it this
# much faster. Where a course map has such a prop as well it is rather the network that hardly
# recognizes it: at 8 frames a second one that finds it once in 16 looks is silent for 2 s on average.
# There each time that it was seen twice as often makes it as long again: a torpedo board that had been
# seen 282 times was given up between two shots, and the second one went 60 cm beside it, by the map
LOST_AFTER, FOUND_FASTER = 1.0, 3.0
PATIENCE = 10.0
# And that is where the image would show all of it though it were so many sigma to any side. With
# three nobody would find out any more, a few minutes on, that what looked like a prop is none
MISSED = 1.0
# How many of the places that it was seen from a track remembers, and how far apart they are [m]
VIEWS, VIEWS_APART = 8, 0.25
# A track nobody confirmed is forgotten when it was not seen for this long [s]: longer than a turn
# takes to bring the camera back to it. One that is missing where it should be is LOST_AFTER sooner
FORGET_AFTER = 15.0
# What a frame says of what a prop shows is one vote, in full only this long [s] after the last. After a
# longer silence it is more, up to so many: a network takes one thing for another for a second or two at
# a time, so one that finds a crate every other second is no worse a witness than one that finds it all
# the time. Not so many that a single one could decide anything, which takes three
VOTE_EVERY, SELDOM = 0.25, 2.9
# Sightings near a track that do not fit it are errors, until for this long [s] so many of them, none
# longer apart than so long [s], are at one place and show more than those that fit meanwhile
DISPUTE_AFTER, DISPUTES, DISPUTE_GAP = 0.5, 4, 5.0
# Frames that show so many things of a flat prop say by themselves how it is turned, or one of two
# ways. A look at that every so many seconds, and it starts again once so many more were against it
# than for it, off by more than so much [rad]
CHECK_THINGS, CHECK_EVERY, CONTRADICTIONS, CONTRADICTED = 3, 0.25, 3.0, 0.35
# Of a prop put together from single things, at most so many other places are looked into. On average
# its things are off by less than this [chi²] if they are two, or more, each in its worst edge
RIVALS, TWO_FIT, MORE_FIT = 6, 4.0, 6.0
# Of two tracks nearer than two props can be, the one unseen for this many sightings of the other is
# wrong
PASSED_OVER = 5
# A flat prop that seems to face the camera may be turned this far either way [rad]. One of the two
# ways is given up once its odds are below that
SQUARE, UNLIKELY = 0.25, 0.003


@dataclass(frozen=True)
class Measurement:
    """What one frame says about one prop. ``pose`` is ``[x, y, z, yaw]`` in odom by this frame
    alone, staying at the track's where the frame does not tell; ``detections`` index what the frame
    was processed with."""

    name: str
    track: int
    pose: np.ndarray
    covariance: np.ndarray
    detections: tuple[int, ...]


@dataclass(frozen=True)
class Fitted:
    """How a sighting fitted: its RMS error [px], by how much its errors squared are larger than its
    sigmas say, 1 if those are right, and the frame's own say."""

    rms: float
    scatter: float
    jacobian: np.ndarray
    residuals: np.ndarray
    variance: np.ndarray

    def alone(self, mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pose and its covariance by this frame only, but for a metre and a radian around
        ``mean``."""
        weighted = self.jacobian / self.variance[:, None]
        covariance = np.linalg.inv(weighted.T @ self.jacobian + np.eye(4))
        return mean + covariance @ (weighted.T @ self.residuals), covariance


@dataclass(frozen=True, eq=False)
class Step:
    """An update linearized ``at`` a state, with each coordinate's variance ``loose`` times what its
    sigma says: the Gauss-Newton ``step`` from there, how far the whole is off before it (``strain``)
    and after it (``misfit``) in sigmas squared, and the ``looser`` that it asks for."""

    at: np.ndarray
    loose: np.ndarray
    step: np.ndarray
    strain: float
    misfit: float
    looser: np.ndarray
    covariance: np.ndarray  # of the state after it
    jacobian: np.ndarray
    terms: np.ndarray  # the residuals and the jacobian, less what the state says of the offsets
    weighted: np.ndarray  # the latter, by the inverse of the noise
    noise: np.ndarray
    off: np.ndarray  # [px] what a sigma of each offset does
    residuals: np.ndarray


class Update:
    """The parts of an update of an estimate by the image coordinates in ``seen`` that are the same
    wherever it is linearized."""

    def __init__(self, old: Estimate, seen: Sighting, frame: Frame, kind: PropTracker):
        self.old, self.seen, self.kind, self.camera = old, seen, kind, frame.camera
        n = len(seen.rays)
        self.each = np.arange(n)
        self.across = frame.camera.rotation.T[seen.axis]
        self.count = np.maximum(np.bincount(seen.axis, minlength=2), 1)
        self.stretch = np.take(kind.stretch, seen.axis) * frame.camera.focal
        self.variance = seen.sigma**2
        self.known = np.linalg.inv(old.covariance)
        self.off = np.zeros((n, old.along.shape[1]))
        self.off[self.each, seen.axis] = SHIFT_PX
        self.off[self.each, SHARED + seen.offsets] = LASTING * seen.sigma
        self.together = (seen.axis[:, None] == seen.axis) * (JITTER_PX**2 + frame.jitter**2)
        self.hung = np.flatnonzero(seen.parts >= 0)
        self.part = SHARED + kind.offsets + seen.parts[self.hung]

    def linearized(self, at: np.ndarray, loose: np.ndarray) -> Step | None:
        """None if a point is behind the camera there."""
        seen, focal, each, hung = self.seen, self.camera.focal, self.each, self.hung
        rays, jacobian, depth = project(at, seen.points, self.across, self.camera)
        if not depth.min() > 0.0:
            return None
        jacobian *= focal
        residuals = focal * (seen.rays - rays)
        off = self.off.copy()
        # From the expected rays: the noise in the measured ones would pull the distance
        middle = np.bincount(seen.axis, rays, 2) / self.count
        off[each, 2 + seen.axis] = self.stretch * (rays - middle[seen.axis])
        if len(hung):  # aside on the prop, not in the image
            c, s = math.cos(at[3]), math.sin(at[3])
            aside = c * jacobian[hung, 1] - s * jacobian[hung, 0]
            off[hung, self.part] = self.kind.loose * aside
        # What the state says of the offsets goes with the state, and only the rest is noise
        both = self.old.along @ off.T
        by_state = self.known @ both
        noise = off @ off.T - both.T @ by_state + self.together
        noise[each, each] += self.variance * (loose - LASTING**2)
        away = at - self.old.mean
        terms = np.empty((len(each), 5))
        terms[:, 0], terms[:, 1:] = residuals - away @ by_state, jacobian + by_state.T
        solved = np.linalg.solve(noise, terms)
        weighted, pulled = solved[:, 1:], self.known @ away
        covariance = np.linalg.inv(self.known + terms[:, 1:].T @ weighted)
        gradient = weighted.T @ terms[:, 0] - pulled
        step = covariance @ gradient
        misfit = float(away @ pulled + terms[:, 0] @ solved[:, 0])
        # Huber: a point that is still far off afterwards gets the variance that explains it
        left = np.abs(solved[:, 0] - weighted @ step) * np.sqrt(self.variance) * loose
        return Step(
            at=at,
            loose=loose,
            step=step,
            strain=misfit + HUBER**2 * float((loose - 1.0).sum()),
            misfit=misfit - float(gradient @ step),
            looser=np.maximum(1.0, left / HUBER),
            covariance=(covariance + covariance.T) / 2.0,
            jacobian=jacobian,
            terms=terms,
            weighted=weighted,
            noise=noise,
            off=off,
            residuals=residuals,
        )


@dataclass(eq=False)
class Estimate:
    """``mean`` is ``[x, y, z, yaw]`` in odom with its ``covariance``; ``along`` is the covariance
    of it with what the measurements are off by, in sigmas. ``cost`` is -2 log of its likelihood."""

    mean: np.ndarray
    covariance: np.ndarray
    along: np.ndarray
    cost: float = 0.0

    def updated(
        self,
        seen: Sighting,
        frame: Frame,
        kind: PropTracker,
        start: np.ndarray | None,
        rivals: bool,
        news: float,
        scatter: float,
        new: bool,
    ) -> tuple[Estimate, Fitted] | None:
        """An iterated Kalman update from the image coordinates in ``seen`` of a prop of ``kind``.
        ``start`` is where to linearize first if not at the mean. The cost is only kept among
        ``rivals``; ``news`` is how much of the frame was not in the last one, and ``scatter`` how
        much larger than their sigmas errors squared were so far. Of what is ``new`` nothing was known
        yet. None if the sighting is none of this prop."""
        update, n, at = Update(self, seen, frame, kind), len(seen.rays), self.mean
        if start is not None:
            turn = wrap(start[3] - at[3])
            at = np.array([*start[:3], at[3] + turn])
        if (best := update.linearized(at, np.ones(n))) is None:
            return None
        surprise, most = best.misfit, scatter * (n + GATE * math.sqrt(2.0 * n))
        # Of many points a few may be wrong, but not of one box
        if surprise > most:
            by_state = best.terms[:, 1:]
            innovation = best.terms[:, 0] + by_state @ (best.at - self.mean)
            spread = np.einsum("ij,jk,ik->i", by_state, self.covariance, by_state)
            fits = innovation**2 < GATE**2 * scatter * (spread + np.diag(best.noise))
            if n <= 8 or np.mean(fits) < 0.6:
                return None
        # Never to where the whole fits worse: how wide a flat prop looks says nearly nothing of its
        # yaw while it faces the camera, and a full step from there may end anywhere
        step = best.step
        for _ in range(LOOKS):
            small = np.abs(step).max() < SETTLED
            if small and (step is not best.step or np.abs(best.looser - best.loose).max() < 0.3):
                break
            there = update.linearized(best.at + step, best.looser)
            if there is None or not there.strain <= best.strain:
                step = step / 4.0
            else:
                best, step = there, there.step
        # From close by that surprise was a poor guess: a pole a metre away went to one at three
        if n <= 8 and best.strain > most:
            return None
        mean = best.at + step if np.abs(step).max() < SETTLED else best.at.copy()

        errors, said = best.residuals.copy(), update.variance * best.loose
        for column in np.unique(update.part):
            # A part that hangs aside does so with all of its points
            on = update.hung[update.part == column]
            aside = best.off[on, column]
            errors[on] -= aside * float(aside @ errors[on]) / max(1e-9, float(aside @ aside))
            said[on] += aside**2
        if not np.isfinite(mean).all():
            return None

        mean[3] = math.remainder(mean[3], math.tau)
        covariance = best.covariance
        if n <= ONE_BOX and not new:
            covariance = covariance + FALSE * (self.covariance - covariance)
        gain = best.covariance @ best.weighted.T
        along = self.along - gain @ (best.jacobian @ self.along + best.off)
        cost = 0.0
        if rivals:
            # Of the innovation's covariance
            noise, before, after = (
                np.linalg.slogdet(m)[1] for m in (best.noise, self.covariance, best.covariance)
            )
            size = float(noise + before - after)
            cost = self.cost + news * (best.misfit / scatter + size)
        updated = Estimate(mean, covariance, along, cost)
        larger = surprise / n
        if n >= 8:  # what is left over tells lasting errors too
            larger = float(np.minimum(errors**2 / update.variance, GATE**2).sum()) / (n - len(mean))
        rms = math.sqrt(2.0 * float(errors @ errors) / n)
        return updated, Fitted(rms, larger, best.jacobian, best.residuals, said)

    def odds(self, best: Estimate) -> float:
        """Of this and not ``best``, a likelier one."""
        return 1.0 / (1.0 + math.exp(min(50.0, (self.cost - best.cost) / 2.0)))


class Track:
    """One prop: how its pose is estimated, and how sure it is that it is there. A flat prop seen
    from afar may be turned either way: then there are two estimates, the likelier first."""

    def __init__(self, number: int, estimates: list[Estimate], frame: Frame):
        self.id = number
        self.estimates = estimates
        self.stamp = frame.stamp
        self.begun = self.moment = frame.moment  # when it was first seen, or anew, and when last
        self.camera = frame.view.camera
        self.seen_from = frame.camera.position
        self.first = (frame.stamp, frame.camera.position, frame.camera.rotation[:, 2])
        # Some of the places it was seen from, and the sides of its box from there
        self.views: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=VIEWS)
        self.sightings: deque[float] = deque(maxlen=250)
        self.times_seen = 0
        self.apart = self.confirmed = self.lost = False
        # Where it was once it had been seen often enough, and the sigma of that [m]
        self.fixed: tuple[np.ndarray, float] | None = None
        self.kept = False  # it is there whether it is seen or not
        self.expected = False  # the course map has one here
        self.unseen = 0.0  # for how much of the time that it takes to lose it, it was not found
        # When and where it was seen elsewhere, and by how many image coordinates; and by how many it
        # was seen where it is since then
        self.disputes: list[tuple[float, np.ndarray, int]] = []
        self.supported = 0
        self.shown: frozenset[int] = frozenset()  # things on it seen while it is not confirmed
        self.explained = 0  # image coordinates in the last frame that it was seen in
        self.labels: set[str] = set()  # by which it was found
        self.passed_over = 0  # sightings of another track in the same place since it was seen
        self.checked, self.contradicted = -math.inf, 0.0  # when last, and how much
        self.scatter = 1.0  # by how much the errors squared are larger than their sigmas say
        self.votes: Counter = Counter()
        self.voted = frame.stamp  # when the last ones were, or it was first seen
        self.settled: str | None = None  # what it shows, whatever is voted from now on

    @property
    def mean(self) -> np.ndarray:
        return self.estimates[0].mean

    def covariance(self, now: Moment | None = None) -> np.ndarray:
        """Of ``mean``, as odometry has drifted by ``now``; None: as of when it was last seen.
        Measurements that scatter more than their sigmas say widen it, and so does another
        estimate."""
        best, spread = self.estimates[0], max(1.0, self.scatter)
        covariance = best.covariance * spread
        for other in self.estimates[1:]:
            away, odds = other.mean - best.mean, other.odds(best)
            away[3] = math.remainder(away[3], math.tau)
            covariance = (1.0 - odds) * covariance
            covariance += odds * (other.covariance * spread + np.outer(away, away))
        return covariance if now is None else covariance + now.drift(self.moment, best.mean)

    def fix(self) -> Fix:
        """As of when it was last seen."""
        return Fix(self.mean.copy(), self.covariance(), self.moment)

    def reading(self, margin: float) -> str | None:
        """What the votes are for, once that leads by ``margin``."""
        if self.settled is not None:
            return self.settled
        ranked = [*self.votes.most_common(2), (None, 0.0), (None, 0.0)]
        return ranked[0][0] if ranked[0][1] - max(0.0, ranked[1][1]) >= margin else None

    def strayed(self) -> float:
        """How far it is from where it first seemed to be, in sigmas of then. What is longer or
        shorter than the prop it is taken for does not stay where it was."""
        return 0.0 if self.fixed is None else apart(self.mean, self.fixed[0]) / self.fixed[1]

    def update(
        self,
        ways: list[Sighting],
        frame: Frame,
        kind: PropTracker,
        worst: float,
        starts: list[np.ndarray] | None = None,
        afresh: list[Estimate] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Takes in a sighting of a prop of ``kind``, in all the ``ways`` that it may be turned: one
        for each estimate. ``starts`` is where to linearize those first, if not at their means, and
        ``afresh`` what to go from if all that was known is void. Returns what the frame alone says
        of the pose, and its covariance; None, with nothing changed, if the sighting does not fit,
        within ``worst`` [px] RMS, or would put the prop where none can be."""
        if len(ways[0].rays) < 2:
            return None
        elapsed = max(0.0, frame.stamp - self.stamp)
        position = frame.camera.position
        turned = math.dist(position, self.seen_from) / max(0.3, math.dist(self.mean[:3], position))
        same = self.times_seen > 0 and frame.view.camera == self.camera and afresh is None
        own = same * math.exp(-elapsed / OWN_FADE - turned / VIEW_FADE)
        fade = np.full(self.estimates[0].along.shape[1], own)
        fade[:SHARED] = same * math.exp(-elapsed / SHARED_FADE)
        fade[SHARED + kind.offsets :] = 1.0  # how a part hangs stays
        drifted = frame.moment.drift(self.moment, self.mean)
        aged = [
            Estimate(e.mean, e.covariance + drifted, e.along * fade, e.cost)
            for e in afresh or self.estimates
        ]
        rivals, starts = len(aged) > 1, starts or [None] * len(aged)
        scatter = 1.0 if afresh else max(1.0, self.scatter)
        made = []
        for e, seen, start in zip(aged, ways, starts, strict=True):
            anew = afresh is not None or self.times_seen == 0
            new = e.updated(seen, frame, kind, start, rivals, 1.0 - own**2, scatter, anew)
            if new is not None and kind.can_be(new[0].mean, frame):
                made.append((*new, seen))
        # One way round may look better by chance: of the other it is the odds that tell
        if not made or min(fitted.rms for _, fitted, _ in made) > worst:
            return None
        if afresh:
            self._forget()
            self.begun = frame.moment
        best, fitted, seen = min(made, key=lambda m: m[0].cost)
        self.estimates, self.explained = [best], len(seen.rays)
        for other, *_ in made:
            differ = abs(math.remainder(other.mean[3] - best.mean[3], math.tau)) > 0.02
            if other is not best and differ and other.odds(best) > UNLIKELY:
                self.estimates.append(other)
        self.scatter += 0.1 * (fitted.scatter - self.scatter)
        if self.disputes:
            self.supported += len(seen.rays)
            if self.supported >= sum(n for *_, n in self.disputes):
                self.disputes.clear()
        if not self.confirmed:
            self.shown |= seen.things
        self._saw(frame, seen.votes, kind.needs)
        return fitted.alone(best.mean)

    def _saw(self, frame: Frame, votes: Counter, needs: int) -> None:
        stamp, position, axis = self.first
        self.apart = (
            self.apart
            or math.dist(frame.camera.position, position) >= CONFIRM_APART[0]
            or frame.camera.rotation[:, 2] @ axis < math.cos(CONFIRM_APART[1])
        )
        self.stamp, self.moment = max(self.stamp, frame.stamp), frame.moment
        self.camera, self.seen_from = frame.view.camera, frame.camera.position
        self.sightings.append(frame.stamp)
        self.times_seen += 1
        self.passed_over = 0
        self.unseen = max(0.0, self.unseen - FOUND_FASTER * frame.period / LOST_AFTER)
        if votes:
            # Not since it was last seen: a board's openings are in every frame, and hardly ever a
            # picture that tells which are whose
            silent = max(frame.stamp - self.voted, frame.period)
            share = min(SELDOM, silent / VOTE_EVERY) / max(1.0, sum(votes.values()))
            for what, weight in votes.items():
                self.votes[what] += share * weight
            self.voted = max(self.voted, frame.stamp)
        if self.times_seen == CONFIRM_SIGHTINGS:
            spread = float(np.trace(self.covariance()[:2, :2]))
            self.fixed = self.mean.copy(), math.sqrt(spread)
        long_enough = self.stamp - stamp >= (CONFIRM_AFTER if self.apart else CONFIRM_STILL)
        # Where the course map has one it takes one witness less
        enough = self.times_seen >= CONFIRM_SIGHTINGS and len(self.shown) >= needs - self.expected
        self.confirmed = self.confirmed or (long_enough and enough)
        self.lost = self.lost and self.unseen > 0.0

    def fresh(self, since: float) -> int:
        """The sightings since then."""
        return len(self.sightings) - bisect_left(self.sightings, since)

    def missed(self, frame: Frame) -> None:
        if self.kept:
            return
        patience = LOST_AFTER
        if self.expected:
            patience = PATIENCE * (1.0 + math.log2(max(1.0, self.times_seen / CONFIRM_SIGHTINGS)))
        self.unseen = min(1.0, self.unseen + frame.period / patience)
        self.lost = self.lost or self.unseen >= 1.0

    def disputed(self, state: np.ndarray, near: float, seen: int, stamp: float) -> bool:
        """Counts a sighting at ``state``, of so many image coordinates, that does not fit. Whether
        by now those are right, and the track is wrong."""
        if self.disputes:
            last, at, _ = self.disputes[-1]
            if stamp - last > DISPUTE_GAP or apart(state, at) > near:
                self.disputes.clear()
        if not self.disputes:
            self.supported = 0
        self.disputes.append((stamp, state, seen))
        return len(self.disputes) >= DISPUTES and stamp - self.disputes[0][0] >= DISPUTE_AFTER

    def _forget(self) -> None:
        """What was read off it at the wrong place."""
        self.scatter, self.contradicted, self.settled = 1.0, 0.0, None
        self.votes.clear()
        self.disputes.clear()

    def become(self, other: Track) -> None:
        """The same prop as ``other``, which is where it is seen."""
        self.estimates, self.stamp, self.fixed = other.estimates, other.stamp, other.fixed
        self.moment = other.moment
        self.camera, self.seen_from = other.camera, other.seen_from
        self.sightings = deque(
            sorted([*self.sightings, *other.sightings]), maxlen=self.sightings.maxlen
        )
        self.times_seen += other.times_seen
        self.views.extend(other.views)
        self.disputes.clear()
        self.labels |= other.labels
        self.shown |= other.shown
        self.confirmed, self.lost = self.confirmed or other.confirmed, other.lost
        self.unseen, self.scatter, self.passed_over = other.unseen, other.scatter, 0
        self.votes.update(other.votes)
        self.voted = max(self.voted, other.voted)
        self.settled = self.settled or other.settled

    def rebase(self, origin) -> None:
        """Into an odom frame whose origin is at ``origin`` (x, y, yaw) in the present one."""
        turn, shift = rot_z(-origin[2]), np.array([origin[0], origin[1], 0.0])
        self.begun, self.moment = self.begun.rebased(origin), self.moment.rebased(origin)
        for e in self.estimates:
            e.mean = relative(e.mean, origin)
            e.covariance[:3] = turn @ e.covariance[:3]
            e.covariance[:, :3] = e.covariance[:, :3] @ turn.T
            e.along[:3] = turn @ e.along[:3]
        if self.fixed is not None:
            self.fixed = relative(self.fixed[0], origin), self.fixed[1]
        self.seen_from = turn @ (self.seen_from - shift)
        self.disputes.clear()
        for i, (position, sides) in enumerate(self.views):
            self.views[i] = turn @ (position - shift), sides @ turn.T
        stamp, position, axis = self.first
        self.first = (stamp, turn @ (position - shift), turn @ axis)


def expect(states, covariances, outlines, camera: Camera):
    """The boxes that things should be found in, ``outlines`` ``(M, P, 3)`` of props at ``states``
    ``(M, 4)``: the boxes' edges x1, y1, x2, y2 as rays, their variances [px²], the outlines' points
    at them, and which things are ahead of the camera."""
    c, s = np.cos(states[:, 3, None]), np.sin(states[:, 3, None])
    x, y, z = np.moveaxis(outlines, 2, 0)
    offset = np.stack([x * c - y * s, x * s + y * c, z], axis=2)
    seen = (offset + (states[:, None, :3] - camera.position)) @ camera.rotation
    depth = seen[..., 2]
    ahead = (depth > 0.1).all(axis=1)
    depth = np.where(ahead[:, None], depth, 1.0)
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
    return edges, variance, outlines[row, at], ahead


def misfit(edges, variance, frame: Frame, among: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far the edges of the detections ``among`` the frame's are from those expected [sigma²],
    and the variances [px²]."""
    total = variance + np.minimum(frame.sigma[among], 1e4)[:, None] ** 2 + SHIFT_PX**2
    return ((frame.edges[among][:, None] - edges) * frame.camera.focal) ** 2 / total, total


def assign(
    edges, variance, possible, frame: Frame, among: np.ndarray, against=0.0
) -> list[tuple[int, int]]:
    """Pairs the detections ``among`` the frame's with the boxes expected at ``edges``, each at most
    once, likeliest first. ``against`` is what speaks against each pair but the places [chi²]."""
    if len(among) == 0 or not possible.any():
        return []
    off, total = misfit(edges, variance, frame, among)
    near = off.max(axis=2) < GATE**2
    cost = np.where(possible & near, (off + np.log(total)).sum(axis=2) + against, np.inf)
    pairs = []
    for flat in np.argsort(cost, axis=None)[: np.isfinite(cost).sum()]:
        i, m = np.unravel_index(flat, cost.shape)
        if np.isfinite(cost[i, m]):  # neither has found another
            pairs.append((int(among[i]), int(m)))
            cost[i], cost[:, m] = np.inf, np.inf
    return pairs


Found = list[tuple[int, Features, int]]  # detections, each with the thing it is


class PropTracker:
    """The tracks of one kind of prop. Subclasses say what it shows and how a new one is found."""

    name = ""
    labels: frozenset[str]  # that show it
    spacing = 1.0  # [m] two of them are never nearer
    height = (-1.1, 0.7)  # [m] of its origin: expected, and the sigma of that
    limits = (-2.3, 0.2)
    stands = False  # on the floor: its heights are from there, not from the surface
    reach = 4.0  # [m] from where its model does not miss it
    farthest = 20.0
    size = 0.0  # [m] how large the thing is that has keypoints
    turns = True  # it has a yaw
    # It is seen from the front (1), or from both sides (2), and badly along it; 0: from all around
    sides = 0
    # It may be any of its labels, which is voted on: from afar red looks dark, and from close up a
    # model took one picture for the other
    votes_by_label = False
    one_of_each = False  # no two of them that are near each other show the same
    # Sigma of the stretch along each image axis. A width tells how far a prop is turned from facing
    # the camera, but not which way, and nothing near zero. The filter would take it for more than
    # it is: heights and perspective have to tell
    stretch = (0.06, 0.015)
    cut = 3.0  # how many times worse the edges of a box are that the image cuts off
    closest = np.inf  # [m] between two things of the same label on it
    offsets = 4
    # Parts of it that hang loose, and the sigma of how far across it they are from their places [m]
    parts, loose = 0, 0.0
    needs = 1  # how many different things must be seen on it before it is there
    most = 8  # tracks
    views = False  # whether they remember where they were seen from
    # The last one that is known stays, seen or not: its model misses it often, and nothing is
    # better than it
    last_stays = False
    _features: Features

    def __init__(self, numbers: Iterator[int] | None = None):
        self.tracks: list[Track] = []
        self._numbers = numbers or itertools.count(1)

    def features(self, track: Track | None, frame: Frame) -> Features:
        """What ``track``, or a new one, shows from the frame's viewpoint; the first thing is the
        whole of it."""
        return self._features

    def keypoint_px(self, distance: float, focal: float) -> float:
        """The sigma of its keypoints from ``distance`` [m]."""
        return max(KEYPOINT_PX, KEYPOINT_FRACTION * self.size * focal / distance)

    def worst(self, distance: float, focal: float) -> float:
        """The largest RMS error of a good fit from ``distance`` [px]."""
        return math.inf

    def rests(self, frame: Frame) -> tuple[float, float]:
        """The height to expect a new one at, and its sigma."""
        height, sigma = self.height
        return height + self.stands * frame.floor, sigma

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        """Props of this kind in what no track has taken: the state that explains the detections, and
        what these are of it."""
        for d in frame.left(self.labels):
            features = self.features(None, frame)
            state = self.guess(frame, d, features.outline[0])
            if state is not None:
                yield state, [(d, features, 0)]

    def guess(
        self, frame: Frame, d: int, outline: np.ndarray, yaw: float | None = None
    ) -> np.ndarray | None:
        """Where the prop is if detection ``d`` is its ``outline``, turned as the camera looks or by
        ``yaw``: straight through the box's middle, as far away as its size says."""
        camera, edges, whole = frame.camera, frame.edges[d], np.isfinite(frame.sigma[d])
        # The height says more: a width shrinks as the thing turns
        axis = 1 if whole[1] and whole[3] else 0
        if not (whole[axis] and whole[2 + axis]):
            return None
        yaw = frame.heading if yaw is None else yaw
        turned = outline @ rot_z(yaw).T
        depth = np.ptp(turned @ camera.rotation[:, axis]) / (edges[2 + axis] - edges[axis])
        ray = np.array([(edges[0] + edges[2]) / 2.0, (edges[1] + edges[3]) / 2.0, 1.0])
        middle = (turned.max(axis=0) + turned.min(axis=0)) / 2.0
        return np.array([*(camera.position + camera.rotation @ ray * depth - middle), yaw])

    def sighting(self, frame: Frame, state: np.ndarray, found: Found, boxes=None) -> Sighting:
        """The image coordinates of what was ``found`` of a prop at ``state``: how that is turned
        says which points of their outlines the edges of its boxes are at. ``boxes`` are the
        things' as :func:`expect` has them: their edges, and those points."""
        if boxes is None:
            outlines = np.array([features.outline[k] for _, features, k in found])
            states = np.repeat(state[None], len(found), axis=0)
            edges, _, points, _ = expect(
                states, np.zeros((len(found), 4, 4)), outlines, frame.camera
            )
            boxes = edges, points
        distance, facing = self.view(state, frame.camera.position)
        # A view from the side says less, whatever its pixels, and what is shown is read less well from
        # afar
        poor = 1.0 / max(abs(facing), 0.3) if self.sides else 1.0
        clear = min(1.0, self.reach / distance)
        rows, votes = [], Counter()
        for (d, features, k), expected, at in zip(found, *boxes, strict=True):
            thing, first, keypoints = features.things[k], features.offsets[k], frame.keypoints[d]
            if keypoints is not None and thing.keypoints is not None:
                i = np.flatnonzero(keypoints[1] & np.isfinite(thing.keypoints[:, 0]))
                sigma = np.full(2 * len(i), poor * self.keypoint_px(distance, frame.camera.focal))
                own = first + (2 * i[:, None] + (0, 1)).ravel()
                on_prop = np.repeat(thing.keypoints[i], 2, axis=0)
                axis, rays = np.tile((0, 1), len(i)), keypoints[0][i].ravel()
                parts = np.repeat(np.broadcast_to(thing.part, len(thing.keypoints))[i], 2)
                rows.append((on_prop, axis, rays, sigma, own, parts))
            elif thing.middle is not None:
                middle, sigma = self._middle(frame, d, expected)
                on_prop, axis = np.tile(thing.middle, (2, 1)), np.arange(2)
                rows.append((on_prop, axis, middle, sigma, first + axis, np.full(2, thing.part)))
            else:
                whole = np.isfinite(frame.sigma[d])
                e = np.flatnonzero(whole)
                sigma = frame.sigma[d][e] * poor * (1.0 if whole.all() else self.cut)
                parts = np.full(len(e), thing.part if np.ndim(thing.part) == 0 else -1)
                rows.append((at[e], BOX_AXES[e], frame.edges[d][e], sigma, first + e, parts))
            vote = frame.detections[d].label if self.votes_by_label else thing.votes
            if vote is not None:
                votes[vote] += clear * frame.detections[d].score
        columns = rows[0]
        if len(rows) > 1:
            columns = [np.concatenate(column) for column in zip(*rows, strict=True)]
        things = frozenset(int(features.offsets[k]) for _, features, k in found)
        return Sighting(*columns, things, votes)

    def sightings(
        self, track: Track, found: Found, frame: Frame, ways: list[np.ndarray], boxes=None
    ) -> list[Sighting]:
        """What was ``found`` of ``track``, for each of the ``ways`` that it may stand. ``boxes`` are
        its things' if it is the first. All have the same sigmas, or the farthest way would seem the
        likeliest for having the smallest."""
        first = self.sighting(frame, ways[0], found, boxes)
        others = [self.sighting(frame, at, found) for at in ways[1:]]
        return [first, *(replace(seen, sigma=first.sigma) for seen in others)]

    @staticmethod
    def _middle(frame: Frame, d: int, expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The middle of a box, and its sigmas [px]. Where the image cuts the box it is half the
        ``expected`` size from the other edge, and where it cuts both somewhere between."""
        low, high = frame.edges[d][:2], frame.edges[d][2:]
        half = (expected[2:] - expected[:2]) / 2.0
        whole = np.isfinite(frame.sigma[d])
        middle = np.where(
            whole[:2] & ~whole[2:],
            low + half,
            np.where(whole[2:] & ~whole[:2], high - half, (low + high) / 2),
        )
        extent = half * frame.camera.focal
        rough = np.where(whole[:2] | whole[2:], 0.3 * extent, extent)
        return middle, np.where(whole[:2] & whole[2:], frame.sigma[d][:2], np.hypot(BOX_PX, rough))

    def assemble(
        self, frame: Frame, among: np.ndarray, features: Features, loose: float, turns=(0.0,)
    ) -> tuple[np.ndarray, Found] | None:
        """The prop that explains the most of the detections ``among`` the frame's: its state, and
        which things they are. Tries each as each thing of its label, facing the camera or turned by
        ``turns``; from there the others are looked for within about ``loose`` [m]. None if it could
        as well be somewhere else."""
        guesses = [
            self.guess(frame, d, features.outline[k], frame.heading + turn)
            for d in among
            for k in np.flatnonzero(features.codes == frame.codes[d])
            for turn in turns
        ]
        guesses = [g for g in guesses if g is not None]
        if not guesses:
            return None
        n, camera = len(features.things), frame.camera
        near = np.diag([loose**2, loose**2, loose**2, 0.0])
        edges, variance, _, ahead = expect(
            np.repeat(guesses, n, axis=0),
            near[None],
            np.tile(features.outline, (len(guesses), 1, 1)),
            camera,
        )
        same = frame.codes[among][:, None] == features.codes
        off = misfit(edges, variance, frame, among)[0].max(axis=2)
        off = np.where(ahead & np.tile(same, len(guesses)), np.minimum(off, GATE**2), GATE**2)
        cost = off.reshape(len(among), -1, n).min(axis=2).sum(axis=0)
        best = int(cost.argmin())
        bearings = np.array(guesses)[:, :3] - camera.position
        distances = np.linalg.norm(bearings, axis=1)
        bearings /= distances[:, None]

        def aside(i: int) -> np.ndarray:
            return np.linalg.norm(bearings - bearings[i], axis=1) * distances[i]

        # Somewhere else it may explain them nearly as well, within ``loose``: exactly it hardly does
        rivals, left = [], (cost < cost[best] + GATE**2 / 2.0) & (aside(best) > 2.0 * loose)
        while left.any():
            if len(rivals) == RIVALS:
                return None
            rivals.append(int(np.where(left, cost, np.inf).argmin()))
            left &= aside(rivals[-1]) > 2.0 * loose
        made = self._exactly(frame, among, features, same, guesses[best], near)
        if made is None or (rivals and len(made[1]) == 1):
            return None
        others = [self._exactly(frame, among, features, same, guesses[i], near) for i in rivals]
        best, *others = sorted((m for m in (made, *others) if m is not None), key=lambda m: m[2])
        state, found, cost = best
        far = (m[2] for m in others if math.dist(m[0][:3], state[:3]) > loose)
        if min(far, default=math.inf) < cost + GATE**2 / 2.0:
            return None
        # That several fit better there than anywhere else is not enough: two lamps on a wall do so,
        # too, and the wheels of the vehicles that are printed on the board
        if (things := len(found)) > 1:
            own = cost - GATE**2 * (len(among) - things)
            if own > things * (TWO_FIT if things == 2 else MORE_FIT):
                return None
        return state, found

    def _exactly(
        self, frame: Frame, among, features: Features, same, state: np.ndarray, near: np.ndarray
    ) -> tuple[np.ndarray, Found, float] | None:
        """The prop that is about at ``state``, to within ``near``: where exactly, which things on it
        which of the detections ``among`` the frame's are, and how badly it explains these [chi²]."""
        n, camera, covariance, pairs = len(features.things), frame.camera, near, None
        for _ in range(3):
            edges, variance, _, ahead = expect(
                np.repeat(state[None], n, axis=0), covariance[None], features.outline, camera
            )
            before, pairs = pairs, assign(edges, variance, ahead & same, frame, among)
            found = [(d, features, k) for d, k in pairs]
            if not found:
                return None
            if pairs == before:
                break
            seen = self.sighting(frame, state, found)
            fit = solve(seen.points, seen.axis, seen.rays, seen.sigma, camera)
            if fit is None:
                return None
            state, covariance = fit.state, fit.covariance
        edges, variance, _, ahead = expect(
            np.repeat(state[None], n, axis=0), np.zeros((1, 4, 4)), features.outline, camera
        )
        off = misfit(edges, variance, frame, among)[0].max(axis=2)
        off = np.where(ahead & same, np.minimum(off, GATE**2), GATE**2)
        return state, found, float(off.min(axis=1).sum())

    def process(self, frame: Frame) -> list[Measurement]:
        """Measures what the frame shows of these props, and takes note of what it should show and
        does not."""
        measurements = self._follow(frame) if self.tracks else []
        for state, found in self.find(frame):
            if (made := self._take(state, found, frame)) is not None:
                measurements.append(made)
        self._unite(frame)
        self.tracks = [
            t
            for t in self.tracks
            if t.confirmed or not (t.lost or frame.stamp - t.stamp > FORGET_AFTER)
        ]
        return measurements

    def _unite(self, frame: Frame) -> None:
        """Two tracks may turn out to be of one prop, when one started from a view that misled. The
        older keeps its number."""
        for seen in [t for t in self.tracks if t.stamp == frame.stamp]:
            for other in self.tracks:
                if other.stamp == frame.stamp or not self._same(other, seen, frame):
                    continue
                other.passed_over += 1
                if other.passed_over >= PASSED_OVER:
                    stays, goes = sorted((seen, other), key=lambda t: (not t.kept, t.id))
                    if stays is other:
                        stays.become(seen)
                    self.tracks.remove(goes)
                    break

    def _same(self, other: Track, seen: Track, frame: Frame) -> bool:
        """Whether two tracks are of one prop. No two props are nearer than ``spacing``, but where
        odometry may have drifted farther since ``other`` was seen it is their names that tell."""
        away = apart(other.mean, seen.mean)
        near = away < self.spacing
        if not self.votes_by_label:
            return near
        turned_up = self.one_of_each and seen.begun.stamp > other.stamp
        if not near and not turned_up:
            return False
        name, before = seen.reading(CALLED), other.reading(CALLED)
        if near and (name is None or before in (None, name)):
            return True
        if not near and (name is None or name != before):
            return False
        drifted = 3.0 * spread(other.covariance(frame.moment))
        return drifted < 2.0 * self.spacing if near else away < drifted

    def can_be(self, state: np.ndarray, frame: Frame) -> bool:
        """Whether one may be at that height, and be seen from there."""
        (low, high), floor = self.limits, frame.floor
        low, high = (low + floor, high + floor) if self.stands else (max(low, floor), high)
        shown = self.sides != 1 or self.view(state, frame.camera.position)[1] > 0.0
        return low <= state[2] <= high and shown

    def view(self, state: np.ndarray, position: np.ndarray) -> tuple[float, float]:
        """The distance, and the cosine of the angle to the prop's front."""
        x, y, z, yaw = state.tolist()
        x, y, z = position[0] - x, position[1] - y, position[2] - z
        distance = math.sqrt(x * x + y * y + z * z) + 1e-6
        return distance, -(x * math.cos(yaw) + y * math.sin(yaw)) / distance

    def plain(self, track: Track, position: np.ndarray) -> bool:
        """Whether it is hard to miss from there."""
        distance, facing = self.view(track.mean, position)
        return distance < self.reach and (abs(facing) > 0.5 or not self.sides)

    def _near_the_image(self, frame: Frame) -> list[Track]:
        """The tracks that some of may be in the image."""
        camera = frame.camera
        seen = (np.array([t.mean[:3] for t in self.tracks]) - camera.position) @ camera.rotation
        wide, high = np.maximum(-frame.bounds[:2], frame.bounds[2:])
        near = []
        for track, (x, y, z) in zip(self.tracks, seen.tolist(), strict=True):
            variances = track.estimates[0].covariance.diagonal().tolist()
            size = self.features(track, frame).radius + 3.0 * math.sqrt(sum(variances[:3]))
            if max(-z, (abs(x) - wide * z) / 1.5, (abs(y) - high * z) / 1.5) < size:
                near.append(track)
        return near

    def _follow(self, frame: Frame) -> list[Measurement]:
        """Gives every track what the frame shows of it."""
        among = frame.left(self.labels)
        can_miss = not self.labels.isdisjoint(frame.looked_for)
        if (len(among) == 0 and not can_miss) or not (tracks := self._near_the_image(frame)):
            return []
        if not self.turns:
            for track in tracks:
                track.mean[3] = frame.heading
        sets = [self.features(t, frame) for t in tracks]
        counts = [len(s.things) for s in sets]
        first = np.cumsum([0, *counts])
        which = np.repeat(np.arange(len(sets)), counts)
        states = np.array([t.mean for t in tracks])
        covariances = np.array([t.covariance(frame.moment) for t in tracks])
        edges, variance, points, ahead = expect(
            states[which],
            covariances[which],
            np.concatenate([s.outline for s in sets]),
            frame.camera,
        )
        views = [self.view(state, frame.camera.position) for state in states]
        if self.sides == 1:
            ahead &= np.array([facing > 0.2 for _, facing in views])[which]
        # A prop that is not known well enough to tell its things apart is put together from
        # scratch, by find()
        distances = np.array([distance for distance, _ in views])[which]
        blur = np.sqrt(variance.max(axis=1)) * distances
        possible = ahead & (3.0 * blur < self.closest * frame.camera.focal)
        # A picture that was taken for the one next to it is farther aside than how its panel hangs
        hung = np.concatenate([s.loose for s in sets])
        aside = 1.3 / GATE * self.loose * frame.camera.focal / distances[hung]
        variance[hung, ::2] += aside[:, None] ** 2
        shown = np.concatenate([s.codes for s in sets])
        alike = self.votes_by_label | (frame.codes[among][:, None] == shown)
        against = 0.0
        if self.votes_by_label:
            # Which of two it is that stand no farther apart than that, only the name can tell
            unsure = 3.0 * blur > 2.0 * self.spacing * frame.camera.focal
            misnamed = self._misnamed(tracks, frame, among)[:, which]
            against = np.where(misnamed, np.where(unsure, np.inf, MISCALLED), 0.0)
        alike = alike & self.as_large(edges, frame, among)
        pairs = assign(edges, variance, possible & alike, frame, among, against)

        measurements, updated = [], set()
        for t, track in enumerate(tracks):
            its = [(d, m) for d, m in pairs if which[m] == t]
            if not its or self._unexplained(frame, among, edges[first[t]]) > 2 * len(its):
                continue
            found = [(d, sets[t], m - first[t]) for d, m in its]
            things = [m for _, m in its]
            boxes = edges[things], points[things]
            states = self._contradiction(track, found, frame, boxes) if self.sides else None
            if states is None:
                made = self._measure(track, found, frame, boxes=boxes)
            else:
                made = self._measure(track, found, frame, states, afresh=True)
            if made is not None:
                measurements.append(made)
                updated.add(t)

        # Not found, with all of it well inside the image and near enough
        if can_miss:
            whole = first[:-1]
            margin = MISSED * np.sqrt(variance[whole]) / frame.camera.focal * (1, 1, -1, -1)
            within = (edges[whole] - margin - frame.bounds) * (1, 1, -1, -1) > 0.0
            clear = ahead[whole] & within.all(axis=1)
            only = self.last_stays and sum(t.confirmed and not t.lost for t in self.tracks) == 1
            for t, track in enumerate(tracks):
                if t in updated or not clear[t] or (only and track.confirmed):
                    continue
                # A network that never found it cannot miss it
                found_so = not track.labels.isdisjoint(frame.looked_for)
                if found_so and self.plain(track, frame.camera.position):
                    track.missed(frame)
        return measurements

    def as_large(self, edges: np.ndarray, frame: Frame, among: np.ndarray) -> np.ndarray:
        """Which of the detections ``among`` the frame's may be of which of the things that are
        expected in boxes with these ``edges``, as large as they are."""
        return np.ones((len(among), len(edges)), dtype=bool)

    def _misnamed(self, tracks: list[Track], frame: Frame, among: np.ndarray) -> np.ndarray:
        """Which of the detections are called otherwise than which of the tracks surely was."""
        names = [track.reading(CALLED) for track in tracks]
        labels = [frame.detections[d].label for d in among]
        misnamed = [[name not in (None, label) for name in names] for label in labels]
        return np.reshape(misnamed, (len(among), len(tracks)))

    def _unexplained(self, frame: Frame, among: np.ndarray, whole: np.ndarray) -> int:
        """How many detections there are inside the prop's outline, where it has several of a kind.
        If it explains few of them it is a step to the side of where they are."""
        if self.closest == np.inf:
            return 0
        middles = (frame.edges[among][:, :2] + frame.edges[among][:, 2:]) / 2.0
        return int(((middles > whole[:2]) & (middles < whole[2:])).all(axis=1).sum())

    def _contradiction(
        self, track: Track, found: Found, frame: Frame, boxes
    ) -> list[np.ndarray] | None:
        """How a flat prop is turned after all, if frames kept saying so by themselves: once it was
        taken to be turned the other way it bends every sighting to that."""
        late = frame.stamp - track.checked > CHECK_EVERY
        if track.kept or not late or len(found) < CHECK_THINGS:
            return None
        track.checked = frame.stamp
        seen = self.sighting(frame, track.mean, found, boxes)
        fit = solve(seen.points, seen.axis, seen.rays, seen.sigma, frame.camera)
        if fit is None:
            return None
        states = [fit.state] if fit.other is None else [fit.state, fit.other]
        sigma = math.sqrt(fit.covariance[3, 3] + track.covariance(frame.moment)[3, 3])
        most = CONTRADICTED + 2.0 * sigma
        against = [abs(wrap(state[3] - track.mean[3])) > most for state in states]
        # Half a one if it is the less likely of the two ways
        track.contradicted += -1.0 if not against[0] else 1.0 if all(against) else 0.5
        track.contradicted = max(0.0, track.contradicted)
        return self._both_ways(fit.state, frame) if track.contradicted >= CONTRADICTIONS else None

    def _both_ways(self, state: np.ndarray, frame: Frame) -> list[np.ndarray]:
        """``state`` and, if the prop is flat, the way it looks nearly the same: turned as far to the
        other side of the line of sight. One that seems to face the camera may be turned a little
        either way."""
        if not self.sides:
            return [state]
        x, y = state[:2] - frame.camera.position[:2]
        towards = math.atan2(y, x)
        if math.cos(state[3] - towards) < 0.0:
            towards += math.pi
        turned = math.remainder(state[3] - towards, math.tau)
        turned = math.copysign(max(SQUARE, abs(turned)), turned)
        return [np.array([*state[:3], wrap(towards + turn)]) for turn in (turned, -turned)]

    def _anywhere(self, states: list[np.ndarray], frame: Frame) -> list[Estimate]:
        """To start from: turned as in ``states``, each to its side, with no more known than that it
        is in view."""
        level = 0.5 * float(np.linalg.norm(states[0][:3] - frame.camera.position)) + 1.0
        height, spread = self.rests(frame)
        turn = 1.5 if self.turns else 1e-3
        if len(states) > 1:
            turn = abs(wrap(states[1][3] - states[0][3])) / 2.0
        around = np.diag(np.square((level, level, spread, turn)))
        along = np.zeros((4, SHARED + self.offsets + self.parts))
        return [Estimate(np.array((*s[:2], height, s[3])), around, along) for s in states]

    def _measure(
        self,
        track: Track,
        found: Found,
        frame: Frame,
        starts: list[np.ndarray] | None = None,
        afresh: bool = False,
        boxes=None,
    ) -> Measurement | None:
        """Gives ``track`` what was ``found`` of it. With ``afresh`` it goes from ``starts`` and
        forgets all that it knew, unless that does not fit either."""
        ways = starts or [e.mean for e in track.estimates]
        distance = self.view(ways[0], frame.camera.position)[0]
        worst = self.worst(distance, frame.camera.focal) * (FOLLOWED if track.confirmed else 1.0)
        unknown = self._anywhere(ways, frame) if afresh else None
        seen = self.sightings(track, found, frame, ways, boxes)
        alone = track.update(seen, frame, self, worst, starts, unknown)
        if alone is None:
            return None
        its = [d for d, *_ in found]
        for d in its:
            frame.free[d] = False
        track.labels.update(frame.detections[d].label for d in its)
        if self.views:
            self._remember(track, frame, its[0])
        return Measurement(self.name, track.id, *alone, tuple(frame.index[d] for d in its))

    def _remember(self, track: Track, frame: Frame, d: int) -> None:
        at = frame.camera.position
        if not track.views or math.dist(track.views[-1][0], at) > VIEWS_APART:
            track.views.append((at, frame.sides(d)))

    def _take(self, state: np.ndarray, found: Found, frame: Frame) -> Measurement | None:
        """A sighting that fits no track: something new, or a prop that is not where it was thought
        to be. Seen from afar one seems metres nearer than it is, and its track must not stay behind
        as a ghost."""
        distance = float(np.linalg.norm(state[:3] - frame.camera.position))
        if not self.can_be(state, frame) or distance > self.farthest:
            return None
        states = self._both_ways(state, frame)
        track = min(self.tracks, key=lambda t: apart(t.mean, state), default=None)
        if track is not None and apart(track.mean, state) < self.spacing:
            made, taken = None, track.stamp == frame.stamp
            if not taken:
                if not self.turns:
                    track.mean[3] = state[3]
                # Each estimate as it is turned
                starts = [
                    min(states, key=lambda s: abs(wrap(s[3] - e.mean[3]))) for e in track.estimates
                ]
                made = self._measure(track, found, frame, starts)
            # From farther away than its model works well it says nothing against a nearer look. Nor if
            # the track explains as much of this frame
            if made is None and distance < self.reach:
                seen = len(self.sighting(frame, state, found).rays)
                if (not taken or seen > track.explained) and track.disputed(
                    state, self.spacing / 3.0, seen, frame.stamp
                ):
                    made = self._measure(track, found, frame, states, afresh=True)
            return made
        track = Track(next(self._numbers), self._anywhere(states, frame), frame)
        made = self._measure(track, found, frame, states)
        unsure = math.sqrt(np.trace(track.covariance()[:2, :2]))
        if made is None or unsure > 0.4 * distance + 0.2:
            return None
        self.tracks.append(track)
        if len(self.tracks) > self.most:

            def worth(t: Track) -> tuple:
                return t.kept, t.confirmed and not t.lost, t.times_seen, t.stamp

            self.tracks.remove(min(self.tracks, key=worth))
        return made
