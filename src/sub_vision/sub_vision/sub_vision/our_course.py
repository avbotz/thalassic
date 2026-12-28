"""Which tracks are our course's: the next course has the same props."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sub_vision.course import Pose
from sub_vision.drift import Fix
from sub_vision.laid_map import LaidMap
from sub_vision.pose import apart, in_frame
from sub_vision.track import Track

REMAKE_AFTER = 0.2  # [s]
MOVED = 0.01  # [m]
TAKE_OVER_AFTER = 3.0  # [s]
TAKE_OVER_MARGIN = 1.0  # [m]
GIVE_UP_AFTER = 5.0  # [s]
# The next course is a lane to the side: a metre aside counts for more than one ahead
AHEAD = 0.33
BEHIND = 2.0
MAX_EVIDENCE = 4.0  # [m]
MAX_OFF_THE_MAP = 6.0  # [m]
CLEAR_VOTE_LEAD = 3.0


@dataclass(frozen=True)
class NamedProp:
    track: Track
    fix: Fix
    labels: dict[str, str] = field(default_factory=dict)
    own_id: int | None = None

    @property
    def id(self) -> int:
        return self.track.id if self.own_id is None else self.own_id


class Choices:
    def __init__(self):
        self._held: dict[str, Track] = {}

    def pick(
        self,
        name: str,
        tracks: Iterable[Track],
        off: Callable[[Track], float],
        stamp: float,
        across: float = 0.0,
    ) -> Track | None:
        """The last one stays unless another is clearly better, or it is lost."""
        tracks = list(tracks)
        sure = [(off(t), t) for t in tracks if t.confirmed and not t.lost]
        sure = [(miss, t) for miss, t in sure if miss < math.inf]
        held = self._held.get(name)
        if held in tracks and (not held.lost or stamp - held.stamp < GIVE_UP_AFTER):
            worst = off(held) - TAKE_OVER_MARGIN

            def may_follow(miss: float, track: Track) -> bool:
                is_better = miss < worst and track.age > TAKE_OVER_AFTER
                is_part_of_it = held.lost and apart(track.mean, held.mean) < across
                return track is held or is_better or is_part_of_it

            sure = [(miss, t) for miss, t in sure if may_follow(miss, t)]
        if not sure:
            return None
        self._held[name] = min(sure, key=lambda s: s[0])[1]
        return self._held[name]


def off_the_map(track: Track, place: np.ndarray, sigma: float) -> float:
    miss = apart(track.mean, place)
    return math.inf if miss > MAX_OFF_THE_MAP else miss - min(2.0 * sigma, track.doublings)


@dataclass(frozen=True)
class OurCourse:
    entrance: tuple[float, float, float]  # x, y and yaw onwards, in odom
    laid_map: LaidMap
    choices: Choices
    stamp: float  # [s]
    now: float  # [s]

    @property
    def places(self) -> dict[str, Pose]:
        return self.laid_map.places

    def sigma_of(self, name: str) -> float:
        return self.laid_map.course_map.sigma_of(name)

    def ahead(self, place: np.ndarray) -> float:
        return in_frame(self.entrance, place)[0]

    def off(self, name: str, track: Track) -> float:
        if name in self.places:
            place, _ = self.places[name]
            return off_the_map(track, place, self.sigma_of(name))
        return self.off_the_lane(track)

    def off_the_lane(self, track: Track) -> float:
        ahead, aside = in_frame(self.entrance, track.mean)
        off = abs(aside) + AHEAD * abs(ahead) + BEHIND * max(0.0, -ahead)
        return off - min(MAX_EVIDENCE, track.doublings)

    def ours(self, name: str, tracks: Iterable[Track], across: float = 0.0) -> Track | None:
        return self.choices.pick(name, tracks, lambda t: self.off(name, t), self.stamp, across)


@dataclass(frozen=True)
class _Made:
    numbers: list[int]
    given: tuple
    times_seen: int
    at: float  # [s]
    places: list[list[float]]
    result: Any


class UntilMoved:
    def __init__(self):
        self._last: _Made | None = None

    def get(self, now: float, tracks: list[Track], given: tuple, make: Callable[[], Any]) -> Any:
        numbers, times_seen = [t.id for t in tracks], sum(t.times_seen for t in tracks)
        places = [t.mean[:3].tolist() for t in tracks]
        last = self._last
        if (
            last is not None
            and (last.numbers, last.given) == (numbers, given)
            and (times_seen == last.times_seen or now - last.at < REMAKE_AFTER)
            and all(math.dist(a, b) < MOVED for a, b in zip(last.places, places, strict=True))
        ):
            return last.result
        self._last = _Made(numbers, given, times_seen, now, places, make())
        return self._last.result

    def forget(self) -> None:
        self._last = None


def by_picture(tracks: Iterable[Track]) -> dict[str, Track]:
    found: dict[str, Track] = {}
    unclear: set[str] = set()
    for track in sorted(tracks, key=lambda t: -t.votes.most):
        if not track.confirmed or track.lost:
            continue
        if (art := track.votes.reading(CLEAR_VOTE_LEAD)) is None:
            continue
        first = found.setdefault(art, track)
        if (
            first is not track
            and first.votes.counts[art] - track.votes.counts[art] < CLEAR_VOTE_LEAD
        ):
            unclear.add(art)
    return {art: track for art, track in found.items() if art not in unclear}
