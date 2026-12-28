"""The bins: the pictures in the crates' bottoms, and which crate is which."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator
from dataclasses import replace

import numpy as np

from sub_description.game import Game
from sub_vision.course import UNKNOWN_YAW_SIGMA
from sub_vision.drift import Fix, latest
from sub_vision.frame import Features, Found, Frame, Sighting, Thing, disc
from sub_vision.lying import Lying
from sub_vision.our_course import NamedProp, OurCourse, UntilMoved, off_the_map
from sub_vision.pipeline import Pipeline, YawAndSigma
from sub_vision.pose import apart, rot_z
from sub_vision.track import CONFIRM_SIGHTINGS, Track

MAX_PICTURES_APART = 1.3  # [m]
MAPPED_HEIGHT_SIGMA = 0.08  # [m]
UNMAPPED_NAME_COST = 4.0  # [chi²]
SURE_VOTES = 6.0


class Crates(Lying):
    spacing = 0.3
    height_limits = (-0.15, 1.35)
    reach = 1.5
    turns = False
    votes_by_label = True
    most = 16

    def __init__(self, game: Game, numbers: Iterator[int]):
        super().__init__(numbers)
        heights = [crate.picture for crate in game.crates]
        self.above_feet, self.above_feet_sigma = float(np.mean(heights)), float(np.std(heights))
        self.labels = frozenset(role.bin for role in game.roles.values())
        bins = game.props["bins"]
        size = np.mean([(w + h) / 2.0 for *_, w, h in game.art["bins"].values()]) * bins["image"]
        self._half_picture, self._half_opening = float(size) / 2.0, bins["opening"] / 2.0
        self.wall = float(np.mean([crate.rim - crate.picture for crate in game.crates]))
        outline = disc((0.0, 0.0, 0.0), size)
        self._features = Features([Thing(min(self.labels), outline, middle=np.zeros(3))], [0])

    def sighting(self, frame: Frame, state: np.ndarray, found: Found) -> Sighting:
        """A crate's wall hides the near side of its picture, which moves the middle away."""
        seen = super().sighting(frame, state, found)
        x, y, z = (state[:3] - frame.camera.position).tolist()
        aside, above_rim = math.hypot(x, y), -z - self.wall
        if above_rim < 0.05:
            return seen
        shown = self._half_opening * -z / above_rim
        hidden = self._half_picture - shown + aside * self.wall / above_rim
        if hidden <= 0.0:
            return seen
        hidden = min(hidden, self._half_picture)
        away = rot_z(-state[3]) @ (x / aside, y / aside, 0.0)
        unsure = hidden / 3.0 * frame.camera.focal / -z
        return replace(
            seen,
            points=seen.points + hidden / 2.0 * away,
            sigma=np.hypot(seen.sigma, unsure),
        )


class Bins:
    def __init__(self, game: Game, crates: Crates, numbers: Iterator[int]):
        self._game, self._crates = game, crates
        self._pipeline = Pipeline(game.crates, numbers)
        self._made = UntilMoved()
        self._id_of: dict[str, int] = {}

    def rebase(self, origin: tuple[float, float, float]) -> None:
        self._pipeline.rebase(origin)
        self._made.forget()

    def find(self, course: OurCourse, floor: float) -> dict[str, NamedProp]:
        off = self._off(course)
        tracks = self._crates.tracks
        nearest = course.choices.pick("bins", tracks, off, course.stamp, across=MAX_PICTURES_APART)
        if nearest is None:
            return {}
        pictures = [
            t
            for t in tracks
            if t.times_seen > 1
            and not t.lost
            and apart(t.mean, nearest.mean) < 2.0 * MAX_PICTURES_APART
        ]
        by_role, are_placed = self._crates_of(pictures, course, floor)
        named: dict[str, NamedProp] = {}
        for role, crates in by_role.items():
            if len(crates) > 2:
                crates = sorted(crates, key=lambda c: -c.track.times_seen)[:2]
            names = self._names(role, crates, are_placed, course)
            for name, crate in zip(names, crates, strict=False):
                self._id_of[name], named[name] = crate.id, crate
        return named

    def maybe_one(self, course: OurCourse) -> Track | None:
        off = self._off(course)
        tracks = (t for t in self._crates.tracks if not t.lost and off(t) < math.inf)
        return max(tracks, key=lambda t: (t.times_seen, t.stamp), default=None)

    def _off(self, course: OurCourse) -> Callable[[Track], float]:
        mapped = course.laid_map.places_of("bin")
        if not mapped:
            return course.off_the_lane
        middle = np.mean([pose for pose, _ in mapped.values()], axis=0)
        sigma = max(map(course.sigma_of, mapped))
        return lambda track: off_the_map(track, middle, sigma)

    def _crates_of(
        self, pictures: list[Track], course: OurCourse, floor: float
    ) -> tuple[dict[str, list[NamedProp]], bool]:
        yaw = self._mapped_yaw(course)

        def place() -> tuple:
            now = latest(t.moment for t in pictures)
            return *self._pipeline.place(pictures, floor, now, yaw), now

        placed, shown, now = self._made.get(course.now, pictures, (floor, yaw), place)
        by_role: dict[str, list[NamedProp]] = {role: [] for role in self._game.roles}
        for crate in placed:
            track = crate.track
            if track is None or track.times_seen < CONFIRM_SIGHTINGS:
                track = max((c.track for c in placed if c.track), key=lambda t: t.times_seen)
            fix = Fix(crate.pose, crate.covariance, now)
            role = self._game.role_of[crate.crate.art]
            by_role[role].append(NamedProp(track, fix, {"which": "known"}, crate.id))
        if not placed:
            for track in pictures:
                art = shown.get(track.id, track.votes.reading(SURE_VOTES))
                if track.confirmed and art is not None:
                    alone = NamedProp(track, self._rim_of(track, course.entrance[2]))
                    by_role[self._game.role_of[art]].append(alone)
        return by_role, bool(placed)

    def _mapped_yaw(self, course: OurCourse) -> YawAndSigma | None:
        mapped = course.laid_map.places_of("bin")
        if not mapped:
            return None
        name = next((name for name in mapped if name in self._id_of), next(iter(mapped)))
        pose, covariance = mapped[name]
        sigma = round(math.sqrt(covariance[3, 3]), 1)
        return (round(float(pose[3]), 1), sigma) if sigma < UNKNOWN_YAW_SIGMA else None

    def _rim_of(self, track: Track, yaw: float) -> Fix:
        pose = track.mean + np.array([0.0, 0.0, self._crates.wall, 0.0])
        covariance = track.covariance()
        pose[3], covariance[3, 3] = yaw, UNKNOWN_YAW_SIGMA**2
        return Fix(pose, covariance, track.moment)

    def _names(
        self, role: str, crates: list[NamedProp], are_placed: bool, course: OurCourse
    ) -> tuple[str, ...]:
        """Of one alone it is a guess, which the mission waits out."""
        name_of = {number: name for name, number in self._id_of.items()}
        is_sure = are_placed and len(crates) == 2

        def against(names: tuple[str, ...]) -> tuple:
            pairs = list(zip(names, crates, strict=False))
            off_the_map = sum(self._off_its_place(crate, name, course) for name, crate in pairs)
            renamed = sum(name_of.get(crate.id, name) != name for name, crate in pairs)
            taken = sum(self._id_of.get(name, crate.id) != crate.id for name, crate in pairs)
            return is_sure and off_the_map, renamed, taken, off_the_map

        return min(itertools.permutations((f"bin_{role}_1", f"bin_{role}_2")), key=against)

    @staticmethod
    def _off_its_place(crate: NamedProp, name: str, course: OurCourse) -> float:
        if name not in course.places:
            return UNMAPPED_NAME_COST
        (place, _), fix = course.places[name], crate.fix
        # Not by how sure the map's place is: their heights would say too much
        aside = apart(fix.pose, place) / course.sigma_of(name)
        higher = fix.pose[2] - place[2]
        return aside**2 + higher**2 / (fix.covariance[2, 2] + MAPPED_HEIGHT_SIGMA**2)
