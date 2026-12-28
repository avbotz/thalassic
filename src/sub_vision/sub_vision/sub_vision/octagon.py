"""The octagon, and its hanging pictures, tracked as points."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import replace

import numpy as np

from sub_description.game import Game
from sub_vision.course import UNKNOWN_YAW_SIGMA, Pose
from sub_vision.drift import Fix, Moment, latest
from sub_vision.estimate import LastingErrors
from sub_vision.frame import (
    BOX_FRACTION,
    BOX_PX,
    Features,
    Found,
    Frame,
    Sighting,
    Thing,
    codes,
    diamond,
)
from sub_vision.gate import Gates
from sub_vision.our_course import NamedProp, OurCourse, UntilMoved, by_picture
from sub_vision.pose import apart, in_frame, mean_angle, wrap
from sub_vision.table import Tables
from sub_vision.track import Track
from sub_vision.tracker import PropTracker

HEIGHT_SIGMA = 0.06  # [m]
GATE_PICTURES_WITHIN = 3.0  # [m]
SIDE_SIGMA = 0.06  # [m]
TABLE_SIGMA = 0.25  # [m]
WIDTH_SIGMA = 0.05
MIN_FACING = 0.2  # cosine of the most oblique view
OBLIQUE_COST = 50.0  # [chi²]
MAX_WIDTH_COST = 9.0  # [chi²]
MAX_FREE_SIDE_ERROR = 0.35
MAX_ORDER_ERROR = 0.4  # [rad]
KNOWN_YAW_SIGMA = 0.1  # [rad]
MIDDLE_HEIGHT_SIGMA = 0.01  # [m]
MARGIN = 0.5  # [m]
_STEPS = np.arange(-12, 13)
GRID = np.stack(np.meshgrid(_STEPS, _STEPS), axis=2).reshape(-1, 2) / _STEPS[-1]


class Hangings(PropTracker):
    """The gate's pictures, printed larger, one to a square, just under the surface."""

    spacing = 1.0
    height_limits = (-0.6, 0.0)
    reach = 3.0
    turns = False
    votes_by_label = True
    # Which way they face is not in the state, only how much narrower it makes them
    errors = LastingErrors(stretch=(0.25, 0.04))
    remembers_views = True

    def __init__(self, game: Game, gates: Gates, numbers: Iterator[int]):
        super().__init__(numbers)
        self._gates = gates
        picture, arts = game.props["octagon"]["picture"], game.art["octagon"]
        self._partner = {}
        for role in game.roles.values():
            self._partner |= dict(zip(role.images, role.images[::-1], strict=True))
        self.labels = frozenset(arts)
        self.shapes = {art: width / height for art, (_, _, width, height) in arts.items()}
        _, up, width, height = np.mean(list(arts.values()), axis=0) * picture["size"]
        self.height, self._half = (picture["z"], HEIGHT_SIGMA), width / 2.0
        outline = diamond((0.0, 0.0, up), width, height)
        self._features = Features([Thing(next(iter(arts)), outline)], [0])
        # As large in the image, one of the gate's is this much nearer
        share = np.mean([h for *_, h in game.art["gate"].values()])
        self._gate_scale = share * np.ptp(gates.panels["left"][:, 2]) / height

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        position = frame.camera.position
        for state, found in super().find(frame):
            [(d, *_)] = found
            distance = float(np.linalg.norm(state[:3] - position))
            if (
                abs(state[2] - self.height[0]) < 0.12 + 0.03 * distance
                and self._is_alone(frame, d)
                and not self._gates.release.is_near(state)
                and not self.is_on_a_gate(state, position)
            ):
                yield state, found

    def sighting(self, frame: Frame, state: np.ndarray, found: Found) -> Sighting:
        """Seen from below and aside its near side reaches higher and its far side lower."""
        seen = super().sighting(frame, state, found)
        [(d, *_)] = found
        x1, y1, x2, y2 = frame.edges[d].tolist()
        narrow = (x2 - x1) / (y2 - y1) / self.shapes[frame.detections[d].label]
        depth = float((state[:3] - frame.camera.position) @ frame.camera.rotation[:, 2])
        middle, aside = (y1 + y2) / 2.0, math.sqrt(max(0.0, 1.0 - narrow**2))
        more = (seen.axis == 1) * abs(middle) * self._half * aside / max(depth, 0.1)
        return replace(
            seen,
            rays=seen.rays - np.sign(seen.rays - middle) * more / 2.0,
            sigma=np.hypot(seen.sigma, more / 3.0 * frame.camera.focal),
        )

    def is_hard_to_miss(self, track: Track, position: np.ndarray) -> bool:
        """They are blank from behind."""
        ours, now = track.seen_from[:2] - track.mean[:2], position[:2] - track.mean[:2]
        is_facing = float(ours @ now) > 0.5 * float(np.hypot(*ours) * np.hypot(*now))
        return is_facing and super().is_hard_to_miss(track, position)

    def _remember_view(self, track: Track, frame: Frame, d: int) -> None:
        if np.isfinite(frame.sigma[d]).all():
            super()._remember_view(track, frame, d)

    def _is_alone(self, frame: Frame, d: int) -> bool:
        partner = codes([self._partner[frame.detections[d].label]])
        box, others = frame.edges[d], frame.edges[frame.codes == partner]
        away = np.hypot(*((others[:, :2] + others[:, 2:] - box[:2] - box[2:]) / 2.0).T)
        return bool((away > 2.0 * (box[3] - box[1])).all())

    def is_on_a_gate(self, state: np.ndarray, seen_from: np.ndarray | None = None) -> bool:
        places = [state[:2]]
        if seen_from is not None:
            places.append(seen_from[:2] + self._gate_scale * (state[:2] - seen_from[:2]))
        gates = [g.mean for g in self._gates.tracks if g.kept or self._gates.roles_on(g)]
        return any(apart(gate, place) < GATE_PICTURES_WITHIN for gate in gates for place in places)


def fit_octagon(
    pictures: list[Track], shapes: list[float], table: Pose | None, radius: float, now: Moment
) -> Pose:
    """By weighing places: pictures are ``radius`` from it and face it, the table is under it."""
    if not pictures:
        return table[0][:2], _around(table)
    middle, reach = np.mean([p.mean[:2] for p in pictures], axis=0), 1.3 * radius
    for _ in range(2):
        places = middle + reach * GRID
        misfit = sum(
            _misfit(p, p.covariance(now), shape, places, radius)
            for p, shape in zip(pictures, shapes, strict=True)
        )
        if table is not None:
            off = places - table[0][:2]
            misfit += np.einsum("ni,ij,nj->n", off, np.linalg.inv(_around(table)), off)
        odds = np.exp((misfit.min() - misfit) / 2.0)
        odds /= odds.sum()
        middle = odds @ places
        covariance = (places - middle).T @ (odds[:, None] * (places - middle))
        reach = min(reach, 3.0 * math.sqrt(np.trace(covariance)) + 0.1)
    covariance += SIDE_SIGMA**2 / len(pictures) * np.eye(2)
    if len(pictures) > 1:
        # All have drifted alike since: only a table seen later tells of that
        share = np.eye(2)
        if table is not None:
            share -= covariance @ np.linalg.inv(_around(table))
        drifted = now.drift(latest(p.moment for p in pictures), middle)[:2, :2]
        covariance += (1.0 - 1.0 / len(pictures)) * share @ drifted @ share.T
    return middle, covariance


def _around(table: Pose) -> np.ndarray:
    return table[1][:2, :2] + TABLE_SIGMA**2 * np.eye(2)


def _misfit(
    picture: Track, own: np.ndarray, shape: float, places: np.ndarray, radius: float
) -> np.ndarray:
    """How narrow it looked tells how far it is turned, not to which side."""
    away = places - picture.mean[:2]
    distance = np.maximum(np.hypot(*away.T), 1e-3)
    faces = away / distance[:, None]
    variance = np.einsum("ni,ij,nj->n", faces, own[:2, :2], faces) + SIDE_SIGMA**2
    misfit = (distance - radius) ** 2 / variance
    viewpoints = [at for at, _ in picture.views] or [picture.seen_from]
    towards = np.array(viewpoints)[:, :2] - picture.mean[:2]
    towards /= np.maximum(np.linalg.norm(towards, axis=1, keepdims=True), 1e-6)
    narrower = faces @ towards.T
    misfit[narrower.min(axis=1) < MIN_FACING] += OBLIQUE_COST
    if picture.views:
        left, top, right, bottom = np.moveaxis(np.array([s for _, s in picture.views]), 1, 0)
        wide, high = np.linalg.norm(right - left, axis=1), np.linalg.norm(bottom - top, axis=1)
        sigma = math.sqrt(2.0) * (BOX_PX / high + BOX_FRACTION) + WIDTH_SIGMA
        off = np.minimum(((wide / (shape * high) - narrower) / sigma) ** 2, MAX_WIDTH_COST)
        # A detector's errors are much the same in every view
        misfit += off.mean(axis=1) * min(2, len(picture.views))
    return misfit


def last_picture(
    middle: np.ndarray, pictures: Mapping[str, np.ndarray], octagon: dict
) -> tuple[str, np.ndarray] | None:
    """The only one unseen, and its ``[x, y, z, yaw]``: it hangs at the side left free."""
    missing = set(octagon["pictures"]) - pictures.keys()
    if len(missing) != 1:
        return None
    towards = np.array([at - middle for at in pictures.values()])
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)
    free = -towards.sum(axis=0)
    if not 1.0 - MAX_FREE_SIDE_ERROR < np.hypot(*free) < 1.0 + MAX_FREE_SIDE_ERROR:
        return None
    yaw = math.atan2(free[1], free[0])
    at = middle + octagon["radius"] * np.array([math.cos(yaw), math.sin(yaw)])
    return missing.pop(), np.array([*at, octagon["picture"]["z"], yaw])


def octagon_yaw(middle: np.ndarray, pictures: Mapping[str, np.ndarray], order: list[str]) -> float:
    turns = []
    for i, art in enumerate(order):
        if art in pictures:
            x, y = pictures[art][:2] - middle[:2]
            turns.append(math.atan2(y, x) - i * 2.0 * math.pi / len(order))
    mean = mean_angle(turns)
    return wrap(mean if np.abs(wrap(np.array(turns) - mean)).max() < MAX_ORDER_ERROR else turns[0])


class Octagon:
    def __init__(self, game: Game, hangings: Hangings, tables: Tables, numbers: Iterator[int]):
        self._game, self._hangings, self._tables = game, hangings, tables
        self._numbers = numbers
        self._spec = game.props["octagon"]
        self._made = UntilMoved()
        self._id = 0
        self._middle: tuple[float, float] | None = None

    def rebase(self, origin: tuple[float, float, float]) -> None:
        self._made.forget()
        if self._middle is not None:
            self._middle = in_frame(origin, self._middle)

    def find(self, course: OurCourse) -> tuple[dict[str, NamedProp], Track | None]:
        pictures, table = self._parts(course)
        tracks = [*pictures.values(), *([] if table is None else [table])]
        if not tracks:
            return {}, None
        middle, covariance, now = self._made.get(
            course.now, tracks, (), lambda: self._fit(tracks, pictures, table)
        )
        if self._middle is None or apart(self._middle, middle) > self._spec["radius"]:
            self._id = next(self._numbers)
        self._middle = tuple(middle.tolist())

        places = {art: track.mean[:2] for art, track in pictures.items()}
        is_turn_known = len(pictures) >= 2
        yaw = course.entrance[2]
        if is_turn_known:
            yaw = octagon_yaw(middle, places, self._spec["pictures"])
        yaw_sigma = KNOWN_YAW_SIGMA if is_turn_known else UNKNOWN_YAW_SIGMA
        full = np.diag([0.0, 0.0, MIDDLE_HEIGHT_SIGMA**2, yaw_sigma**2])
        full[:2, :2] = covariance
        newest = max(tracks, key=lambda t: t.stamp)
        labels = {"yaw": "known"} if is_turn_known else {}
        fix = Fix(np.array([*middle, 0.0, yaw]), full, now)
        named = {"octagon": NamedProp(newest, fix, labels, self._id)}
        for art, track in pictures.items():
            named[self._name_of(art)] = _facing(track, middle, covariance)
        if (last := last_picture(middle, places, self._spec)) is not None:
            art, pose = last
            around = np.diag([SIDE_SIGMA**2, SIDE_SIGMA**2, HEIGHT_SIGMA**2, KNOWN_YAW_SIGMA**2])
            around[:2, :2] += covariance
            named[self._name_of(art)] = NamedProp(newest, Fix(pose, around, now), own_id=self._id)
        return named, table

    def _parts(self, course: OurCourse) -> tuple[dict[str, Track], Track | None]:
        across = 2.0 * self._spec["radius"] + MARGIN
        images = [t for t in self._hangings.tracks if not self._hangings.is_on_a_gate(t.mean)]
        tables = [t for t in self._tables.tracks if t.confirmed and not t.lost]
        name = "octagon" if "octagon" in course.places else "table"
        if (nearest := course.ours(name, [*images, *tables], across)) is None:
            return {}, None
        pictures = by_picture(t for t in images if apart(t.mean, nearest.mean) < across)
        standing = (t for t in tables if apart(t.mean, nearest.mean) < across)
        return pictures, max(standing, key=lambda t: t.times_seen, default=None)

    def _fit(
        self, tracks: list[Track], pictures: dict[str, Track], table: Track | None
    ) -> tuple[np.ndarray, np.ndarray, Moment]:
        now = latest(t.moment for t in tracks)
        above = None if table is None else (table.mean, table.covariance(now))
        shapes = [self._hangings.shapes[art] for art in pictures]
        hanging = list(pictures.values())
        return *fit_octagon(hanging, shapes, above, self._spec["radius"], now), now

    def _name_of(self, art: str) -> str:
        role = self._game.role_of[art]
        return f"image_{role}_{self._game.roles[role].images.index(art) + 1}"


def _facing(picture: Track, middle: np.ndarray, covariance: np.ndarray) -> NamedProp:
    (x, y), fix = picture.mean[:2] - middle, picture.fix()
    fix.pose[3] = math.atan2(y, x)
    fix.covariance[3, 3] = np.trace(covariance) / 2.0 / max(0.5, x * x + y * y)
    return NamedProp(picture, fix)
