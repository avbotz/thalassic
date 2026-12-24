"""The octagon's hanging pictures, each tracked as a point, and the octagon they hang from."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from sub_description.game import Game
from sub_vision.course import Pose
from sub_vision.drift import Moment, latest
from sub_vision.frame import BOX_FRACTION, BOX_PX, Features, Frame, Sighting, Thing, codes, diamond
from sub_vision.gate import Gates
from sub_vision.pose import apart, wrap
from sub_vision.tracker import Found, PropTracker, Track

# A picture this near a gate [m] is one of the gate's
FROM_GATE = 3.0
# The pictures hang at the sides of the octagon, or nearly [m]
SIDE_SIGMA = 0.06
# The table stands under the middle, or nearly [m]
TABLE_SIGMA = 0.25
# By what share more a picture's width is off than its box's edges say, and the cosine of the most
# oblique view that it is found in
NARROW_SIGMA, MIN_FACING = 0.05, 0.2
# How far the sum of the ways to three pictures is off one, if they hang at three of its sides
FREE_OFF = 0.35
# Places for the octagon's middle that are weighed, from the middle of all to each side
STEPS = np.arange(-12, 13)
GRID = np.stack(np.meshgrid(STEPS, STEPS), axis=2).reshape(-1, 2) / STEPS[-1]


class Hangings(PropTracker):
    """The same pictures as the gate's, printed larger, one to a square, just under the surface."""

    name = "image"
    spacing = 1.0
    limits = (-0.6, 0.0)
    reach = 3.0
    turns = False
    votes_by_label = one_of_each = True
    # Which way they face is not in the state, only how much narrower it makes them
    stretch = (0.25, 0.04)
    views = True

    def __init__(self, game: Game, gates: Gates, numbers=None):
        super().__init__(numbers)
        self._gates = gates
        picture, arts = game.props["octagon"]["picture"], game.art["octagon"]
        self._partner = {}
        for role in game.roles.values():
            self._partner |= dict(zip(role.images, role.images[::-1], strict=True))
        self.labels = frozenset(arts)
        self.shapes = {art: width / height for art, (_, _, width, height) in arts.items()}
        _, up, width, height = np.mean(list(arts.values()), axis=0) * picture["size"]
        self.height, self._half = (picture["z"], 0.06), width / 2.0
        outline = diamond((0.0, 0.0, up), width, height)
        self._features = Features([Thing(next(iter(arts)), outline)], [0])
        # As large in the image, one of the gate's is this much nearer
        share = np.mean([h for *_, h in game.art["gate"].values()])
        self._gate_scale = share * np.ptp(gates.panels["left"][:, 2]) / height

    def find(self, frame: Frame):
        for state, found in super().find(frame):
            [(d, *_)] = found
            distance = float(np.linalg.norm(state[:3] - frame.camera.position))
            # Its size and its height agree, it hangs alone, and there is no gate where it is
            if (
                abs(state[2] - self.height[0]) < 0.12 + 0.03 * distance
                and self._alone(frame, d)
                and apart(state, self._gates.start) > self._gates.near_the_start
                and not self.on_a_gate(state, frame.camera.position)
            ):
                yield state, found

    def sighting(self, frame: Frame, state: np.ndarray, found: Found, boxes=None) -> Sighting:
        """Turned aside and above the camera, a picture's near side reaches higher and its far side
        lower than if it faced the camera: by all of ``more`` if it is square, and hardly if it is
        round."""
        seen = super().sighting(frame, state, found, boxes)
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

    def plain(self, track: Track, position: np.ndarray) -> bool:
        """They show nothing from behind."""
        ours, now = track.seen_from[:2] - track.mean[:2], position[:2] - track.mean[:2]
        facing = float(ours @ now) > 0.5 * float(np.hypot(*ours) * np.hypot(*now))
        return facing and super().plain(track, position)

    def _remember(self, track: Track, frame: Frame, d: int) -> None:
        # One that the image cuts tells nothing of its shape
        if np.isfinite(frame.sigma[d]).all():
            super()._remember(track, frame, d)

    def _alone(self, frame: Frame, d: int) -> bool:
        """Whether the role's other picture is not next to it, as on a gate."""
        partner = codes([self._partner[frame.detections[d].label]])
        box, others = frame.edges[d], frame.edges[frame.codes == partner]
        away = np.hypot(*((others[:, :2] + others[:, 2:] - box[:2] - box[2:]) / 2.0).T)
        return bool((away > 2.0 * (box[3] - box[1])).all())

    def on_a_gate(self, state: np.ndarray, position: np.ndarray | None = None) -> bool:
        """Whether a picture is, or being smaller would be, where there is a gate with pictures."""
        places = [state[:2]]
        if position is not None:
            places.append(position[:2] + self._gate_scale * (state[:2] - position[:2]))
        gates = [g.mean for g in self._gates.tracks if g.kept or self._gates.roles_on(g)]
        return any(apart(gate, place) < FROM_GATE for gate in gates for place in places)


def fit_octagon(
    pictures: list[Track],
    shapes: list[float],
    table: Pose | None,
    radius: float,
    now: Moment | None = None,
) -> Pose | None:
    """The octagon's middle, ``[x, y]`` and covariance, by weighing the places it may be: every
    picture is ``radius`` from it and faces it, and the table stands under it. ``shapes`` are the
    pictures' widths by their heights. How narrow one looked tells how far it faces past where it was
    seen from, though not to which side: that shows from another place, or by another picture. All is
    as of ``now``, None: as of when each picture was last seen."""
    if not pictures:
        return None if table is None else (table[0][:2], _around(table))
    middle, reach = np.mean([p.mean[:2] for p in pictures], axis=0), 1.3 * radius
    for _ in range(2):
        places = middle + reach * GRID
        cost = sum(
            _unlike(p, p.covariance(now), shape, places, radius)
            for p, shape in zip(pictures, shapes, strict=True)
        )
        if table is not None:
            off = places - table[0][:2]
            cost += np.einsum("ni,ij,nj->n", off, np.linalg.inv(_around(table)), off)
        odds = np.exp((cost.min() - cost) / 2.0)
        odds /= odds.sum()
        middle = odds @ places
        spread = (places - middle).T @ (odds[:, None] * (places - middle))
        # And then closer, if they agree
        reach = min(reach, 3.0 * math.sqrt(np.trace(spread)) + 0.1)
    spread += SIDE_SIGMA**2 / len(pictures) * np.eye(2)
    if now is not None and len(pictures) > 1:
        # What odometry has drifted since the last of them was seen is the same for all: only a table
        # that was seen since tells of it, by as much as it counts
        share = np.eye(2)
        if table is not None:
            share -= spread @ np.linalg.inv(_around(table))
        drifted = now.drift(latest(p.moment for p in pictures), middle)[:2, :2]
        spread += (1.0 - 1.0 / len(pictures)) * share @ drifted @ share.T
    return middle, spread


def _around(table: Pose) -> np.ndarray:
    return table[1][:2, :2] + TABLE_SIGMA**2 * np.eye(2)


def _unlike(
    picture: Track, own: np.ndarray, shape: float, places: np.ndarray, radius: float
) -> np.ndarray:
    """How little like a picture of an octagon with its middle at each of ``places`` it is (chi²),
    with its ``own`` covariance."""
    away = places - picture.mean[:2]
    distance = np.maximum(np.hypot(*away.T), 1e-3)
    faces = away / distance[:, None]
    variance = np.einsum("ni,ij,nj->n", faces, own[:2, :2], faces) + SIDE_SIGMA**2
    cost = (distance - radius) ** 2 / variance
    seen_from = [at for at, _ in picture.views] or [picture.seen_from]
    towards = np.array(seen_from)[:, :2] - picture.mean[:2]
    towards /= np.maximum(np.linalg.norm(towards, axis=1, keepdims=True), 1e-6)
    narrower = faces @ towards.T
    cost[narrower.min(axis=1) < MIN_FACING] += 50.0
    if picture.views:
        left, top, right, bottom = np.moveaxis(np.array([s for _, s in picture.views]), 1, 0)
        wide, high = np.linalg.norm(right - left, axis=1), np.linalg.norm(bottom - top, axis=1)
        sigma = math.sqrt(2.0) * (BOX_PX / high + BOX_FRACTION) + NARROW_SIGMA
        off = np.minimum(((wide / (shape * high) - narrower) / sigma) ** 2, 9.0)
        # What a detector is off by is much the same in every view
        cost += off.mean(axis=1) * min(2, len(picture.views))
    return cost


def last_picture(
    middle: np.ndarray, pictures: dict[str, np.ndarray], octagon: dict
) -> tuple[str, np.ndarray] | None:
    """Which picture of the ``octagon`` is not among those seen, and its ``[x, y, z, yaw]``, if there
    is only one: it hangs at the side that those leave free, in whatever order they do."""
    missing = set(octagon["pictures"]) - pictures.keys()
    if len(missing) != 1:
        return None
    towards = np.array([at - middle for at in pictures.values()])
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)
    free = -towards.sum(axis=0)
    # Two of them opposite each other and one between, or they are not all where they seem to be
    if not 1.0 - FREE_OFF < np.hypot(*free) < 1.0 + FREE_OFF:
        return None
    yaw = math.atan2(free[1], free[0])
    at = middle + octagon["radius"] * np.array([math.cos(yaw), math.sin(yaw)])
    return missing.pop(), np.array([*at, octagon["picture"]["z"], yaw])


def octagon_yaw(middle: np.ndarray, pictures: dict[str, np.ndarray], order: list[str]) -> float:
    """The octagon's yaw by the ``pictures`` seen, if they hang in the game's ``order``; else by the
    first of them that was."""
    turns = [
        math.atan2(*(pictures[art][1::-1] - middle[1::-1])) - i * 2.0 * math.pi / len(order)
        for i, art in enumerate(order)
        if art in pictures
    ]
    mean = math.atan2(np.sin(turns).sum(), np.cos(turns).sum())
    return wrap(mean if np.abs(wrap(np.array(turns) - mean)).max() < 0.4 else turns[0])
