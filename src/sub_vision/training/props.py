"""What the props look like: the flat pieces and rods they are drawn from, and the things on them
that a network should find. Sizes are the game file's and pictures the simulator's textures, each
prop in the frame that the game file gives it: x ahead (or along), y left, z up."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from render import Texture
from sources import SOURCE

from sub_description.game import DEFAULT_GAME, Crate, Game
from sub_vision.detection import CORNERS, KEYPOINTS

TASKS = SOURCE / "sub_sim" / "sub_sim" / "data" / "tasks"
GAME = SOURCE / "sub_description" / "games" / f"{DEFAULT_GAME}.yaml"

# Where the simulator's textures have the pictures: file, left, top, width, height [px]
PICTURES = {
    "SURVEY": ("gate_task/gate/gate.png", 16, 16, 1152, 1152),
    "SEARCH": ("gate_task/gate/gate.png", 1200, 16, 1152, 1152),
    "bin blood": ("bin_task/bin/bin.png", 1, 1, 958, 958),
    "bin fire": ("bin_task/bin/bin.png", 961, 1, 958, 958),
    "compass": ("octagon_task/octagon/octagon.png", 0, 0, 511, 511),
    "buoy": ("octagon_task/octagon/octagon.png", 513, 0, 511, 511),
    "hammer_and_wrench": ("octagon_task/octagon/octagon.png", 0, 513, 511, 511),
    "sos": ("octagon_task/octagon/octagon.png", 513, 513, 511, 511),
    "board v1": ("torpedoes_task/torpboard_v1/torpboard_v1.png", 16, 16, 2304, 2304),
    "board v2": ("torpedoes_task/torpboard_v2/torpboard_v2.png", 16, 16, 2304, 2304),
    "warning": ("octagon_task/table/basket_pictures.png", 0, 0, 512, 351),
    "helmet": ("octagon_task/table/basket_pictures.png", 512, 0, 512, 351),
    **{
        art: (f"octagon_task/{art}/{art}.png", 0, 0, 512, 512)
        for art in ("nut_bolt", "plug", "pill", "bandage")
    },
}
PRINTED = {*PICTURES, "back v1", "back v2", "round nut_bolt", "round pill", "sheet"}
LARGEST = 1024  # [px] nothing is seen from nearer than that shows
# The art's share of an object's top and of a basket's sheet, and that sheet [m]: sub_sim's
# scripts/make_octagon_props.py
OBJECT_ART = {"jar": 0.62, "box": 0.72}
SHEET, SHEET_ART = (0.26, 0.178), (0.15, 0.15)
# These look the same turned by so many corners: which is the first depends on how one is seen
SYMMETRY = {"path": 2, "crate": 1, "table": 1}


@dataclass(frozen=True)
class Piece:
    """A rectangle: the upper left corner of its picture and the edges from there to the right and
    down [m]. ``look`` names its texture and ``back`` that of its other side; without one it is seen
    from there too, mirrored. ``tint`` multiplies what it reflects, in blue, green and red."""

    corner: np.ndarray
    right: np.ndarray
    down: np.ndarray
    look: str
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    back: str = ""


@dataclass(frozen=True)
class Rod:
    start: np.ndarray
    end: np.ndarray
    radius: float
    tint: tuple[float, float, float] = (0.8, 0.8, 0.8)


@dataclass(frozen=True)
class Thing:
    """What a network should find. Its box goes around ``outline``; ``keypoints`` are in the label's
    order, nan where they do not apply. It shows to the side that ``normal`` points to, or all
    around, and is there if enough (``least``) of the points ``on`` it can be seen, and told from
    those ``beside`` it."""

    label: str
    outline: np.ndarray
    on: np.ndarray
    beside: np.ndarray
    keypoints: np.ndarray | None = None
    normal: np.ndarray | None = None
    least: float = 0.4


@dataclass
class Prop:
    kind: str
    pieces: list[Piece] = field(default_factory=list)
    rods: list[Rod] = field(default_factory=list)
    things: list[Thing] = field(default_factory=list)

    def at(self, x: float, y: float, z: float, yaw: float) -> Prop:
        """In the frame that it is at x, y, z and yaw of."""
        c, s = math.cos(yaw), math.sin(yaw)
        turn, shift = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]), np.array([x, y, z])

        def point(p):
            return p @ turn + shift

        return Prop(
            self.kind,
            [
                replace(p, corner=point(p.corner), right=p.right @ turn, down=p.down @ turn)
                for p in self.pieces
            ],
            [replace(r, start=point(r.start), end=point(r.end)) for r in self.rods],
            [
                replace(
                    t,
                    outline=point(t.outline),
                    on=point(t.on),
                    beside=point(t.beside),
                    keypoints=None if t.keypoints is None else point(t.keypoints),
                    normal=None if t.normal is None else t.normal @ turn,
                )
                for t in self.things
            ],
        )

    def __iadd__(self, other: Prop) -> Prop:
        self.pieces += other.pieces
        self.rods += other.rods
        self.things += other.things
        return self


# Rectangles, by their corners in detection.CORNERS' order


def hanging(at, width: float, height: float) -> np.ndarray:
    """Across x, as looked at along it."""
    x, y, z = at
    w, h = width / 2.0, height / 2.0
    return np.array([(x, y + w, z + h), (x, y - w, z + h), (x, y - w, z - h), (x, y + w, z - h)])


def lying(at, width: float, height: float, up: float = 0.0) -> np.ndarray:
    """Seen from above, the way up being ``up`` from x [rad]."""
    x, y, z = at
    a = np.array([(height, width), (height, -width), (-height, -width), (-height, width)]) / 2.0
    c, s = math.cos(up), math.sin(up)
    return np.c_[x + c * a[:, 0] - s * a[:, 1], y + s * a[:, 0] + c * a[:, 1], np.full(4, z)]


def sheet(corners: np.ndarray, look: str, tint=(1.0, 1.0, 1.0), back: str = "") -> Piece:
    return Piece(corners[0], corners[1] - corners[0], corners[3] - corners[0], look, tint, back)


def normal_of(corners: np.ndarray) -> np.ndarray:
    """Towards who sees the corners in their order."""
    n = np.cross(corners[3] - corners[0], corners[1] - corners[0])
    return n / np.linalg.norm(n)


def spread(corners: np.ndarray, count: int = 5) -> np.ndarray:
    """Points all over a rectangle."""
    steps = (np.arange(count) + 0.5) / count
    s, t = (v.ravel()[:, None] for v in np.meshgrid(steps, steps))
    return corners[0] + s * (corners[1] - corners[0]) + t * (corners[3] - corners[0])


def art_on(square: np.ndarray, art) -> np.ndarray:
    """The corners of the art on the square it is printed on (`Game.art`)."""
    x, y, width, height = art
    right, up = square[1] - square[0], square[0] - square[3]
    middle = square.mean(axis=0) + x * right + y * up
    w, h = width / 2.0 * right, height / 2.0 * up
    return np.array([middle - w + h, middle + w + h, middle + w - h, middle - w - h])


def picture(label: str, look: str, square: np.ndarray, art, corners: bool = True) -> Thing:
    """What is printed at ``art`` (`Game.art`) of a ``square`` that has this look. ``corners`` are
    the square's, if a network can tell them."""
    part = art_on(square, art)
    on, middle = spread(part, 6), part.mean(axis=0)
    right, up = square[1] - square[0], square[0] - square[3]
    outline = square.mean(axis=0) + silhouette(look, tuple(art)) @ np.array([right, up])
    beside = middle + 1.6 * (on - middle)
    return Thing(label, outline, on, beside, square if corners else None, normal_of(square))


@lru_cache
def silhouette(look: str, art: tuple[float, float, float, float]) -> np.ndarray:
    """The corners around what is printed there, to the right and up from the picture's middle in
    its sides. A turned drop's box is much smaller than that of the rectangle around the drop."""
    image, (x, y, width, height) = textures()[look].levels[0], art
    size = np.array(image.shape[1::-1])
    low = np.maximum(np.round((0.5 + np.array([x, -y]) - np.array([width, height]) / 2) * size), 0)
    left, top = low.astype(int)
    right, bottom = np.round(low + np.array([width, height]) * size).astype(int)
    part = image[top:bottom, left:right].astype(int)
    printed = (np.ptp(part, axis=2) > 24) | (part.min(axis=2) < 215)
    around = cv2.convexHull(np.argwhere(printed)[:, ::-1].astype(np.float32))[:, 0]
    return ((around + low + 0.5) / size - 0.5) * (1.0, -1.0)


def box(corners: np.ndarray, down: float, look: str, tint, inside: bool = False) -> list[Piece]:
    """The four sides that hang from a lying rectangle, as they are lit from outside or inside."""
    sides = []
    for a, b in zip(np.roll(corners, 1, axis=0), corners, strict=True):
        a, b = (b, a) if inside else (a, b)
        sides.append(Piece(b, a - b, np.array([0.0, 0.0, -down]), look, tint))
    return sides


def brim(corners: np.ndarray, width: float, tint) -> list[Piece]:
    """A frame so wide that lies inside of a rectangle."""
    along = (np.roll(corners, -1, axis=0) - corners) / np.linalg.norm(corners[1] - corners[0])
    inwards = -np.roll(along, 1, axis=0)
    size = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)[:, None]
    return [
        Piece(corner, right, down, "white", tint)
        for corner, right, down in zip(corners, along * size, inwards * width, strict=True)
    ]


# The props. ``rng`` varies what the handbook leaves open or a workshop does not get right


class Exact(np.random.Generator):
    """Varies nothing: the props are as the game file has them."""

    def __init__(self):
        super().__init__(np.random.PCG64(0))

    def random(self, size=None, dtype=np.float64, out=None):
        return np.ones(size or ())[()]  # what only some have, these do not

    def uniform(self, low=0.0, high=1.0, size=None):
        return np.broadcast_to((np.asarray(low) + high) / 2.0, size or np.shape(low))[()]

    def normal(self, loc=0.0, scale=1.0, size=None):
        return np.broadcast_to(np.asarray(loc, float), size or np.shape(loc))[()]


# What they reflect of blue, green and red light, by the pictures of the 2026 finals: against the
# torpedo board's white in the same water. The gate's red is plastic that light shines through; it
# and the markers' orange give off more red than falls on them
RED, BLACK, WHITE = (0.03, 0.02, 0.75), (0.02, 0.02, 0.02), (0.62, 0.62, 0.60)
PLASTIC, ORANGE = (0.19, 0.17, 1.30), (0.20, 0.27, 1.50)
PIPE = 0.017  # [m] radius of the props' frames
AHEAD, LEFT, UP = np.eye(3)


def rod(start, end, radius: float = PIPE, tint=WHITE) -> Rod:
    return Rod(np.array(start, float), np.array(end, float), radius, tint)


def gate(
    game: Game, left: str, rng: np.random.Generator, panels: tuple[float, float] | None = None
) -> Prop:
    """``left`` is the role on the left panel as approached. ``panels`` are how far left the middles
    of the two hang [m]. In the pictures of the 2026 event that is about 0.78 and -0.78, as in the
    handbook's drawing of its back; the game file has them as in that of its front."""
    spec = game.props["gate"]
    corners = np.array([game.gate_keypoints[k] for k in KEYPOINTS["gate"]])
    even = rng.random() < 0.5
    for i, first in enumerate((4, 8)):
        middle = corners[first : first + 4, 1].mean()
        there = panels[i] if panels else (0.77 - 1.54 * i if even else middle)
        there += 0.0 if panels else rng.normal(0.0, 0.04)
        corners[first : first + 4, 1] += there - middle
    prop, leg, high = Prop("gate"), 0.0762, 0.61
    bar = WHITE if rng.random() < 0.5 else (0.05, 0.05, 0.05)  # its foam
    prop.rods.append(rod((0.0, 1.53, 0.0), (0.0, -1.53, 0.0), rng.uniform(0.015, 0.035), bar))
    # From the front red is above on the right and below on the left. It is narrower than the black
    red = tuple(np.multiply(PLASTIC, rng.uniform(0.6, 1.2)))
    for side, tints in ((1.0, (BLACK, red)), (-1.0, (red, BLACK))):
        y = side * (spec["half_width"] + leg / 2.0)
        prop.rods.append(rod((0.0, y, 0.0), (0.0, y, corners[2, 2]), 0.0135))
        for z, tint in zip((-0.152, -0.152 - high), tints, strict=True):
            wide = leg if tint is BLACK else 0.76 * leg
            prop.pieces += box(lying((0.0, y, z), wide, wide), high, "white", tint)
    divider = hanging((0.0, 0.0, -spec["divider"] / 2.0), 0.0508, spec["divider"])
    prop.pieces.append(sheet(divider, "white", red if rng.random() < 0.5 else RED))

    # From behind left is right and the panels are blank: missing, they tell the sides apart
    behind = np.full_like(corners, np.nan)
    behind[: len(CORNERS)] = corners[[1, 0, 3, 2]]
    for keypoints, normal in ((corners, -AHEAD), (behind, AHEAD)):
        points = _on_gate(corners, spec)
        prop.things.append(Thing("gate", corners[:4], *points, keypoints, normal, least=0.15))
    right = next(role for role in game.roles if role != left)
    for role, panel in ((left, corners[4:8]), (right, corners[8:12])):
        prop.pieces.append(sheet(panel, role, back="sheet"))
        for art in game.roles[role].images:
            prop.things.append(picture(art, role, panel, game.art["gate"][art]))
    return prop


def _on_gate(corners: np.ndarray, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Points on its legs, divider and panels, and beside those."""
    leg, y = np.linspace(-0.2, -1.32, 10), spec["half_width"] + 0.038
    divider = np.linspace(-0.05, 0.05 - spec["divider"], 5)
    parts = [np.outer(leg, UP) + y * LEFT, np.outer(leg, UP) - y * LEFT, np.outer(divider, UP)]
    parts += [spread(corners[4:8], 3), spread(corners[8:12], 3)]
    aside = np.repeat((0.12, 0.10, 0.33), (20, 5, 18))
    on = np.concatenate(parts)
    return on, on + np.outer(aside, LEFT)


def slalom(game: Game, rng: np.random.Generator, floor: float) -> Prop:
    """One row; ``floor`` is the pool's below its middle [m]."""
    spec, prop = game.props["slalom"], Prop("slalom")
    for side in (1, 0, -1):
        foot = np.array([0.0, side * spec["spacing"], -spec["pole_height"] / 2.0])
        top = np.add(foot, (*rng.normal(0.0, 0.03, 2), spec["pole_height"]))
        label, weight = "white_pole" if side else "red_pole", foot * (1.0, 1.0, 0.0) - floor * UP
        prop += pole(label, top, foot, spec["pole_diameter"] / 2.0, weight)
    return prop


def pole(label: str, top: np.ndarray, foot: np.ndarray, radius: float, weight: np.ndarray) -> Prop:
    """Floating above the ``weight`` that it is tied to."""
    prop = Prop("slalom", rods=[rod(top, foot, radius, RED if label == "red_pole" else WHITE)])
    prop.rods.append(rod(foot, weight, 0.003, (0.1, 0.1, 0.1)))
    lies = weight + 0.04 * UP
    prop.rods.append(rod(lies + 0.1 * LEFT, lies - 0.1 * LEFT, 0.035, (0.25, 0.25, 0.25)))
    around = radius * np.array([AHEAD, LEFT, -AHEAD, -LEFT])
    on = foot + np.linspace(0.04, 0.96, 12)[:, None] * (top - foot)
    beside = on + 0.08 * np.outer(np.where(np.arange(12) % 2, 1.0, -1.0), AHEAD + LEFT)
    outline, ends = np.concatenate([top + around, foot + around]), np.array([top, foot])
    prop.things.append(Thing(label, outline, on, beside, ends))
    return prop


def path(game: Game, rng: np.random.Generator) -> Prop:
    spec, prop = game.props["path"], Prop("path")
    width, length = spec["width"], spec["length"]
    corners = lying((0.0, 0.0, 0.0), width, length)
    prop.pieces.append(sheet(corners, "path", tuple(rng.uniform(0.8, 1.2) * np.array(ORANGE))))
    for x in (0.36, -0.36):
        foot = np.array([x, 0.0, -0.42])
        prop.rods.append(rod((x, 0.0, -0.01), foot))
        prop.rods.append(rod(foot + 0.16 * LEFT, foot - 0.16 * LEFT))
    on = spread(lying((0.0, 0.0, 0.0), 0.7 * width, 0.9 * length))
    beside = on + width * np.outer(np.where(on[:, 1] >= 0.0, 1.0, -1.0), LEFT)
    turns = np.linspace(-0.5, 1.5, 24, endpoint=False) * math.pi
    ends = np.where(turns < 0.5 * math.pi, 0.5, -0.5) * (length - width)
    around = np.c_[ends + width / 2 * np.cos(turns), width / 2 * np.sin(turns), 0.0 * turns]
    prop.things.append(Thing("path", around, on, beside, corners, UP))
    return prop


def bins(game: Game, rng: np.random.Generator, printed: float | None = None) -> Prop:
    """``printed`` is the pictures' side in the game file's: the real ones do not fill the
    crates."""
    prop, insert = Prop("bins"), rng.random() < 0.8
    for it in game.crates:
        prop += crate(game, it, rng, printed or rng.uniform(0.88, 1.0), insert)
        under = np.array([*it.at, it.picture - 0.03])
        prop.rods.append(rod(under, under * (1.0, 0.0, 1.0) - 0.03 * UP))
    along = [np.array([x, 0.0, z]) for x, z in ((-0.62, 0.26), (0.0, 0.36), (0.62, 0.56))]
    prop.rods += [rod(a, b) for a, b in pairwise(along)]
    for a in along:
        foot = np.array([a[0], 0.0, 0.02])
        prop.rods += [rod(a, foot), rod(foot + 0.35 * LEFT, foot - 0.35 * LEFT)]
    return prop


def crate(game: Game, it: Crate, rng: np.random.Generator, printed: float, insert: bool) -> Prop:
    """One of them, in the pipeline's frame: dark, with holes in its walls and a broad rim. The
    event's have a white ``insert``, which is what shows through the holes."""
    spec, prop = game.props["bins"], Prop("bins")
    side, print_, deep = spec["opening"], printed * spec["image"], it.rim - it.picture + 0.02
    rim, low = (lying((*it.at, z), side, side) for z in (it.rim, it.rim - deep))
    # Dark, but it mirrors the blue from above
    plastic = tuple(np.array([2.2, 0.8, 0.4]) * 0.02 * 10.0 ** rng.random())
    prop.pieces += box(rim, deep, "crate", plastic)
    prop.pieces += brim(rim, 0.022, plastic)
    prop.pieces.append(sheet(low + 0.015 * UP, "white", (0.8, 0.8, 0.78) if insert else plastic))
    if insert:
        within = lying((*it.at, it.rim - 0.015), side - 0.012, side - 0.012)
        prop.pieces += box(within, deep - 0.02, "insert", (0.6, 0.6, 0.58), inside=True)
    square = lying((*it.at, it.picture), print_, print_, it.up)
    prop.pieces.append(sheet(square, f"bin {it.art}"))
    prop.things.append(picture(it.art, f"bin {it.art}", square, game.art["bins"][it.art]))
    waist = (rim + low) / 2.0
    middles = [(c + np.roll(c, 1, axis=0)) / 2.0 for c in (waist, rim)]
    on, middle = np.concatenate([waist, *middles]), waist.mean(axis=0)
    outline, beside = np.concatenate([rim, low]), middle + 1.5 * (on - middle)
    prop.things.append(Thing("crate", outline, on, beside, rim, least=0.2))
    return prop


def torpedo_board(game: Game, layout: str, rng: np.random.Generator) -> Prop:
    _cut_openings(game, layout)
    size, prop = game.props["torpedo_board"]["size"], Prop("torpedo_board")
    corners = hanging((0.0, 0.0, 0.0), size, size)
    prop.pieces.append(sheet(corners, f"board {layout}", back=f"back {layout}"))
    out, foot, pipe = size / 2.0 + 0.035, -0.92, rng.uniform(0.0105, 0.0167)
    for y in (out, -out):
        prop.rods.append(rod((0.0, y, out), (0.0, y, foot), pipe))
        prop.rods.append(rod((-0.32, y, foot), (0.32, y, foot), pipe))
        prop.rods.append(rod((0.0, out, y), (0.0, -out, y), pipe))
    on = spread(corners, 7)
    prop.things.append(Thing("torpedo_board", corners, on, 1.7 * on, corners, -AHEAD, least=0.25))
    turns = np.arange(16) * math.tau / 16
    circle = np.c_[0.0 * turns, np.cos(turns), np.sin(turns)]
    for opening in game.openings(layout):
        ring, hole = opening.ring / 2.0, opening.diameter / 2.0
        rings = (
            np.array([0.0, *opening.at]) + r * circle
            for r in (ring, (ring + hole) / 2.0, ring + 0.015)
        )
        prop.things.append(Thing("opening", *rings, normal=-AHEAD))
    for art, it in game.pictures(layout).items():
        place = np.array([-it.at[0], it.at[1], *it.size]) / size
        prop.things.append(picture(art, f"board {layout}", corners, place, corners=False))
    return prop


def octagon(game: Game, rng: np.random.Generator) -> Prop:
    spec, prop = game.props["octagon"], Prop("octagon")
    radius, pipe = spec["radius"], rng.uniform(0.011, 0.02)
    turns = (np.arange(9) + 0.5) * math.tau / 8
    corners = radius / math.cos(math.tau / 16) * np.c_[np.cos(turns), np.sin(turns), 0.0 * turns]
    prop.rods += [rod(a, b, pipe) for a, b in pairwise(corners - 0.012 * UP)]
    for i, art in enumerate(spec["pictures"]):
        # Not hung quite straight, in water that moves
        turn = i * math.tau / len(spec["pictures"]) + rng.normal(0.0, 0.08)
        x, y = radius * math.cos(turn), radius * math.sin(turn)
        prop += hung_picture(game, art).at(x, y, spec["picture"]["z"], turn)
    return prop


def hung_picture(game: Game, art: str) -> Prop:
    """One of the octagon's, around its middle."""
    spec, prop = game.props["octagon"]["picture"], Prop("octagon")
    square = hanging((0.0, 0.0, 0.0), spec["size"], spec["size"])
    prop.pieces.append(sheet(square, art, back="sheet"))
    prop.things.append(picture(art, art, square, game.art["octagon"][art]))
    for y in (0.12, -0.12):
        prop.rods.append(rod((0.0, y, -spec["z"]), (0.0, y, spec["size"] / 2.0), 0.003, BLACK))
    return prop


def table(game: Game, rng: np.random.Generator, objects: bool = True) -> Prop:
    """With the objects on it, wherever they were put."""
    spec, prop = game.props["table"], Prop("table")
    half, height, thin = spec["size"] / 2.0, spec["height"], 0.012
    top = lying((0.0, 0.0, 0.0), 2.0 * half, 2.0 * half)
    prop.pieces.append(sheet(top, "sheet"))
    legs = 0.94 * top
    prop.rods += [rod(leg - 0.02 * UP, leg - height * UP, thin) for leg in legs]
    for z in (-0.02, 0.12 - height):
        prop.rods += [rod(a, b, thin) for a, b in pairwise([*(top + z * UP), top[0] + z * UP])]
    on = np.concatenate([spread(top), legs - 0.5 * height * UP])
    middle = -0.5 * height * UP
    beside = np.where(on[:, 2:] > -0.1, 1.6 * on, middle + 1.3 * (on - middle))
    whole = np.concatenate([top, legs - height * UP])
    prop.things.append(Thing("table", whole, on, beside, top, least=0.25))

    baskets = spec["baskets"]
    for side, art in zip((1.0, -1.0), spec["basket_order"], strict=True):
        x, low = side * baskets["x"], baskets["rim"] - baskets["depth"]
        rim = lying((x, 0.0, baskets["rim"]), baskets["size"][1], baskets["size"][0])
        plastic = tuple(np.array([1.1, 1.0, 0.9]) * 0.02 * 25.0 ** rng.random())
        prop.pieces += box(rim, baskets["depth"], "crate", plastic)
        prop.pieces.append(sheet(rim - (baskets["depth"] + 0.004) * UP, "white", plastic))
        printed = lying((x, 0.0, low), *SHEET)
        prop.pieces.append(sheet(printed, art))
        prop.things.append(picture(art, art, printed, (0.0, 0.0, *np.divide(SHEET_ART, SHEET))))

    places: list[np.ndarray] = []
    for art in [art for role in game.roles.values() for art in role.objects] if objects else ():
        while True:
            place = rng.uniform(-half + 0.07, half - 0.07, 2)
            if all(np.hypot(*(place - other)) > 0.14 for other in places):
                break
        places.append(place)
        prop += table_object(game, art).at(*place, 0.0, rng.uniform(-math.pi, math.pi))
    return prop


def table_object(game: Game, art: str) -> Prop:
    """Standing on its place."""
    shape, prop = game.props["table"]["object_shapes"][art], Prop("table")
    size = game.props["table"]["objects"][shape]
    side, high = size.get("diameter") or size["side"], (0.0, 0.0, size["height"])
    top, share = lying(high, side, side), OBJECT_ART[shape]
    if shape == "jar":
        prop.rods.append(
            rod((0.0, 0.0, size["height"] - 0.001), (0.0, 0.0, 0.0), side / 2.0, BLACK)
        )
        prop.pieces.append(sheet(top, f"round {art}"))
    else:
        prop.pieces += [*box(top, size["height"], "white", BLACK), sheet(top, art)]
    prop.things.append(picture(art, art, top, (0.0, 0.0, share, share)))
    return prop


def pinger(rng: np.random.Generator) -> Prop:
    """The post beside a task that the pinger is on: a black cylinder, but no pole of the slalom."""
    high = rng.uniform(0.5, 1.0)
    post = rod((0.0, 0.0, high), (0.0, 0.0, 0.0), 0.02)
    return Prop(
        "pinger", rods=[post, rod((0.05, 0.0, high), (0.05, 0.0, high - 0.35), 0.045, BLACK)]
    )


def stranger(rng: np.random.Generator) -> Prop:
    """Something that swims, mostly dark, such as another vehicle or a diver."""
    prop = Prop("stranger")
    for _ in range(rng.integers(3, 7)):
        middle, reach = rng.normal(0.0, (0.35, 0.18, 0.08)), rng.normal(0.0, (0.3, 0.15, 0.1))
        tint = tuple(rng.uniform(0.01, 0.12 if rng.random() < 0.85 else 0.8, 3))
        prop.rods.append(rod(middle - reach, middle + reach, rng.uniform(0.02, 0.12), tint))
    return prop


# Textures


@lru_cache
def textures() -> dict[str, Texture]:
    """Every look, by name. White ones take the colour that a piece's ``tint`` gives."""
    made: dict[str, Texture] = {}
    for name, (file, left, top, width, height) in PICTURES.items():
        image = _read(TASKS / file)[top : top + height, left : left + width]
        if max(image.shape) > LARGEST:
            image = cv2.resize(image, (LARGEST, LARGEST), interpolation=cv2.INTER_AREA)
        if name.startswith("board"):
            image = np.ascontiguousarray(np.rot90(image, -1))  # it lies on its side there
            # The black line around it is not on the real ones
            cv2.rectangle(image, (0, 0), (LARGEST - 1, LARGEST - 1), (255, 255, 255), 14)
        made[name] = Texture(image)
    white = np.full((8, 8, 3), 255, np.uint8)
    made["white"] = made["insert"] = Texture(white)
    made["sheet"] = Texture(np.full((8, 8, 3), (236, 236, 236), np.uint8))

    grid = np.zeros((512, 512), np.uint8)
    for art in ("nut_bolt", "pill"):
        disc = cv2.circle(grid.copy(), (256, 256), 254, 255, -1, cv2.LINE_AA)
        made[f"round {art}"] = Texture(made[art].levels[0], disc)
    plank = np.zeros((1024, 160), np.uint8)
    cv2.rectangle(plank, (0, 80), (159, 943), 255, -1)
    for y in (80, 943):
        cv2.circle(plank, (80, y), 80, 255, -1)
    made["path"] = Texture(np.full((1024, 160, 3), 255, np.uint8), plank)
    crate = np.full((192, 224), 255, np.uint8)
    for x in range(24, 204, 22):
        for y in range(56, 168, 22):
            cv2.circle(crate, (x, y), 7, 0, -1)
    cv2.rectangle(crate, (76, 16), (148, 36), 0, -1)  # its handle
    made["crate"] = Texture(np.full((192, 224, 3), 255, np.uint8), crate)
    # Rounded: less light comes from its edges
    across = np.sqrt(np.maximum(0.0, 1.0 - ((np.arange(16) - 7.5) / 8.0) ** 2))
    shine = np.round(255.0 * (0.45 + 0.55 * across) ** (1 / 2.2)).astype(np.uint8)
    made["rod"] = Texture(np.repeat(np.tile(shine[:, None], (4, 1, 1)), 3, axis=2))
    return made


def _cut_openings(game: Game, layout: str) -> None:
    """Out of the torpedo board's sheet, once."""
    looks = textures()
    if f"back {layout}" in looks:
        return
    image, half = looks[f"board {layout}"].levels[0], game.props["torpedo_board"]["size"] / 2.0
    pixels = image.shape[0] / 2.0 / half
    opaque, rings = np.full(image.shape[:2], 255, np.uint8), np.zeros(image.shape[:2], np.uint8)
    for opening in game.openings(layout):
        middle = tuple(round((half - at) * pixels) for at in opening.at)
        cv2.circle(rings, middle, round(opening.ring / 2.0 * pixels), 255, -1)
        cv2.circle(opaque, middle, round(opening.diameter / 2.0 * pixels), 0, -1, cv2.LINE_AA)
    image[rings > 0] = 0.7 * image[rings > 0]  # those of the event were a darker red
    looks[f"board {layout}"] = Texture(image, opaque)
    looks[f"back {layout}"] = Texture(np.full_like(image, 225), opaque)


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"no texture {path}")
    return image
