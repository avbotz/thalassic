"""A made-up pool with the props of a course in it, its water and its light, to be seen from
anywhere inside. Positions are the pool's: x along the course, y left, z up from the surface."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np
import props
import sources  # noqa: F401
from props import Piece, Prop, Rod
from render import EVEN, Canvas, Light, Texture, Water

from sub_vision.detection import View

FLOOR_PIXEL, WALL_PIXEL, SHADE_PIXEL = 0.006, 0.01, 0.025  # [m]
LINE, GROUT = 40, 105  # what the dark tiles and the joints between them are of 255
PATTERNS, NETS = 9, 6  # of the ripples' light, made once: the first are nets, the others bands
MIRRORED = 9.0  # [m] props farther away are not looked for in the surface
FLIP = np.array([[1.0], [1.0], [-1.0]])


@dataclass(frozen=True)
class Style:
    """How a camera sees: the ranges its settings are drawn from. ``gains`` are blue's and red's to
    green's."""

    blue: tuple[float, float]
    red: tuple[float, float]
    saturation: tuple[float, float]
    brightness: tuple[float, float] = (0.40, 0.58)
    contrast: tuple[float, float] = (0.95, 1.25)


STYLES = {
    # A fixed white balance for daylight: cyan, with red only where the sun gets to
    "cold": Style((1.0, 1.4), (0.8, 1.6), (1.0, 1.15), (0.38, 0.53)),
    # Automatic white balance, which gets part of the way
    "auto": Style((0.7, 1.1), (1.2, 2.8), (1.0, 1.35)),
    # An action camera's setting for water
    "vivid": Style((0.8, 1.3), (1.6, 4.0), (1.1, 1.5), contrast=(1.1, 1.4)),
    # The down camera of the 2026 footage: the sun's light is white, the shade a strong blue
    "blue": Style((1.5, 2.6), (0.9, 2.0), (0.9, 1.1), (0.58, 0.70)),
}
# What there is of blue, green and red in the light from all around, against the sun's: it has been
# through more water
AROUND = np.array([1.7, 1.0, 0.28])


@dataclass
class World:
    """A pool with what is in it."""

    size: tuple[float, float, float]
    props: list[Prop]
    water: Water
    sun: np.ndarray  # how far its light goes to the side per metre down: x, y
    direct: float  # the share of the light that comes from the sun
    contrast: float  # of what the ripples make of it
    white: float = 0.8  # what the prints' white reflects
    gloss: float = 0.1  # of the prints
    glow: float = 0.08  # of red ones
    murky: bool = False  # particles drift in it
    pale: float = 3.5  # how many times the other prints' gloss that of the bins' is
    picture: np.ndarray | None = None  # the light in one of a real pool, instead of this one

    def __post_init__(self):
        self.pieces: list[Piece] = [p for prop in self.props for p in prop.pieces]
        self.rods: list[Rod] = [r for prop in self.props for r in prop.rods]
        self._corners = np.array([np.c_[p.right, p.down, p.corner] for p in self.pieces]).reshape(
            -1, 3, 3
        )
        self._starts = np.array([r.start for r in self.rods]).reshape(-1, 3)
        self._ends = np.array([r.end for r in self.rods]).reshape(-1, 3)
        self._radii = np.array([r.radius for r in self.rods])
        self._reach = np.linalg.norm(self._corners[:, :, :2], axis=1).sum(axis=1) / 2.0
        things = [(p, t) for p in self.props for t in p.things]
        self._things = things, np.array([t.outline.mean(axis=0) for _, t in things]).reshape(-1, 3)
        spans = [
            np.linalg.norm(t.outline - m, axis=1).max()
            for (_, t), m in zip(*self._things, strict=True)
        ]
        self._spans = np.array(spans)
        self.lights: list[Light] = []
        self.rod_lights: list[Light] = []
        self.room: tuple[np.ndarray, list[tuple[Texture, Light]]] = np.zeros((0, 3, 3)), []
        self.looks = props.textures()

    # Light

    def daylight(self, z: float) -> tuple[np.ndarray, np.ndarray]:
        """At a depth, by colour: from all around, and from the sun."""
        path = math.sqrt(1.0 + self.sun @ self.sun)
        fades = self.water.down * -min(z, 0.0)
        around = (1.0 - self.direct) * np.exp(-1.6 * fades) * AROUND
        return around, self.direct * np.exp(-path * fades)

    def reddest(self, z: float) -> float:
        """How much red against green a white balance there amplifies at most: what is white and a
        metre away stays about white, if a little pink where colours are made stronger."""
        around, sun = self.daylight(z)
        _, green, red = (around + 0.6 * sun) * np.exp(-self.water.direct)
        return 1.1 * green / red

    def light_on(
        self,
        piece: np.ndarray,
        shade: Texture | None = None,
        pattern: Texture | None = None,
        behind: float = 0.35,
    ) -> Light:
        """``piece`` as Canvas.draw takes it, but in the pool. ``behind`` is how much of the sun's
        light gets to the other side of what stands upright: ripples send some of it sideways, and
        thin sheets let some through."""
        normal = -np.cross(piece[:, 0], piece[:, 1])
        normal /= np.linalg.norm(normal) + 1e-12
        z = float(piece[2] @ (0.5, 0.5, 1.0))
        around, sun = self.daylight(z)
        falls = np.array([*self.sun, -1.0])
        # From above comes the sky's light, from below what the floor gives back
        around = around * (0.7 + 0.3 * normal[2])
        sun = sun * (0.85 * max(0.0, -falls @ normal) + behind * (1.0 - abs(normal[2])) + 0.05)
        if pattern is None:
            return Light(around, sun)
        if abs(normal[2]) < 0.7:
            pattern = self.curtain
        # The light comes down in curtains: a pattern on a wall changes slowly with depth
        lean = np.array([[1.0, 0.0, self.sun[0]], [0.0, 1.0, self.sun[1]]])
        scale = pattern.levels[0].shape[0] / self.period
        if abs(normal[2]) < 0.7:
            lean[:, 2] *= self.curtains
            scale *= 1.8  # narrow ones
        place = np.vstack([scale * self.turn @ lean @ piece, (0.0, 0.0, 1.0)])
        return Light(around, sun, pattern, place, self.contrast, shade)

    def build(self, rng: np.random.Generator) -> World:
        """Makes the surroundings, and works out how everything is lit."""
        angle = rng.uniform(0.0, math.tau)
        self.turn = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        )
        self.period = rng.uniform(1.2, 3.0)  # [m] of the ripples' pattern
        self.pattern = patterns()[rng.integers(PATTERNS)]
        self.curtain = patterns()[rng.integers(NETS)]  # on what stands upright: never bands
        self.curtains = rng.uniform(0.4, 1.5)
        self.waves = 0.015 * 8.0 ** rng.random()
        self.lights = [self._light_of(i) for i in range(len(self.pieces))]
        self.rod_lights = [self._light_of_rod(rod) for rod in self.rods]
        if self.picture is None:
            self._build_room(rng)
        return self

    def _light_of_rod(self, rod: Rod) -> Light:
        around, sun = self.daylight(float(rod.start[2] + rod.end[2]) / 2.0)
        return Light(0.7 * around * rod.tint, 0.4 * sun * rod.tint)

    def _light_of(self, i: int) -> Light:
        piece = self.pieces[i]
        flat = abs(piece.right[2]) + abs(piece.down[2]) < 1e-6
        shade = self._shade_on(i) if flat else None
        behind = {"behind": 0.05} if piece.look in ("crate", "insert") else {}
        light = self.light_on(self._corners[i], shade, self.pattern, **behind)
        tint, contrast, shine = np.array(piece.tint), light.contrast, {}
        if piece.look in props.PRINTED:
            # Bands of light on what hangs, soft spots on what lies
            tint, contrast = tint * self.white, (0.6 if flat else 1.5) * contrast
            pale = self.pale if piece.look.startswith("bin ") else 1.0
            shine = {"gloss": pale * self.gloss, "glow": self.glow * (0.5 if flat else 1.0)}
        around, sun = light.around * tint, light.sun * tint
        return replace(light, around=around, sun=sun, contrast=contrast, **shine)

    def _shade_on(self, i: int) -> Texture | None:
        """The shadows of what stands around a lying piece, such as a crate's walls on its
        bottom."""
        flat, shade = self._corners[i], np.full((48, 48), 255, np.uint8)
        normal = np.cross(flat[:, 0], flat[:, 1])
        reach = 1.0 + np.linalg.norm(flat[:, 0]) + np.linalg.norm(flat[:, 1])
        to_flat = np.linalg.pinv(flat[:2, :2])
        for j, other in enumerate(self._corners):
            if j == i or np.abs(other[:, 2] - flat[:, 2]).max() > reach:
                continue
            corners = (other @ [[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]]).T
            above = corners[:, 2] - flat[2, 2]
            if above.max() < 0.02:
                continue
            falls = corners[:, :2] + np.maximum(above, 0.0)[:, None] * self.sun
            on = (falls - flat[:2, 2]) @ to_flat.T
            cv2.fillConvexPoly(shade, np.round(on * 48 * 16).astype(np.int32), 0, cv2.LINE_AA, 4)
        if normal[2] == 0.0 or shade.min() == 255:
            return None
        return Texture(cv2.GaussianBlur(shade, (0, 0), 1.2))

    # Surroundings

    def _build_room(self, rng: np.random.Generator) -> None:
        length, width, depth = self.size
        plaster = rng.uniform((0.70, 0.75, 0.35), (0.98, 1.0, 0.90))
        floor = Texture(self._paint_floor(rng))
        ground = np.array([[length, 0.0, 0.0], [0.0, -width, width], [0.0, 0.0, -depth]])
        shade = Texture(self._shadows(rng))
        light = self.light_on(ground, shade, self.pattern)
        lit = replace(light, around=light.around * plaster, sun=light.sun * plaster)
        pieces, skins = [ground], [(floor, lit)]
        for x, y, along in (
            (0.0, width, (length, 0.0)),
            (length, 0.0, (-length, 0.0)),
            (length, width, (0.0, -width)),
            (0.0, 0.0, (0.0, width)),
        ):
            wall = np.array([[along[0], 0.0, x], [along[1], 0.0, y], [0.0, -depth, 0.0]])
            light = self.light_on(wall, pattern=self.pattern)
            lit = replace(light, around=light.around * plaster, sun=light.sun * plaster)
            pieces.append(wall)
            skins.append((Texture(self._paint_wall(rng, math.hypot(*along))), lit))
        self.room = np.array(pieces), skins

    def _paint_floor(self, rng: np.random.Generator) -> np.ndarray:
        """Plaster with lines of dark tiles, and what lies on it."""
        length, width, _ = self.size
        columns, rows = round(length / FLOOR_PIXEL), round(width / FLOOR_PIXEL)
        base = rng.integers(205, 240, (rows // 60, columns // 60), dtype=np.uint8, endpoint=True)
        floor = cv2.resize(base, (columns, rows), interpolation=cv2.INTER_LINEAR)

        def line(x0: float, y0: float, x1: float, y1: float) -> None:
            a, b = (round(min(max(x, 0.0), length) / FLOOR_PIXEL) for x in (x0, x1))
            c, d = (round(min(max(y, 0.0), width) / FLOOR_PIXEL) for y in (y0, y1))
            tiles = floor[c:d, a:b]
            tiles[:] = LINE
            tiles[::4], tiles[:, ::4] = GROUT, GROUT

        spacing, wide, along = rng.uniform(2.1, 3.2), rng.uniform(0.2, 0.33), rng.random() < 0.7
        for at in np.arange(rng.uniform(0.5, spacing), width if along else length, spacing):
            ends = (1.6, (length if along else width) - 1.6)
            if along:
                line(ends[0], at - wide / 2, ends[1], at + wide / 2)
            else:
                line(at - wide / 2, ends[0], at + wide / 2, ends[1])
            for end in ends:
                if along:
                    line(end - wide / 2, at - 0.5, end + wide / 2, at + 0.5)
                else:
                    line(at - 0.5, end - wide / 2, at + 0.5, end + wide / 2)
        if rng.random() < 0.6:
            for at in np.arange(
                rng.uniform(1.0, 5.0), length if along else width, rng.uniform(3.0, 6.0)
            ):
                if along:
                    line(at, 0.0, at + wide * 0.6, width)
                else:
                    line(0.0, at, length, at + wide * 0.6)
        for _ in range(rng.integers(0, 9)):  # cables
            points = np.cumsum(rng.normal(0.0, 0.5, (12, 2)), axis=0) + rng.uniform(
                (2, 2), (length - 2, width - 2)
            )
            smooth = cv2.resize(points.astype(np.float32), (2, 120), interpolation=cv2.INTER_CUBIC)
            curve = np.round(smooth / FLOOR_PIXEL * 16).astype(np.int32)
            cv2.polylines(
                floor,
                [curve],
                False,
                int(rng.integers(20, 90)),
                int(rng.integers(1, 4)),
                cv2.LINE_AA,
                4,
            )
        for _ in range(rng.integers(0, 6)):  # drains
            at = tuple(int(v / FLOOR_PIXEL) for v in rng.uniform((1, 1), (length - 1, width - 1)))
            cv2.circle(
                floor,
                at,
                round(rng.uniform(0.08, 0.2) / FLOOR_PIXEL),
                int(rng.integers(60, 160)),
                -1,
            )
        return floor

    def _paint_wall(self, rng: np.random.Generator, length: float) -> np.ndarray:
        """From the surface down to the floor."""
        columns, rows = round(length / WALL_PIXEL), round(self.size[2] / WALL_PIXEL)
        base = rng.integers(205, 235, (4, columns // 40), dtype=np.uint8, endpoint=True)
        wall = cv2.resize(base, (columns, rows), interpolation=cv2.INTER_LINEAR)

        def patch(x: float, z: float, w: float, h: float, value: int) -> None:
            a, b = (round(v / WALL_PIXEL) for v in (x - w / 2, x + w / 2))
            c, d = (round(v / WALL_PIXEL) for v in (z - h / 2, z + h / 2))
            wall[max(0, c) : max(0, d), max(0, a) : max(0, b)] = value

        if rng.random() < 0.8:
            top, high = rng.uniform(0.02, 0.25), rng.uniform(0.15, 0.4)
            patch(length / 2, top + high / 2, length, high, LINE + 15)
            patch(length / 2, top + high / 2, length, 0.03, 225)
        spacing, arm, double = rng.uniform(2.1, 3.2), rng.uniform(0.5, 0.9), rng.random() < 0.5
        if rng.random() < 0.85:
            high, wide = rng.uniform(0.6, 1.1), rng.uniform(0.2, 0.3)
            for x in np.arange(rng.uniform(0.5, spacing), length, spacing):
                patch(x, high, wide, 1.0, LINE)
                for z in (high - 0.2, high + 0.2) if double else (high,):
                    patch(x, z, arm, wide * 0.8, LINE)
        for x in np.arange(rng.uniform(0.5, 4.0), length, rng.uniform(2.5, 6.0)):
            at = (round(x / WALL_PIXEL), round(rng.uniform(1.0, 1.3) / WALL_PIXEL))
            cv2.circle(wall, at, 11, 90, -1)
            cv2.circle(wall, at, 6, 130, -1)
        for x in rng.uniform(0.0, length, rng.integers(0, 4)):  # pipes
            patch(
                x,
                self.size[2] / 2,
                rng.uniform(0.03, 0.12),
                self.size[2],
                int(rng.integers(50, 130)),
            )
        return wall

    def _shadows(self, rng: np.random.Generator) -> np.ndarray:
        """Where the props keep the sun from the floor."""
        length, width, depth = self.size
        shade = np.full((round(width / SHADE_PIXEL), round(length / SHADE_PIXEL)), 255, np.uint8)
        shapes = [(m @ [[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]]).T for m in self._corners]
        for rod in self.rods:
            across = np.cross(rod.end - rod.start, (*self.sun, -1.0))
            across *= max(rod.radius, 0.012) / (np.linalg.norm(across) + 1e-9)
            shapes.append(
                np.array(
                    [rod.start - across, rod.start + across, rod.end + across, rod.end - across]
                )
            )
        for corners in shapes:
            falls = corners[:, :2] + (corners[:, 2:] + depth) * self.sun
            falls[:, 1] = width - falls[:, 1]
            points = np.round(falls / SHADE_PIXEL * 16.0).astype(np.int32)
            cv2.fillConvexPoly(shade, points, 0, cv2.LINE_AA, 4)
        # The ripples move the light about, so nothing has a sharp edge
        off = rng.normal(0.0, 1.0, (2, *(n // 6 for n in shade.shape))).astype(np.float32)
        y, x = np.mgrid[: shade.shape[0], : shade.shape[1]].astype(np.float32)
        x, y = (
            v + 1.2 * cv2.resize(o, shade.shape[::-1]) for v, o in zip((x, y), off, strict=True)
        )
        shade = cv2.remap(shade, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.GaussianBlur(shade, (0, 0), 1.0)

    # Seeing it

    def things_in(self, canvas: Canvas) -> list[tuple[Prop, props.Thing]]:
        """Those that may be in the picture."""
        things, middles = self._things
        some = (
            self._in_view(canvas, middles - canvas.view.position, self._spans, 4.0)
            if things
            else ()
        )
        return [things[i] for i in np.flatnonzero(some)]

    def see(self, view: View, rng: np.random.Generator | None = None) -> Canvas:
        """With ``rng``, by a vehicle that casts a shadow."""
        canvas = Canvas(view, self.water)
        if self.picture is None:
            self._mirror(canvas)
            pieces, skins = self.room
            canvas.draw(self._seen(pieces, view), skins, room=True)
        else:
            canvas.light[:] = self.picture
        canvas.draw(*self._visible(canvas))
        if rng is not None:
            self._overshadow(canvas, rng)
        return canvas

    def _mirror(self, canvas: Canvas) -> None:
        """What is above the surface is the pool again, mirrored in it. The ripples leave little
        detail."""
        rows = canvas.above()
        if rows < 4:
            return
        half = canvas.part(rows, 2)
        pieces, skins = self.room
        half.draw(self._seen(pieces * FLIP, canvas.view), skins, room=True)
        half.draw(*self._visible(half, mirrored=True))
        half.ripple(slopes(), np.diag((256 / 5.0, 256 / 5.0, 1.0)), self.waves)
        size = (2 * half.width, 2 * half.height)
        for whole, small in ((canvas.light, half.light), (canvas.near, half.near)):
            whole[:rows] = cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)[
                :rows, : canvas.width
            ]

    @staticmethod
    def _seen(pieces: np.ndarray, view: View) -> np.ndarray:
        """In the camera's frame."""
        pieces = pieces.copy()
        pieces[:, :, 2] -= view.position
        return view.rotation.T @ pieces

    def _visible(
        self, canvas: Canvas, mirrored: bool = False
    ) -> tuple[np.ndarray, list[tuple[Texture, Light]]]:
        """The pieces and rods in view and what they look like, the farthest first."""
        view = canvas.view
        corners, starts, ends = self._corners, self._starts, self._ends
        if mirrored:
            corners, starts, ends = corners * FLIP, starts * FLIP[:, 0], ends * FLIP[:, 0]
        middles = corners @ (0.5, 0.5, 1.0) - view.position
        some = np.flatnonzero(self._in_view(canvas, middles, self._reach, 1.5, mirrored))
        pieces = self._seen(corners[some], view)
        # Mirrored, a piece's front is on its other side
        behind = (np.linalg.det(pieces) < 0.0) != mirrored
        skins = []
        for i, back in zip(some, behind, strict=True):
            piece = self.pieces[i]
            skins.append(
                (self.looks[piece.back if back and piece.back else piece.look], self.lights[i])
            )

        middles_of_rods = (starts + ends) / 2.0 - view.position
        half = np.linalg.norm(ends - starts, axis=1) / 2.0 + self._radii
        wide = 2.0 * self._radii * canvas.matrix[0, 0] > 0.4 * np.linalg.norm(
            middles_of_rods, axis=1
        )
        rods = np.flatnonzero(wide & self._in_view(canvas, middles_of_rods, half, 1.5, mirrored))
        a, b = ((points[rods] - view.position) @ view.rotation for points in (starts, ends))
        across = np.cross(b - a, a + b)
        across *= 2.0 * self._radii[rods, None] / (np.linalg.norm(across, axis=1)[:, None] + 1e-12)
        pieces = np.concatenate([pieces, np.stack([across, b - a, a - across / 2.0], axis=2)])
        skins += [(self.looks["rod"], self.rod_lights[i]) for i in rods]
        distances = np.linalg.norm(np.concatenate([middles[some], middles_of_rods[rods]]), axis=1)
        order = np.argsort(-distances, kind="stable")
        return pieces[order], [skins[i] for i in order]

    @staticmethod
    def _in_view(
        canvas: Canvas, middles: np.ndarray, reach: np.ndarray, least: float, mirrored: bool = False
    ) -> np.ndarray:
        """Which of what is within ``reach`` [m] of ``middles`` shows, being ``least`` pixels
        large."""
        there = middles @ canvas.view.rotation
        distance = np.linalg.norm(there, axis=1)
        inside = distance < np.inf
        for side, limit in ((0, canvas.width), (1, canvas.height)):
            focal, middle = canvas.matrix[side, side], canvas.matrix[side, 2]
            for sign, edge in ((-1.0, -middle / focal), (1.0, (limit - middle) / focal)):
                # Beyond the plane through the lens and this edge of the image
                beyond = sign * (there[:, side] - edge * there[:, 2]) / math.hypot(1.0, edge)
                inside &= beyond < reach
        inside |= distance < reach
        focal = canvas.matrix[0, 0]
        far = MIRRORED if mirrored else np.inf
        return inside & (reach * 2.0 * focal > least * distance) & (distance < far)

    def _overshadow(self, canvas: Canvas, rng: np.random.Generator) -> None:
        """The vehicle's own shadow, on whatever is below it."""
        view, step = canvas.view, 6
        near = np.maximum(canvas.near[::step, ::step], 1e-3)
        y, x = (n + 0.5 for n in np.mgrid[: canvas.height : step, : canvas.width : step])
        rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ (view.rotation @ canvas.rays).T
        points = rays / near[..., None]
        falls = points[..., :2] + points[..., 2:] * self.sun
        rough = rng.normal(0.0, 0.05, (2, 9, 11))
        falls += np.stack(
            [cv2.resize(r, x.shape[::-1], interpolation=cv2.INTER_CUBIC) for r in rough], axis=-1
        )
        ahead = view.rotation @ (0.0, -1.0, 0.0)
        turn = math.atan2(ahead[1], ahead[0])
        c, s = math.cos(turn), math.sin(turn)
        # The camera is behind the vehicle's middle
        u, v = falls[..., 0] * c + falls[..., 1] * s - 0.23, falls[..., 1] * c - falls[..., 0] * s
        hull = (np.abs(u) < 0.36) & (np.abs(v) < 0.18)
        arms = (np.abs(np.abs(u) - 0.27) < 0.09) & (np.abs(v) < 0.38)
        dark = cv2.GaussianBlur((hull | arms).astype(np.float32), (0, 0), 0.8)
        dark = cv2.resize(dark, (canvas.width, canvas.height), interpolation=cv2.INTER_LINEAR)
        around, sun = self.daylight(-1.5)
        left = (0.9 * around / (around + sun)).astype(np.float32)
        canvas.light *= 1.0 - dark[..., None] * (1.0 - left)


@lru_cache
def patterns() -> list[Texture]:
    """The light that ripples focus on what is below them, as nets and as bands. Each repeats."""
    made, size = [], 512
    y, x = np.mgrid[:size, :size]
    for seed in range(PATTERNS):
        rng = np.random.default_rng((7, seed))
        # How many waves there are, how much they run one way, and how far they bend the light [px]
        lengths = ((4.0, 14.0), (6.0, 22.0), (9.0, 34.0))[seed % 3]
        slope = _waves(
            rng, size, lengths, 0.4 * (seed % 2) if seed < NETS else rng.uniform(1.0, 2.5)
        )
        reach = rng.uniform(2.0, 5.0) * slope / slope.std()
        light = np.zeros((size, size))
        # Where the light that goes in at each point ends up
        for part in (0.25, 0.75):
            u, v = x + part + reach[0], y + part + reach[1]
            i, j = np.floor(u).astype(int), np.floor(v).astype(int)
            for di, wi in ((0, 1.0 - (u - i)), (1, u - i)):
                for dj, wj in ((0, 1.0 - (v - j)), (1, v - j)):
                    spot = ((j + dj) % size * size + (i + di) % size).ravel()
                    light += np.bincount(spot, (wi * wj).ravel(), size * size).reshape(size, size)
        # As sharp as a few millimetres, or blurred by small ripples
        soft = (1.0, 2.0, 3.5)[seed // 2 % 3]
        light = cv2.GaussianBlur(np.pad(light, 12, mode="wrap"), (0, 0), soft)[12:-12, 12:-12]
        made.append(
            Texture(np.clip(light / light.mean() * EVEN, 0.0, 255.0).astype(np.uint8), wraps=True)
        )
    return made


@lru_cache
def slopes() -> Texture:
    """Of the ripples, as one sees them in what the surface mirrors. It repeats."""
    slope = _waves(np.random.default_rng(3), 256, (4.0, 30.0), 1.0)
    slope = np.clip(128.0 + 48.0 * slope / slope.std(), 0.0, 255.0).astype(np.uint8)
    return Texture(np.ascontiguousarray(slope.transpose(1, 2, 0)), wraps=True)


def _waves(
    rng: np.random.Generator, size: int, lengths: tuple[float, float], along: float
) -> np.ndarray:
    """The slopes in x and y of waves that repeat after ``size``, the more ``along`` the more they
    run one way."""
    k = np.fft.fftfreq(size) * size
    kx, ky = np.meshgrid(k, k)
    size_of = np.hypot(kx, ky)
    band = (size_of > lengths[0]) & (size_of < lengths[1])
    direction = rng.uniform(0.0, math.pi)
    one_way = np.exp(along * np.cos(2.0 * (np.arctan2(ky, kx) - direction)))
    wave = (
        band
        * one_way
        / np.maximum(size_of, 1.0) ** 1.5
        * np.exp(2j * math.pi * rng.random((size, size)))
    )
    return np.stack([np.fft.ifft2(1j * k_ * wave).real for k_ in (kx, ky)])
