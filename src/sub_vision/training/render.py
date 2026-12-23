"""Draws flat pieces under water as a camera sees them, with numpy and OpenCV alone: no GPU and no
simulator.

Light is linear here, in OpenCV's order (blue, green, red), until `Camera` makes a picture of it.
What is at a range r [m] arrives, in each colour on its own, as

    what it reflects * exp(-direct r) + veil * (1 - exp(-scattered r))

Points are in the camera's optical frame (x right, y down, z ahead) or, where it says so, in the
pool's (z up, 0 at the surface).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
import sources  # noqa: F401

from sub_vision.detection import View

NEAREST = 0.05  # [m] ahead of the lens
# [px] parts of a large piece, each drawn from the copy of its texture that fits there, and of one
# that fills little of the rectangle around it
BLOCK, THIN_BLOCK = 240, 64
NODES = 32  # [px] between the points at which the water is worked out
SMALL = 900  # [px] pieces of so few get one light all over
UNIT = np.array([[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
# From what a picture file holds to light, and the ripples' light: 64 is as much as without them
LINEAR = (np.arange(256, dtype=np.float32) / 255.0) ** 2.2
EVEN = 64
WARP = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP


class Texture:
    """A picture and smaller copies of it. ``opaque``, if some of it is a hole, says where it is
    not."""

    def __init__(self, image: np.ndarray, opaque: np.ndarray | None = None, wraps: bool = False):
        self.levels, self.opaque = _smaller(image), None if opaque is None else _smaller(opaque)
        self.border = cv2.BORDER_WRAP if wraps else cv2.BORDER_REPLICATE

    def level(self, shrinks: float) -> int:
        """The copy to use where so many pixels of the picture fall on one of the image."""
        return min(max(int(math.log2(max(shrinks, 1e-6)) + 0.4), 0), len(self.levels) - 1)


def _smaller(image: np.ndarray) -> list[np.ndarray]:
    levels = [image]
    while min(levels[-1].shape[:2]) >= 4 and max(levels[-1].shape[:2]) >= 16:
        height, width = levels[-1].shape[:2]
        size = (width // 2, height // 2)
        levels.append(cv2.resize(levels[-1], size, interpolation=cv2.INTER_AREA))
    return levels


@dataclass(frozen=True)
class Water:
    """By colour. ``down`` is how fast daylight fades with depth."""

    direct: np.ndarray  # [1/m]
    scattered: np.ndarray  # [1/m]
    veil: np.ndarray
    down: np.ndarray  # [1/m]


@dataclass(frozen=True)
class Light:
    """What falls on a piece, by colour: ``around`` from all sides, and ``sun`` through the ripples,
    which focus it in a ``pattern`` (`EVEN` where they do not) that ``place`` puts on the piece,
    from its fractions to the pattern's pixels. ``shade``, over the piece, is 255 where the sun gets
    to. ``gloss`` is the share of its picture that a shining sheet loses to the light it mirrors,
    and ``glow`` how much red light red print gives off for the green that falls on it."""

    around: np.ndarray
    sun: np.ndarray
    pattern: Texture | None = None
    place: np.ndarray | None = None
    contrast: float = 1.0
    shade: Texture | None = None
    gloss: float = 0.0
    glow: float = 0.0


@dataclass(frozen=True)
class Camera:
    """What a camera makes of the light. Lengths in pixels of the image."""

    gains: np.ndarray  # white balance
    saturation: float = 1.3
    # The mean of the picture's light, to the power 1/2.2; None leaves the light as it is
    brightness: float | None = 0.48
    contrast: float = 1.0
    blur: float = 0.6  # sigma
    motion: tuple[float, float] = (0.0, 0.0)  # x, y while the shutter is open
    noise: float = 2.0  # of 255
    grain: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def develop(self, light: np.ndarray) -> np.ndarray:
        if self.blur > 0.2:
            light = cv2.GaussianBlur(light, (0, 0), self.blur)
        if math.hypot(*self.motion) > 1.0:
            light = cv2.filter2D(light, -1, _streak(self.motion))
        weights = np.array([0.1, 0.6, 0.3])
        colours = self.saturation * np.eye(3) + (1.0 - self.saturation) * weights
        colours = colours * self.gains
        if self.brightness is not None:
            # As automatic exposure does it: the mean of what there is, up to white
            sample = np.maximum(light[::9, ::9].reshape(-1, 3) @ colours.T, 0.0)
            for _ in range(5):
                mean = float((np.minimum(sample, 1.0) @ weights).mean()) + 1e-6
                more = self.brightness**2.2 / mean
                sample, colours = sample * more, colours * more
        light = cv2.transform(light, colours.astype(np.float32))
        # A square root makes the noise of light even, and is near the curve that pictures have
        root = cv2.sqrt(np.maximum(light, 0.0, out=light))
        if self.noise > 0.0:
            root = cv2.scaleAdd(self._noise(root.shape), self.noise / 255.0, root)
        steps = np.arange(256) / 255.0
        curve = np.clip(0.5 + (steps ** (2.0 / 2.2) - 0.5) * self.contrast, 0.0, 1.0)
        bright = cv2.convertScaleAbs(np.maximum(root, 0.0, out=root), alpha=255.0)
        return cv2.LUT(bright, np.round(curve * 255.0).astype(np.uint8))

    def _noise(self, shape: tuple[int, ...]) -> np.ndarray:
        """Grain a little coarser than a pixel, from a sheet of it that is made once."""
        height, width = shape[:2]
        sheet = _grain(height + 64, width + 64)
        y, x = self.grain.integers(0, 64, 2)
        return sheet[y : y + height, x : x + width]


_sheets: dict[tuple[int, int], np.ndarray] = {}


def _grain(height: int, width: int) -> np.ndarray:
    if (height, width) not in _sheets:
        sheet = np.random.default_rng(1).standard_normal((height, width, 3), np.float32)
        sheet = 0.6 * sheet + 1.6 * cv2.GaussianBlur(sheet, (0, 0), 0.9)
        _sheets[height, width] = sheet / sheet.std()
    return _sheets[height, width]


def _streak(motion: tuple[float, float]) -> np.ndarray:
    half = np.array(motion) / 2.0
    size = 2 * int(np.ceil(np.abs(half).max())) + 1
    kernel = np.zeros((size, size), np.uint8)
    ends = [tuple(int(v) for v in np.round((size // 2 + s * half) * 256.0)) for s in (-1, 1)]
    cv2.line(kernel, *ends, 255, 1, cv2.LINE_AA, 8)
    return kernel.astype(np.float32) / kernel.sum()


def ahead(polygon: np.ndarray) -> np.ndarray:
    """The part of a convex polygon that is not behind the lens."""
    if polygon[:, 2].min() >= NEAREST:
        return polygon
    kept = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        if a[2] >= NEAREST:
            kept.append(a)
        if (a[2] >= NEAREST) != (b[2] >= NEAREST):
            kept.append(a + (b - a) * (NEAREST - a[2]) / (b[2] - a[2]))
    return np.array(kept).reshape(-1, 3)


class Canvas:
    """The light that reaches a camera without lens distortion, and ``near``, one over the depth of
    what it comes from [1/m], 0 where there is nothing yet."""

    def __init__(self, view: View, water: Water):
        self.view, self.water = view, water
        self.width, self.height = view.size
        self.matrix = np.asarray(view.matrix, dtype=float)
        self.light = np.zeros((self.height, self.width, 3), np.float32)
        self.near = np.zeros((self.height, self.width), np.float32)
        self.rays = np.linalg.inv(self.matrix)
        self._up = view.rotation[2]

    def pixels(self, points: np.ndarray) -> np.ndarray:
        seen = points @ self.matrix.T
        return seen[:, :2] / seen[:, 2:]

    def draw(
        self, pieces: np.ndarray, skins: Sequence[tuple[Texture, Light]], room: bool = False
    ) -> None:
        """Every piece has its edges to the right and down and its upper left corner as columns. It
        is drawn where nothing is nearer; from behind it is seen mirrored. The walls of a ``room``
        hide nothing of each other, and nothing else is there yet."""
        if not len(pieces):
            return
        corners = np.swapaxes(pieces @ UNIT, 1, 2)
        in_front = corners[..., 2].min(axis=1) >= NEAREST
        seen = corners @ self.matrix.T
        outlines = seen[..., :2] / np.where(in_front[:, None], seen[..., 2], 1.0)[..., None]
        in_pixels = self.matrix @ pieces
        flat = np.abs(np.linalg.det(in_pixels)) > 1e-9  # not edge on
        in_pixels[~flat] = np.eye(3)
        # From a pixel to the fractions along the edges, each over the depth, and one over that
        to_pieces = np.linalg.inv(in_pixels)
        for i in np.flatnonzero(flat):
            outline = outlines[i]
            if not in_front[i]:
                polygon = ahead(corners[i])
                if len(polygon) < 3:
                    continue
                outline = self.pixels(polygon)
            (x0, y0), (x1, y1) = outline.min(axis=0).tolist(), outline.max(axis=0).tolist()
            x0, y0 = max(math.floor(x0), 0), max(math.floor(y0), 0)
            x1, y1 = min(math.ceil(x1), self.width), min(math.ceil(y1), self.height)
            if x1 > x0 and y1 > y0:
                self._draw(to_pieces[i], outline, (x0, y0, x1, y1), *skins[i], room)

    def _draw(self, to_piece, outline, box, texture: Texture, light: Light, room: bool) -> None:
        x0, y0, x1, y1 = box
        cover = _cover(outline - (x0, y0), x1 - x0, y1 - y0)
        thin = 2.5 * cv2.countNonZero(cover) < cover.size
        size = THIN_BLOCK if thin else BLOCK
        down, across = max(1, round((y1 - y0) / size)), max(1, round((x1 - x0) / size))
        for i in range(down):
            top, bottom = y0 + (y1 - y0) * i // down, y0 + (y1 - y0) * (i + 1) // down
            for j in range(across):
                left, right = x0 + (x1 - x0) * j // across, x0 + (x1 - x0) * (j + 1) // across
                part = cover[top - y0 : bottom - y0, left - x0 : right - x0]
                if down == across == 1 or part.any():
                    block = (left, top, right - left, bottom - top)
                    self._draw_block(to_piece, block, part, texture, light, room)

    def _draw_block(
        self, to_piece, block, cover: np.ndarray, texture: Texture, light: Light, room: bool
    ) -> None:
        left, top, width, height = block
        here = np.s_[top : top + height, left : left + width]
        to_piece = to_piece @ ((1.0, 0.0, left + 0.5), (0.0, 1.0, top + 0.5), (0.0, 0.0, 1.0))
        a, b, c = to_piece[2].tolist()
        near = (
            np.arange(width, dtype=np.float32) * a
            + (np.arange(height, dtype=np.float32) * b + c)[:, None]
        )
        near = near.astype(np.float32)
        whole = room and cover.min() == 255
        if not whole:
            alpha = cover * np.float32(1.0 / 255.0)
            if not room:
                alpha *= near > self.near[here] * np.float32(0.998)
                if not alpha.any():
                    return

        rows, columns = texture.levels[0].shape[:2]
        # How far on the piece one pixel is, in the middle of the block
        u, v, w = (to_piece @ (width / 2.0, height / 2.0, 1.0)).tolist()
        steps = (to_piece[:2, :2] - np.outer((u / w, v / w), to_piece[2, :2])) / w
        (p, q), (r, s) = steps.tolist()
        shrinks = math.sqrt(
            math.hypot(p * columns, r * rows) * math.hypot(q * columns, s * rows) + 1e-12
        )
        level = texture.level(shrinks)
        colours = _warp(texture.levels[level], to_piece, width, height, texture.border)
        if texture.opaque is not None:
            alpha *= _warp(
                texture.opaque[level], to_piece, width, height, texture.border
            ) / np.float32(255.0)
        linear = LINEAR if not light.gloss else LINEAR + np.float32(light.gloss) * (1.0 - LINEAR)
        reflected = cv2.LUT(colours if colours.ndim == 3 else cv2.merge([colours] * 3), linear)

        flat, lit = light.around + light.sun, None
        if light.pattern is not None and width * height > SMALL:
            lit = self._sunlight(light, to_piece, steps, width, height)
        glow = _redness(colours) * np.float32(light.glow) if light.glow else 0.0
        if lit is None:
            reflected[..., 2] += glow * np.float32(flat[1] / flat[2])
        else:
            reflected *= lit
            reflected[..., 2] += glow * lit[..., 1]
            flat = 1.0
        through, haze = self._water((a, b, c), block, flat)
        reflected *= through
        reflected += haze
        there = self.light[here]
        if whole:
            there[:] = reflected
            self.near[here] = near
            return
        reflected -= there
        reflected *= cv2.merge([alpha] * 3)
        there += reflected
        np.copyto(self.near[here], near, where=alpha > 0.5)

    def _sunlight(
        self, light: Light, to_piece, steps, width: int, height: int
    ) -> np.ndarray | None:
        """None where the pattern is too fine to see. Worked out for every other pixel."""
        size = light.pattern.levels[0].shape[0]
        shrinks = np.hypot(*(light.place[:2, :2] @ steps))
        shrinks = math.sqrt(shrinks[0] * shrinks[1] + 1e-12)
        if shrinks > size / 24.0 and light.shade is None:
            return None
        level = light.pattern.level(2.0 * shrinks)
        scale = light.pattern.levels[level].shape[0] / size
        half = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
        few = ((width + 1) // 2, (height + 1) // 2)
        place = np.diag((scale, scale, 1.0)) @ light.place @ to_piece @ half
        pattern = cv2.warpPerspective(
            light.pattern.levels[level], place, few, flags=WARP, borderMode=cv2.BORDER_WRAP
        )
        gains = np.maximum(1.0 + light.contrast * (np.arange(256.0) / EVEN - 1.0), 0.05)
        gains = (gains[:, None] * light.sun).astype(np.float32)
        around = light.around.astype(np.float32)
        pattern = cv2.merge([pattern] * 3)
        if light.shade is None:
            lit = cv2.LUT(pattern, (gains + around)[None])
        else:
            shade = _warp(light.shade.levels[0], to_piece @ half, *few, cv2.BORDER_REPLICATE)
            lit = cv2.LUT(pattern, gains[None])
            lit *= cv2.merge([shade * np.float32(1.0 / 255.0)] * 3)
            lit += around
        return cv2.resize(lit, (width, height), interpolation=cv2.INTER_LINEAR)

    def _water(self, plane, block, colour) -> tuple[np.ndarray, np.ndarray]:
        """What is left of light from a ``plane`` of one over the depth, tinted by ``colour``, and
        what the water adds: worked out at a few points, between which it changes smoothly."""
        left, top, width, height = block
        a, b, c = plane
        if width * height <= SMALL:
            x, y = width / 2.0, height / 2.0
            ray = self.rays @ (left + x + 0.5, top + y + 0.5, 1.0)
            size = math.sqrt(ray @ ray)
            distance = size / max(a * x + b * y + c, 1e-3)
            through = np.exp(-self.water.direct * distance) * colour
            veil = self.water.veil * math.exp(0.8 * float(ray @ self._up) / size)
            haze = veil * (1.0 - np.exp(-self.water.scattered * distance))
            return through.astype(np.float32), haze.astype(np.float32)
        nodes = tuple(max(2, -(-n // NODES) + 1) for n in (width, height))
        x = (np.arange(nodes[0]) + 0.5) * width / nodes[0]
        y = (np.arange(nodes[1]) + 0.5)[:, None] * height / nodes[1]
        there = np.maximum(a * x + b * y + c, 1e-3)
        rays = np.empty((nodes[1], nodes[0], 3))
        rays[..., 0], rays[..., 1], rays[..., 2] = x + left + 0.5, y + top + 0.5, 1.0
        rays = rays @ self.rays.T
        size = np.sqrt((rays**2).sum(axis=-1))[..., None]
        ranges = size / there[..., None]
        through = np.exp(-self.water.direct * ranges) * colour
        veil = self.water.veil * np.exp(
            0.8 * (rays @ self._up)[..., None] / size
        )  # stronger from above
        haze = veil * (1.0 - np.exp(-self.water.scattered * ranges))
        return tuple(
            cv2.resize(v.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
            for v in (through, haze)
        )

    def above(self) -> int:
        """Down to which row a ray may go up, to the water's surface."""
        up = self._up @ self.rays
        rows = up[1] * (np.arange(self.height) + 0.5) + up[2]
        rows += np.maximum(up[0] * 0.5, up[0] * (self.width - 0.5))
        going_up = np.flatnonzero(rows > 0.0)
        return int(going_up.max()) + 1 if len(going_up) else 0

    def drift(self, rng: np.random.Generator, count: int) -> None:
        """Particles before everything, the nearer the larger and the more out of focus."""
        for _ in range(count):
            size = rng.uniform(0.6, 1.5) / rng.uniform(0.15, 1.0)
            around = int(3.0 * size) + 1
            x, y = (int(rng.integers(around, n - around)) for n in (self.width, self.height))
            spot = np.arange(-around, around + 1, dtype=np.float32)
            spot = np.exp(-(spot**2) / (2.0 * size**2))
            bright = rng.uniform(0.1, 0.6) / max(1.0, size) * self.water.veil
            glow = np.outer(spot, spot)[..., None] * (bright + 0.02).astype(np.float32)
            self.light[y - around : y + around + 1, x - around : x + around + 1] += glow

    def part(self, rows: int, smaller: int) -> Canvas:
        """An empty one of the first ``rows``, with so many times fewer pixels each way."""
        size = (-(-self.width // smaller), -(-rows // smaller))
        matrix = self.matrix / [[smaller], [smaller], [1.0]]
        return Canvas(replace(self.view, matrix=matrix, size=size), self.water)

    def ripple(self, slopes: Texture, place: np.ndarray, strength: float) -> None:
        """Breaks up what is there as if it was mirrored in the water's surface. ``slopes`` are the
        ripples' (two channels, 128 none), ``place`` takes the surface's x, y [m] to their
        pixels."""
        depth = -float(self.view.position[2])
        # Where each ray meets the surface
        to_surface = self.view.rotation @ self.rays
        meets = depth * to_surface[:2] + np.outer(self.view.position[:2], to_surface[2])
        homography = (
            place @ np.vstack([meets, to_surface[2]]) @ ((1, 0, 0.5), (0, 1, 0.5), (0, 0, 1))
        )
        size = (self.width, self.height)
        slope = cv2.warpPerspective(
            slopes.levels[0], homography, size, flags=WARP, borderMode=cv2.BORDER_WRAP
        )
        slope = cv2.LUT(slope, (np.arange(256, dtype=np.float32) - 128.0) / 64.0)
        x, y = (
            np.arange(self.width, dtype=np.float32),
            np.arange(self.height, dtype=np.float32)[:, None],
        )
        up = to_surface[2].astype(np.float32)
        climb = up[0] * x + (up[1] * y + up[2])
        # Waves far away hide behind each other
        reach = np.clip(6.0 * climb + 0.15, 0.15, 1.0) * np.float32(strength * self.matrix[0, 0])
        across, down = x + 0.4 * reach * slope[..., 0], y + reach * slope[..., 1]
        # Below the waterline nothing is mirrored: a wave that reaches there shows what is right
        # above it
        last = self.height - 1 - np.argmax(self.near[::-1] > 0.0, axis=0)
        rows = np.minimum(np.arange(self.height)[:, None], last)
        light = self.light[rows, np.arange(self.width)]
        self.light = cv2.remap(
            light, across, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        self.light *= np.clip(1.0 + 0.5 * slope[..., 1:], 0.3, 2.0)


def _cover(outline: np.ndarray, width: int, height: int) -> np.ndarray:
    """How much of each pixel a convex polygon covers, of 255."""
    fine = 4 if width * height < 12000 else 1
    mask = np.zeros((height * fine, width * fine), np.uint8)
    points = np.round((outline * fine - 0.5) * 256.0).astype(np.int32)
    cv2.fillConvexPoly(mask, points, 255, cv2.LINE_8 if fine > 1 else cv2.LINE_AA, 8)
    return mask if fine == 1 else cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)


def _redness(colours: np.ndarray) -> np.ndarray:
    blue, green, red = cv2.split(colours)
    return cv2.LUT(cv2.subtract(red, cv2.max(blue, green)), LINEAR)


def _warp(
    image: np.ndarray, to_piece: np.ndarray, width: int, height: int, border: int
) -> np.ndarray:
    rows, columns = image.shape[:2]
    homography = np.array([[columns, 0.0, -0.5], [0.0, rows, -0.5], [0.0, 0.0, 1.0]]) @ to_piece
    return cv2.warpPerspective(image, homography, (width, height), flags=WARP, borderMode=border)
