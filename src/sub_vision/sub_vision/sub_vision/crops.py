"""Closer looks: shrunk to a network's input, a frame loses poles beyond 5 m, pictures beyond 3."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from sub_vision.detection import Detection, View

WORTHWHILE_SHRINK = 0.8
MIN_RANGE = 0.5  # [m]
MAX_RANGE = 20.0  # [m]
AIM = {"gate": -0.4}  # [m] above a prop's origin: the gate's is its top bar
SAME_THING_OVERLAP = 0.45


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    width: int
    height: int

    def of(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.height, self.x : self.x + self.width]


def shrink(size: tuple[int, int], input_size: tuple[int, int]) -> float:
    """Image pixels per input pixel."""
    return max(size[0] / input_size[0], size[1] / input_size[1])


def _region(x: float, y: float, scale: float, view: View, input_size: tuple[int, int]) -> Region:
    width, height = (
        min(round(side * scale), limit) for side, limit in zip(input_size, view.size, strict=True)
    )
    return Region(
        int(np.clip(x - width / 2, 0, view.size[0] - width)),
        int(np.clip(y - height / 2, 0, view.size[1] - height)),
        width,
        height,
    )


def close_ups(
    view: View,
    known: Mapping[str, tuple[np.ndarray, np.ndarray]],
    spans: Mapping[str, float],
    zoom: float,
    input_size: tuple[int, int],
) -> tuple[dict[str, Region], bool]:
    regions, lost = {}, False
    worth = WORTHWHILE_SHRINK * shrink(view.size, input_size)
    for name, span in spans.items():
        if name not in known:
            lost = True
            continue
        position, covariance = known[name]
        aim = np.array([0.0, 0.0, AIM.get(name, 0.0)]) + position - view.position
        x, y, depth = aim @ view.rotation
        if not MIN_RANGE < depth < MAX_RANGE:
            continue
        focal = view.matrix[0, 0] / depth  # [px/m]
        u, v = x * focal + view.matrix[0, 2], y * focal + view.matrix[1, 2]
        sigma = np.sqrt(np.linalg.eigvalsh(covariance)[-1])
        reach = (span / 2 + 2 * sigma) * focal
        if not (-reach < u < view.size[0] + reach and -reach < v < view.size[1] + reach):
            continue
        if span * focal / input_size[0] > worth:
            continue
        scale = max(1.0 / zoom, 2 * reach / input_size[0])
        if scale > worth:
            lost = True
        else:
            regions[name] = _region(u, v, scale, view, input_size)
    return regions, lost


def sweep(view: View, input_size: tuple[int, int]) -> list[Region]:
    """The horizon, half overlapping: what is small is whole in one."""
    up = view.rotation[2]
    if WORTHWHILE_SHRINK * shrink(view.size, input_size) < 1.0 or abs(up[1]) < 0.5:
        return []
    row = view.matrix[1, 2] - view.matrix[1, 1] * up[2] / up[1]
    width = view.size[0] - input_size[0]
    parts = 1 + int(np.ceil(2 * width / input_size[0]))
    return [
        _region(x + input_size[0] / 2, row, 1.0, view, input_size)
        for x in np.linspace(0, width, parts)
    ]


def whole(found: Iterable[Detection], region: Region, view: View, pixel: float) -> list[Detection]:
    """What the crop's border cuts goes on beyond its box."""
    margin = 2 * max(pixel, 1.0)
    right, bottom = region.x + region.width, region.y + region.height
    low = (region.x + margin if region.x else -np.inf, region.y + margin if region.y else -np.inf)
    high = (
        right - margin if right < view.size[0] else np.inf,
        bottom - margin if bottom < view.size[1] else np.inf,
    )
    return [d for d in found if (d.box[:2] > low).all() and (d.box[2:] < high).all()]


def merge(found: Iterable[tuple[Detection, float]]) -> list[Detection]:
    """One per thing, best first: the likeliest label, with the sharpest look's box and keypoints."""
    found = sorted(found, key=lambda f: -f[0].score)
    if not found:
        return []
    same = _same(np.array([d.box for d, _ in found]), np.array([pixel for _, pixel in found]))
    kept: list[int] = []
    for i, (new, pixel) in enumerate(found):
        those = np.flatnonzero(same[i, kept])
        if not those.size:
            kept.append(i)
            continue
        old, old_pixel = found[kept[those[0]]]
        better = (new.keypoints is None, pixel) < (old.keypoints is None, old_pixel)
        if new.label == old.label and better:
            found[i] = replace(new, score=old.score), pixel
            kept[those[0]] = i
    return [found[i][0] for i in kept]


def _same(boxes: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """``(N, N)``. Boxes are grown, as a pole's is as narrow as its error."""
    grow = np.maximum(pixels[:, None], pixels)[..., None] * (-1.0, -1.0, 1.0, 1.0)
    p, q = boxes[:, None] + grow, boxes + grow
    low, high = np.maximum(p[..., :2], q[..., :2]), np.minimum(p[..., 2:], q[..., 2:])
    overlap = np.prod(np.clip(high - low, 0.0, None), axis=2)
    both = np.prod(p[..., 2:] - p[..., :2], axis=2) + np.prod(q[..., 2:] - q[..., :2], axis=2)
    return overlap > SAME_THING_OVERLAP * (both - overlap)
