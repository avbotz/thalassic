"""Closer looks. A frame is shrunk three times to fit a network, which loses poles beyond 5 m and
pictures beyond 3 m; a part of it at the camera's own resolution, or magnified, reaches two to three
times as far."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from sub_vision.detection import Detection, View

# A crop has to shrink less than this share of what the whole frame does, or it shows little more
WORTH = 0.8
MAX_RANGE = 20.0  # [m]
# What to look at when not the prop's origin: the gate's is its top bar. Above it [m]
AIM = {"gate": -0.4}
# Overlap of two boxes, each grown by a pixel of the coarser look, that makes them the same thing
SAME = 0.45


@dataclass(frozen=True)
class Region:
    """A part of an image, in its pixels."""

    x: int
    y: int
    width: int
    height: int

    def of(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.height, self.x : self.x + self.width]


def shrink(size: tuple[int, int], input_size: tuple[int, int]) -> float:
    """How many times an image is shrunk to fit a network's input."""
    return max(size[0] / input_size[0], size[1] / input_size[1])


def _region(x: float, y: float, scale: float, view: View, input_size: tuple[int, int]) -> Region:
    """What fills the input when shrunk ``scale`` times, around x, y but inside the image."""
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
    """The parts of a frame worth a closer look, by prop. ``spans`` are the props wanted with how
    many metres around each to show, ``zoom`` how many times to magnify at most, and ``known`` the
    props' positions with their covariances. Also whether one of them is not known, or not well
    enough to aim at."""
    regions, lost = {}, False
    worth = WORTH * shrink(view.size, input_size)
    for name, span in spans.items():
        if name not in known:
            lost = True
            continue
        position, covariance = known[name]
        aim = np.array([0.0, 0.0, AIM.get(name, 0.0)]) + position - view.position
        x, y, depth = aim @ view.rotation
        if not 0.5 < depth < MAX_RANGE:
            continue
        focal = view.matrix[0, 0] / depth  # pixels per metre there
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
    """The horizon in parts at the camera's resolution, left to right. Half overlaps half, so that
    what is small enough to need them is whole in one."""
    up = view.rotation[2]  # odom's z in the camera's axes
    if WORTH * shrink(view.size, input_size) < 1.0 or abs(up[1]) < 0.5:  # or looking down
        return []
    row = view.matrix[1, 2] - view.matrix[1, 1] * up[2] / up[1]
    width = view.size[0] - input_size[0]
    parts = 1 + int(np.ceil(2 * width / input_size[0]))
    return [
        _region(x + input_size[0] / 2, row, 1.0, view, input_size)
        for x in np.linspace(0, width, parts)
    ]


def whole(found: Iterable[Detection], region: Region, view: View, pixel: float) -> list[Detection]:
    """What a crop shows whole: where its border cuts a thing, the box does not end with it."""
    margin = 2 * max(pixel, 1.0)
    right, bottom = region.x + region.width, region.y + region.height
    low = (region.x + margin if region.x else -np.inf, region.y + margin if region.y else -np.inf)
    high = (
        right - margin if right < view.size[0] else np.inf,
        bottom - margin if bottom < view.size[1] else np.inf,
    )
    return [d for d in found if (d.box[:2] > low).all() and (d.box[2:] < high).all()]


def merge(found: Iterable[tuple[Detection, float]]) -> list[Detection]:
    """One detection for each thing, best first, from the detections of several networks and looks,
    each with the look's image pixels per network pixel: the likeliest label, with the keypoints and
    the box of the sharpest look that agrees."""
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
    """Which of ``N`` boxes are of the same thing as which. A pole is as narrow as the error of its
    box, hence the growing."""
    grow = np.maximum(pixels[:, None], pixels)[..., None] * (-1.0, -1.0, 1.0, 1.0)
    p, q = boxes[:, None] + grow, boxes + grow
    low, high = np.maximum(p[..., :2], q[..., :2]), np.minimum(p[..., 2:], q[..., 2:])
    overlap = np.prod(np.clip(high - low, 0.0, None), axis=2)
    both = np.prod(p[..., 2:] - p[..., :2], axis=2) + np.prod(q[..., 2:] - q[..., :2], axis=2)
    return overlap > SAME * (both - overlap)
