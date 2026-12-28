"""From the looks at a frame to its detections. No ROS here."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from sub_description.game import Game
from sub_vision import crops, marker
from sub_vision.detection import Detection, View
from sub_vision.detector import Picture
from sub_vision.schedule import Look

MOST = 20  # of one label in a frame: a hundred would keep Perception busy for seconds


def detect(
    view: View,
    image_bgr: np.ndarray,
    looks: Sequence[Look],
    labels: frozenset[str],
    game: Game,
    floor: float | None,  # [m]
) -> tuple[list[Detection], frozenset[str], list[Exception]]:
    found, looked_for, errors = [], set(), []
    whole = Picture(image_bgr)
    for look in looks:
        try:
            found += _found_by(look, view, whole, image_bgr)
        except Exception as error:
            errors.append(error)
            continue
        if not look.region:
            looked_for |= look.network.spec.labels
    merged = crops.merge((d, pixel) for d, pixel in found if d.label in labels)
    counts = Counter(d.label for d in merged)
    looked_for = {label for label in looked_for if counts[label] <= MOST}

    detections = []
    for d in _best(merged):
        if d.label == "path" and d.keypoints is None:
            corners = _corners_of_path(view, image_bgr, d, game, floor)
            if corners is None:  # path_marker also finds other orange things
                continue
            d = replace(d, keypoints=corners)
        detections.append(d)
    return detections, frozenset(looked_for) & labels, errors


def _found_by(
    look: Look, view: View, whole: Picture, image_bgr: np.ndarray
) -> list[tuple[Detection, float]]:
    """Each with its image pixels per network pixel."""
    network, region = look.network, look.region
    if not region:
        pixel = crops.shrink(view.size, network.input_size)
        return [(d, pixel) for d in network.infer(whole)]
    pixel = crops.shrink((region.width, region.height), network.input_size)
    seen = network.infer(Picture(region.of(image_bgr), (region.x, region.y)))
    return [(d, pixel) for d in crops.whole(seen, region, view, pixel)]


def _best(detections: list[Detection]) -> list[Detection]:
    counts, best = Counter(), []
    for d in detections:
        counts[d.label] += 1
        if counts[d.label] <= MOST:
            best.append(d)
    return best


def _corners_of_path(
    view: View, image_bgr: np.ndarray, d: Detection, game: Game, floor: float | None
) -> np.ndarray | None:
    path = game.props["path"]
    top = None if floor is None else floor + path["height"]
    return marker.corners(image_bgr, d.box, view, (path["length"], path["width"]), top)
