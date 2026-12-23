"""From the looks at a frame to its detections: what is between a camera and Perception but ROS."""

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

# Where one of these is, Perception reads what is printed there off the image: it needs all of it
READ = {"gate", "torpedo_board", "opening"}
# Of one label in a frame: all that three courses side by side show. A network that finds a hundred
# openings in a wall would keep Perception busy for seconds
MOST = 20


def reduction(looks: Sequence[Look], size: tuple[int, int]) -> float:
    """How many times smaller than the camera's an image may be read for these looks."""
    if any(look.region or look.network.spec.labels & READ for look in looks):
        return 1.0
    return min(crops.shrink(size, look.network.input_size) for look in looks)


def detect(
    view: View,
    image_bgr: np.ndarray,
    scale: float,
    looks: Sequence[Look],
    labels: frozenset[str],
    game: Game,
    floor: float | None,
) -> tuple[list[Detection], frozenset[str], list[Exception]]:
    """What ``looks`` find of ``labels`` in an image ``scale`` times smaller than the camera's, one
    detection for each thing; the labels that were looked for in all of it; and what stopped any of
    the networks. ``floor`` is the pool floor's z in odom, None if the view may be from anywhere."""
    found, looked_for, errors = [], set(), []
    whole = Picture(image_bgr, scale=scale)
    for look in looks:
        network, region = look.network, look.region
        size = (region.width, region.height) if region else view.size
        pixel = crops.shrink(size, network.input_size)
        try:
            if region:
                seen = network.infer(Picture(region.of(image_bgr), (region.x, region.y)))
                seen = crops.whole(seen, region, view, pixel)
            else:
                seen = network.infer(whole)
                looked_for |= network.spec.labels
        except Exception as error:  # the others go on
            errors.append(error)
            continue
        found += [(d, pixel) for d in seen if d.label in labels]

    detections, counts = [], Counter()
    for d in crops.merge(found):  # the best first
        counts[d.label] += 1
        if counts[d.label] > MOST:
            looked_for.discard(d.label)  # what is missing may be among the rest
            continue
        if d.label == "path" and d.keypoints is None:
            path = game.props["path"]
            top = None if floor is None else floor + path["height"]
            corners = marker.corners(
                image_bgr, scale, d.box, view, (path["length"], path["width"]), top
            )
            if corners is None:  # path_marker also finds other things that are orange
                continue
            d = replace(d, keypoints=corners)
        detections.append(d)
    return detections, frozenset(looked_for) & labels, errors
