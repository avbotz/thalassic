"""The path marker's corners, by its orange: no released network gives them."""

from __future__ import annotations

import cv2
import numpy as np

from sub_vision.detection import View

MARGIN = 0.1  # [of its size]
MIN_PATCH = 8  # [px]
MAX_PATCH = 320  # [px]
LEAST_BACKGROUND_PERCENT = 10  # [%] of the patch that is not the marker, at least
LEAST_MARKER_PERCENT = 1  # [%] of the patch that is, at least
MIN_CONTRAST = 0.5  # between the two, in natural logarithms
SIZE_TOLERANCE = 1.8
MIN_SIDE_SHARE = 0.2
EDGE_PX = 3.0
EDGE_WIDTHS = 0.1


def corners(
    image_bgr: np.ndarray,
    box: np.ndarray,
    view: View,
    size: tuple[float, float],
    top: float | None = None,
) -> np.ndarray | None:
    """``CORNERS`` rows of x, y [px] and score (0: out of the image), the end higher in the image
    first. None without a marker of ``size`` (length, width) [m].
    """
    if (found := _orange_outline(image_bgr, box)) is None:
        return None
    outline, shrink = found
    if (rectangle := _rectangle_below(outline, view)) is None:
        return None
    flat, sides = rectangle
    in_camera = np.column_stack([flat, -np.ones(4)]) @ view.rotation
    if in_camera[:, 2].min() < 0.05:
        return None
    pixels = view.pixels(in_camera)
    # The outline runs through the middles of the outermost pixels
    for other in (np.roll(pixels, 1, axis=0), np.roll(pixels, -1, axis=0)):
        away = pixels - other
        pixels = pixels + shrink / 4 * away / np.linalg.norm(away, axis=1, keepdims=True)

    ends = np.linalg.norm(pixels[[0, 2]] - pixels[[1, 3]], axis=1)
    edge = EDGE_PX + shrink + EDGE_WIDTHS * ends.mean()
    in_view = ((pixels > edge) & (pixels < np.array(view.size) - edge)).all(axis=1)
    # A side in view from corner to corner is all of it, or the end of a marker hardly in view
    is_whole = (in_view & np.roll(in_view, -1))[1::2].any()
    above = None if top is None else view.position[2] - top
    if not _is_as_large(sides, size, is_whole, above):
        return None
    return _in_order(pixels, in_view)


def _orange_outline(image_bgr: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, float] | None:
    height, width = image_bgr.shape[:2]
    margin = MARGIN * max(box[2] - box[0], box[3] - box[1])
    x1, y1 = np.clip(box[:2] - margin, 0, (width, height)).astype(int)
    x2, y2 = np.clip(box[2:] + margin, 0, (width, height)).astype(int)
    if min(x2 - x1, y2 - y1) < MIN_PATCH:
        return None
    shrink = max(1.0, max(x2 - x1, y2 - y1) / MAX_PATCH)
    small = (max(1, int((x2 - x1) / shrink)), max(1, int((y2 - y1) / shrink)))
    patch = cv2.resize(image_bgr[y1:y2, x1:x2], small, interpolation=cv2.INTER_AREA)

    # Little blue outlasts orange's red under water, and neither caustics nor shadows lack it
    blue, green, red = (c.astype(np.float32) for c in cv2.split(cv2.GaussianBlur(patch, (3, 3), 0)))
    orange = np.log(red + green + 16.0) - 2.0 * np.log(blue + 16.0)
    around, marker = np.percentile(orange, (LEAST_BACKGROUND_PERCENT, 100 - LEAST_MARKER_PERCENT))
    if marker - around < MIN_CONTRAST:
        return None
    mask = (orange > (around + marker) / 2).astype(np.uint8)
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(outlines, key=cv2.contourArea)[:, 0].astype(np.float64)
    outline = (outline + 0.5) * np.array([x2 - x1, y2 - y1]) / small
    return outline + np.array([x1, y1]), shrink


def _rectangle_below(outline: np.ndarray, view: View) -> tuple[np.ndarray, tuple] | None:
    """On a plane 1 m below: there a level one is a rectangle."""
    rays = view.rays(outline)
    below = np.column_stack([rays, np.ones(len(rays))]) @ view.rotation.T
    if below[:, 2].max() > -0.05:
        return None
    rectangle = cv2.minAreaRect((below[:, :2] / -below[:, 2:]).astype(np.float32))
    _, sides, _ = rectangle
    if min(sides) <= 0.0:
        return None
    flat = cv2.boxPoints(rectangle).astype(np.float64)
    if np.linalg.norm(flat[1] - flat[0]) > np.linalg.norm(flat[2] - flat[1]):
        flat = np.roll(flat, 1, axis=0)
    return flat, sides


def _is_as_large(
    sides: tuple[float, float], size: tuple[float, float], is_whole: bool, above: float | None
) -> bool:
    proportion = max(sides) / min(sides) / (size[0] / size[1])
    if not (1 / SIZE_TOLERANCE if is_whole else MIN_SIDE_SHARE) < proportion < SIZE_TOLERANCE:
        return False
    if above is None or above <= 0.2:
        return True
    return 1 / SIZE_TOLERANCE < min(sides) * above / size[1] < SIZE_TOLERANCE


def _in_order(pixels: np.ndarray, in_view: np.ndarray) -> np.ndarray:
    if pixels[:2, 1].mean() > pixels[2:, 1].mean():
        pixels, in_view = np.roll(pixels, 2, axis=0), np.roll(in_view, 2)
    across, along = pixels[1] - pixels[0], pixels[2] - pixels[1]
    if across[0] * along[1] < across[1] * along[0]:
        pixels, in_view = pixels[[1, 0, 3, 2]], in_view[[1, 0, 3, 2]]
    return np.column_stack([pixels, in_view])
