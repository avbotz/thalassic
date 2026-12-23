"""The path marker's corners, which no released network gives: the orange inside its box."""

from __future__ import annotations

import cv2
import numpy as np

from sub_vision.detection import View

# The box is around the marker with its legs, or cuts its ends: look this much further [of its size]
MARGIN = 0.1
# At least so many percent of the patch are around the marker, and so many are the marker, which from
# close above fills most of it
AROUND, MARKER = 10, 1
# Least contrast between the two, in natural logarithms
MIN_CONTRAST = 0.5
# How far its proportions and, from a known height, its width may be off; a part of it is shorter
TOLERANCE, SHORTEST_PART = 1.8, 0.2
# A corner so near the image's edge, in pixels and of the marker's width, is where that cuts it
EDGE_PX, EDGE_WIDTHS = 3.0, 0.1
MAX_SIDE = 320  # of the patch looked at [px]


def corners(
    image_bgr: np.ndarray,
    scale: float,
    box: np.ndarray,
    view: View,
    size: tuple[float, float],
    top: float | None = None,
) -> np.ndarray | None:
    """``CORNERS`` rows of x, y and score (0: out of the image) in the camera's pixels, the upper
    end being the one higher in the image; None if the ``box`` holds no marker of ``size`` (length,
    width). ``image_bgr`` is the camera's image shrunk ``scale`` times; ``top`` is the marker's z in
    odom, if known."""
    height, width = image_bgr.shape[:2]
    margin = MARGIN * max(box[2] - box[0], box[3] - box[1])
    x1, y1 = np.clip((box[:2] - margin) / scale, 0, (width, height)).astype(int)
    x2, y2 = np.clip((box[2:] + margin) / scale, 0, (width, height)).astype(int)
    if min(x2 - x1, y2 - y1) < 8:
        return None
    shrink = max(1.0, max(x2 - x1, y2 - y1) / MAX_SIDE)
    small = (max(1, int((x2 - x1) / shrink)), max(1, int((y2 - y1) / shrink)))
    patch = cv2.resize(image_bgr[y1:y2, x1:x2], small, interpolation=cv2.INTER_AREA)

    # Orange returns little blue. Under water that outlasts its red, tells it from caustics (bright
    # in every colour) and from shadows (still blue), and a colour cast only shifts the logarithm
    blue, green, red = (c.astype(np.float32) for c in cv2.split(cv2.GaussianBlur(patch, (3, 3), 0)))
    orange = np.log(red + green + 16.0) - 2.0 * np.log(blue + 16.0)
    around, marker = np.percentile(orange, (AROUND, 100 - MARKER))
    if marker - around < MIN_CONTRAST:
        return None
    mask = (orange > (around + marker) / 2).astype(np.uint8)
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(outlines, key=cv2.contourArea)[:, 0].astype(np.float64)
    outline = (outline + 0.5) * scale * np.array([x2 - x1, y2 - y1]) / small
    outline += np.array([x1, y1]) * scale

    # On a plane one metre below the camera a level marker is a rectangle, from wherever it is seen
    rays = cv2.undistortPoints(outline[:, None], view.matrix, view.distortion)[:, 0]
    below = np.column_stack([rays, np.ones(len(rays))]) @ view.rotation.T
    if below[:, 2].max() > -0.05:
        return None
    centre, sides, angle = cv2.minAreaRect((below[:, :2] / -below[:, 2:]).astype(np.float32))
    flat = cv2.boxPoints((centre, sides, angle)).astype(np.float64)
    if np.linalg.norm(flat[1] - flat[0]) > np.linalg.norm(flat[2] - flat[1]):
        flat = np.roll(flat, 1, axis=0)  # the first two are an end
    in_camera = np.column_stack([flat, -np.ones(4)]) @ view.rotation
    if min(sides) <= 0.0 or in_camera[:, 2].min() < 0.05:
        return None
    pixels, _ = cv2.projectPoints(in_camera, np.zeros(3), np.zeros(3), view.matrix, view.distortion)
    pixels = pixels[:, 0]
    # The outline runs through the middles of the patch's outermost pixels: half of one inside a
    # side along them, hardly inside one across them
    pixel = shrink * scale
    for other in (np.roll(pixels, 1, axis=0), np.roll(pixels, -1, axis=0)):
        away = pixels - other
        pixels = pixels + pixel / 4 * away / np.linalg.norm(away, axis=1, keepdims=True)

    ends = np.linalg.norm(pixels[[0, 2]] - pixels[[1, 3]], axis=1)
    edge = EDGE_PX + pixel + EDGE_WIDTHS * ends.mean()
    seen = ((pixels > edge) & (pixels < np.array(view.size) - edge)).all(axis=1)
    # A side in view from corner to corner is all of it. If that is too short, it is the end of a
    # marker of which even less is in view
    whole = (seen & np.roll(seen, -1))[1::2].any()
    proportion = max(sides) / min(sides) / (size[0] / size[1])
    if not (1 / TOLERANCE if whole else SHORTEST_PART) < proportion < TOLERANCE:
        return None
    if top is not None and view.position[2] - top > 0.2:
        wide = min(sides) * (view.position[2] - top) / size[1]
        if not 1 / TOLERANCE < wide < TOLERANCE:
            return None

    if pixels[:2, 1].mean() > pixels[2:, 1].mean():
        pixels, seen = np.roll(pixels, 2, axis=0), np.roll(seen, 2)
    # Clockwise in the image, as CORNERS are, whichever way round the rectangle came
    across, along = pixels[1] - pixels[0], pixels[2] - pixels[1]
    if across[0] * along[1] < across[1] * along[0]:
        pixels, seen = pixels[[1, 0, 3, 2]], seen[[1, 0, 3, 2]]
    return np.column_stack([pixels, seen])
