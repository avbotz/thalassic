"""Makes labelled pictures of the course as the vehicle's cameras would see it, without a GPU or the
simulator:

    python synth.py sets/synthetic --worlds 200 --views 40 --jobs 4     # to train on
    python synth.py sets/approaches --approach gate torpedo_board bins   # drives, for evaluate.py
    python synth.py --sheet look.jpg --worlds 6 --views 4                # to look at

Every world is another pool, course, water, light and camera; every picture in it another place. The
same seed gives the same pictures, whatever the number of jobs. `--backgrounds` puts the props into
real pictures of a pool without any.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import dataset
import numpy as np
import props
import sources
from dataset import Frame, Label, Pose, Session
from pool import STYLES, World
from props import SYMMETRY, Prop, Thing
from render import LINEAR, Camera, Canvas, Water, ahead

from sub_description.game import Game
from sub_description.vehicle import Vehicle
from sub_vision.detection import View

LONG_SIDE = 960  # [px] the networks' input is so wide
# The vehicle's cameras: their images, how wide they see [deg], and the pictures made for them
VEHICLE = Vehicle.from_file(sources.SOURCE / "sub_description/vehicles/marlin_v3/vehicle.yaml")
SIZES = {
    name: (it.width, it.height, it.horizontal_fov)
    for name in ("front", "down")
    if (it := VEHICLE.devices[f"{name}_camera"].camera)
}
PICTURES = {"front": (960, 540), "down": (680, 544)}
LEVEL = {
    "front": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    "down": np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
}
# So many of the front camera's are parts at its full resolution: sub_vision looks closer that way
CROPS = 0.25


@dataclass(frozen=True)
class Aim:
    """In how many of a camera's pictures it is pointed at something, from how near and far (the
    down camera: how high above it) [m], and at most how far off straight on [deg]."""

    share: float
    near: float
    far: float
    off: float


AIMS = {
    "front": {
        "gate": Aim(0.22, 1.0, 13.0, 65.0),
        "gate behind": Aim(0.10, 1.0, 13.0, 65.0),
        "slalom": Aim(0.20, 0.7, 9.0, 60.0),
        "torpedo_board": Aim(0.20, 0.45, 9.0, 65.0),
        "octagon": Aim(0.14, 0.5, 9.0, 60.0),
        "path": Aim(0.05, 1.0, 6.0, 180.0),
        "bins": Aim(0.03, 1.3, 7.0, 180.0),
        "table": Aim(0.03, 1.0, 7.0, 180.0),
        "nothing": Aim(0.03, 0.0, 0.0, 180.0),
    },
    "down": {
        "bins": Aim(0.40, 0.35, 1.5, 180.0),
        "table": Aim(0.35, 0.30, 1.2, 180.0),
        "path": Aim(0.20, 0.40, 1.5, 180.0),
        "nothing": Aim(0.05, 0.0, 0.0, 180.0),
    },
}
DOWN_SHARE = 0.35  # of the pictures
DOCK = 3.5  # [m] before our gate: a run's odom starts there, and sub_vision counts the rows from it
APPROACHES = ("gate", "slalom", "torpedo_board", "octagon", "path", "bins", "table")

# [px] of a thing's longer side, or it gets no label: pictures and openings need more to be told
# apart
SMALLEST, READABLE = 8.0, 12.0
WHOLES = {"gate", "path", "red_pole", "white_pole", "torpedo_board", "table", "crate"}
FAINTEST = 7.0  # of 255 between a thing and what is beside it
EDGE = 2.0  # [px] a keypoint nearer to the picture's edge does not count as seen
MOST_OBLIQUE = 0.2  # cosine of the angle that a flat thing can still be made out from


# Worlds


def course(rng: np.random.Generator, game: Game, depth: float) -> tuple[list[tuple], dict]:
    """The props of a course around its gate, as (prop, x, y, z, yaw), about as those of the 2026
    event were laid out (sub_sim's courses M1 to M4), and what they show."""
    laid: list[tuple] = []

    def put(prop: Prop, at, z: float, yaw: float) -> None:
        laid.append((prop, *at, z, yaw))

    side = rng.choice((-1.0, 1.0))
    left, layout = str(rng.choice(list(game.roles))), str(rng.choice(game.layouts))
    turn = rng.uniform(-0.05, 0.45) * side
    first = np.array([rng.uniform(3.2, 4.4), side * rng.uniform(-0.7, 2.8)])
    later = rng.uniform((1.9, -1.4), (2.5, 1.0)), rng.uniform((4.0, -0.4), (4.4, 0.4))
    along = np.array([math.cos(turn), math.sin(turn)])
    rows = [first, *(first + x * along + y * np.array([-along[1], along[0]]) for x, y in later)]
    level = -1.2 + rng.uniform(-0.2, 0.2)
    marker = game.props["path"]["height"] - depth

    put(props.gate(game, left, rng), (0.0, 0.0), rng.uniform(-0.3, -0.08), rng.normal(0.0, 0.08))
    way = math.atan2(first[1], first[0])
    put(props.path(game, rng), (1.8 * math.cos(way), 1.8 * math.sin(way)), marker, way)
    for row in rows:
        z = level + rng.uniform(-0.1, 0.1)
        put(props.slalom(game, rng, depth + z), row, z, turn + rng.normal(0.0, 0.05))
    places: dict[str, np.ndarray] = {}
    for kind, low, high, apart in (
        ("torpedo_board", (11.8, 2.5), (14.0, 6.0), 0.0),
        ("octagon", (13.8, -2.0), (15.5, 10.0), 2.8),
        ("bins", (8.6, -5.5), (14.5, 9.0), 2.2),
    ):
        for _ in range(100):
            at = rng.uniform(low, high) * (1.0, side)
            if all(math.dist(at, other) > apart for other in (*places.values(), rows[-1])):
                break
        places[kind] = at
    last = rows[-1] + along
    way = math.atan2(*(places["bins"] - last)[::-1])
    put(props.path(game, rng), last, marker, way)
    put(props.bins(game, rng), places["bins"], 0.04 - depth, rng.uniform(-math.pi, math.pi))
    board = props.torpedo_board(game, layout, rng)
    put(board, places["torpedo_board"], 0.92 - depth, side * rng.uniform(-0.1, 0.4))
    turned = rng.uniform(-math.pi, math.pi)
    put(props.octagon(game, rng), places["octagon"], 0.0, turned)
    table, top = props.table(game, rng), game.props["table"]["height"] + 0.04 - depth
    put(table, places["octagon"], top, turned + rng.integers(4) * math.pi / 2.0)
    if rng.random() < 0.5:
        beside = places["torpedo_board"] + rng.uniform((-0.8, -1.0), (0.8, 1.0))
        put(props.pinger(rng), beside, -depth, 0.0)
    right = next(role for role in game.roles if role != left)
    return laid, {
        "gate": {"left_panel": left, "right_panel": right},
        "torpedo_board": {"layout": layout},
    }


def names(laid: list[tuple], game: Game, layout: str) -> dict[str, Pose]:
    """The poses of a course's props by the names that missions use."""
    named: dict[str, Pose] = {}
    count = Counter()
    for prop, *pose in laid:
        kind, spec = prop.kind, game.props.get(prop.kind, {})
        count[kind] += 1
        if kind in ("path", "slalom"):
            named[f"{kind}_{count[kind]}"] = _on(pose)
        elif kind in ("gate", "torpedo_board", "octagon", "table"):
            named[kind] = _on(pose)
        if kind == "torpedo_board":
            for opening in game.openings(layout):
                named[f"opening_{opening.role}_{opening.size}"] = _on(pose, (0.0, *opening.at))
        elif kind == "bins":
            for crate in game.crates:
                role = game.role_of[crate.art]
                count[role] += 1
                named[f"bin_{role}_{count[role]}"] = _on(pose, (*crate.at, crate.rim))
        elif kind == "octagon":
            for i, art in enumerate(spec["pictures"]):
                turn, role = i * math.tau / len(spec["pictures"]), game.roles[game.role_of[art]]
                at = spec["radius"] * math.cos(turn), spec["radius"] * math.sin(turn)
                name = f"image_{role.name}_{role.images.index(art) + 1}"
                named[name] = _on(pose, (*at, spec["picture"]["z"]), turn)
        elif kind == "table":
            baskets = spec["baskets"]
            for sign, art in zip((1, -1), spec["basket_order"], strict=True):
                at = sign * baskets["x"], 0.0, baskets["rim"]
                named[f"basket_{game.role_of[art]}"] = _on(pose, at)
            for thing in prop.things:
                role = game.roles.get(game.role_of.get(thing.label))
                if role and thing.label in role.objects:
                    name = f"object_{role.name}_{role.objects.index(thing.label) + 1}"
                    named[name] = _on(pose, thing.keypoints.mean(axis=0))
    return named


def _on(pose, at=(0.0, 0.0, 0.0), turn: float = 0.0) -> Pose:
    """In the pool, of what is ``at`` some place on a prop and turned against it."""
    (x, y, z, yaw), (u, v, up) = pose, at
    c, s = math.cos(yaw), math.sin(yaw)
    turned = math.remainder(yaw + turn, math.tau)
    return tuple(map(float, (x + c * u - s * v, y + s * u + c * v, z + up, turned)))


def water(rng: np.random.Generator) -> Water:
    """From one as clear as the 2026 event's, which every other is about, to a cloudy one. Blue,
    green, red."""
    murk = rng.uniform(0.0, 1.0) ** 3
    direct = rng.uniform((0.03, 0.05, 0.30), (0.08, 0.12, 0.60))
    direct = direct + murk * np.array([0.18, 0.15, 0.18])
    scattered = rng.uniform(0.4, 0.9) * direct * (1.0, 1.0, 0.8)
    # Of the water's own light no red is left, and of green little
    veil = rng.uniform(0.16, 0.45) * np.array([1.0, rng.uniform(0.12, 0.5), rng.uniform(0.0, 0.02)])
    return Water(direct, scattered, veil, 0.7 * direct)


def world(rng: np.random.Generator, game: Game) -> tuple[World, Session]:
    """And where our course's props are in it."""
    # Most are as deep as the event's
    deep = (0.97, 1.05) if rng.random() < 0.6 else (0.95, 1.5)
    depth = game.pool_depth * rng.uniform(*deep)
    size = rng.uniform(24.0, 28.0), rng.uniform(16.0, 24.0), depth
    laid, facts = course(rng, game, depth)
    start = rng.uniform(6.0, 8.0), rng.uniform(5.0, size[1] - 5.0)
    placed, taken, ours, others = [], [], None, defaultdict(list)
    beside = -rng.uniform(8.0, 11.0), rng.uniform(8.0, 11.0)
    for lane in (0.0, *(lane for lane in beside if rng.random() < 0.8)):
        shown = facts
        if lane:
            laid, shown = course(rng, game, depth)
        fits = []  # those that the pool has no room for were not put in
        for prop, x, y, z, yaw in laid:
            at = x + start[0], y + start[1] + lane
            reach = 2.0 if prop.kind in ("gate", "slalom", "octagon") else 1.0
            inside = all(reach < a < b - reach for a, b in zip(at, size[:2], strict=True))
            if inside and all(math.dist(at, other) > 3.0 for other in taken):
                fits.append((prop, *at, z, yaw))
        taken += [(x, y) for _, x, y, *_ in fits]
        placed += [prop.at(*pose) for prop, *pose in fits]
        named = names(fits, game, shown["torpedo_board"]["layout"])
        if ours is None:
            ours = named
            continue
        for name, pose in named.items():
            others[name].append(pose)
    for _ in range(rng.integers(0, 3)):
        x, y = rng.uniform((1.0, 1.0), (size[0] - 1.0, size[1] - 1.0))
        thing = props.stranger(rng)
        placed.append(thing.at(x, y, rng.uniform(0.3 - depth, -0.3), rng.uniform(0.0, math.tau)))
    # Of the sun, before the water bends its light: as at the event from morning to evening
    height = math.radians(rng.uniform(35.0, 80.0))
    slope = math.tan(math.asin(math.cos(height) / 1.33))
    direction = rng.uniform(0.0, math.tau)
    made = World(
        size,
        placed,
        water(rng),
        slope * np.array([math.cos(direction), math.sin(direction)]),
        direct=rng.uniform(0.5, 0.9) if rng.random() < 0.85 else 0.05,
        contrast=rng.uniform(0.25, 1.0),
        white=rng.uniform(0.45, 0.9),
        gloss=rng.uniform(0.06, 0.20),
        glow=rng.uniform(0.0, 0.16),
        murky=bool(rng.random() < 0.3),
        # At the event red ink on a bin's bottom was a pale lilac, as if behind glass that mirrors
        # the sky, but that on the objects was not
        pale=rng.spawn(1)[0].uniform(1.0, 5.0),
    )
    return made.build(rng), Session(ours, facts, others, -depth)


def camera(
    rng: np.random.Generator, style: str, grain: np.random.Generator, reddest: float = math.inf
) -> Camera:
    s = STYLES[style]
    motion = (0.0, 0.0)
    if rng.random() < 0.4:
        length, angle = rng.exponential(2.0), rng.normal(0.0, 0.5)
        motion = (length * math.cos(angle), length * math.sin(angle))
    return Camera(
        np.array([rng.uniform(*s.blue), 1.0, min(rng.uniform(*s.red), reddest)]),
        saturation=rng.uniform(*s.saturation),
        brightness=rng.uniform(*s.brightness),
        contrast=rng.uniform(*s.contrast),
        blur=rng.uniform(0.3, 1.3),
        motion=motion,
        noise=rng.uniform(1.0, 5.0),
        grain=grain,
    )


# Views


def attitude(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Up is a negative pitch, as in REP-103."""
    (cy, cp, cr), (sy, sp, sr) = np.cos((yaw, pitch, roll)), np.sin((yaw, pitch, roll))
    turn = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    nod = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return turn @ nod @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])


def view_from(which: str, position, yaw: float, pitch=0.0, roll=0.0, part=None, wider=1.0) -> View:
    """Of a camera in the pool. ``part`` is where a crop at the camera's own resolution starts, in
    fractions of how far it can move."""
    width, height, fov = SIZES[which]
    across, down = PICTURES[which]
    scale = across / width if part is None else 1.0
    focal = scale * width / 2.0 / math.tan(math.radians(fov) / 2.0) / wider
    x, y = width / 2.0 * scale, height / 2.0 * scale
    if part is not None:
        x, y = x - round(part[0] * (width - across)), y - round(part[1] * (height - down))
    matrix = np.array([[focal, 0.0, x], [0.0, focal, y], [0.0, 0.0, 1.0]])
    rotation = attitude(yaw, pitch, roll) @ LEVEL[which]
    size = (across, down)
    return View(which, 0.0, rotation, np.asarray(position, float), matrix, np.zeros(5), size)


def as_taken(view: View, stamp: float) -> View:
    """At the camera's own resolution: sub_vision looks closer at some of it."""
    larger = SIZES[view.camera][0] / view.size[0]
    matrix = view.matrix * [[larger], [larger], [1.0]]
    return replace(view, stamp=stamp, matrix=matrix, size=SIZES[view.camera][:2])


def place_view(rng: np.random.Generator, made: World, which: str, n: int) -> View | None:
    """A place to look from, by the camera's aims: every third of the range and of the angles as
    often as the others, whatever is aimed at. ``n`` counts the pictures. None if there is no such
    place in this pool."""
    aims = AIMS[which]
    shares = np.array([aim.share for aim in aims.values()])
    kind = str(rng.choice(list(aims), p=shares / shares.sum()))
    aim, prop = aims[kind], kind.removesuffix(" behind")
    things = [p for p in made.props if p.kind == prop]
    part = tuple(rng.random(2)) if which == "front" and rng.random() < CROPS else None
    pitch, roll = rng.normal(0.0, 0.05, 2)
    wider = rng.uniform(0.95, 1.05)
    length, width, depth = made.size
    if not things:
        at = rng.uniform((1.0, 1.0, 0.5 - depth), (length - 1.0, width - 1.0, -0.3))
        return view_from(which, at, rng.uniform(0.0, math.tau), pitch, roll, part=part, wider=wider)
    spread = aim.near + (aim.far - aim.near) * (n % 3 + rng.random()) / 3.0
    off = math.radians(aim.off) * (n // 3 % 3 + rng.random()) / 3.0 * rng.choice((-1.0, 1.0))
    target, forward = _target(rng, things[rng.integers(len(things))], prop, which)
    if which == "down":
        x, y = target[:2] + rng.uniform(-0.35, 0.35, 2) * spread
        z, yaw = target[2] + spread, rng.uniform(0.0, math.tau)
    else:
        way = math.atan2(forward[1], forward[0]) + off + math.pi * kind.endswith("behind")
        z = rng.uniform(*((-1.0, -0.2) if prop == "octagon" else (0.45 - depth, -0.35)))
        x, y = target[0] - spread * math.cos(way), target[1] - spread * math.sin(way)
        # Somewhere in the picture, now and then partly out of it
        half = math.radians(SIZES[which][2] / 2.0)
        yaw = way + rng.uniform(-0.85, 0.85) * half
        if part is not None or rng.random() < 0.3:
            pitch += math.atan2(z - target[2], max(spread, 0.5)) * rng.uniform(0.3, 1.0)
        if part is not None:
            u = 0.5 - 0.5 * math.tan(way - yaw) / math.tan(half)
            u = float(np.clip((u - 0.25) * 2.0 + rng.uniform(-0.4, 0.4), 0.0, 1.0))
            part = u, rng.uniform(0.2, 0.8)
    if not (_within(x, y, made) and 0.25 - depth < z < -0.1):
        return None
    return view_from(which, (x, y, z), yaw, pitch, roll, part=part, wider=wider)


def _within(x: float, y: float, made: World) -> bool:
    return 0.4 < x < made.size[0] - 0.4 and 0.4 < y < made.size[1] - 0.4


def _target(
    rng: np.random.Generator, prop: Prop, kind: str, which: str
) -> tuple[np.ndarray, np.ndarray]:
    """The middle of what to look at on a prop, and the way it is looked at."""
    whole = kind in ("gate", "torpedo_board", "path", "table")
    if kind == "table" and which == "down" and rng.random() < 0.6:
        whole = False  # a basket or an object
    choices = [t for t in prop.things if t.label == kind] if whole else prop.things
    if kind == "bins":
        choices = [t for t in prop.things if (t.label == "crate") == (which == "front")]
    thing: Thing = choices[0] if kind == "gate" else choices[rng.integers(len(choices))]
    forward = np.array([1.0, 0.0, 0.0]) if thing.normal is None else -thing.normal
    if kind == "slalom":
        poles = [t.outline.mean(axis=0) for t in prop.things]
        along = poles[0] - poles[-1]
        forward = np.array([along[1], -along[0], 0.0])
    if abs(forward[2]) > 0.5:
        forward = np.array([1.0, 0.0, 0.0])
    return thing.outline.mean(axis=0), forward


# Labels


def label(made: World, canvas: Canvas, image: np.ndarray | None = None) -> list[Label]:
    """What can be seen and told apart in a picture: nothing in it, faded into the water or edge on,
    is asked of a network. Without the ``image`` nothing is too faint."""
    view, found = canvas.view, []
    limits = np.array(view.size, dtype=float)
    larger = max(1.0, view.size[0] / PICTURES[view.camera][0])
    smooth = None if image is None else cv2.blur(image, (3, 3))
    for prop, thing in made.things_in(canvas):
        middle = thing.outline.mean(axis=0) - view.position
        distance = float(np.linalg.norm(middle))
        facing = 1.0 if thing.normal is None else float(-middle @ thing.normal) / distance
        if facing < MOST_OBLIQUE:
            continue
        corners = (thing.outline - view.position) @ view.rotation
        if thing.normal is not None:
            corners = ahead(corners)
        if len(corners) < 3 or corners[:, 2].min() < 0.04:
            continue
        pixels = canvas.pixels(corners)
        low, high = np.maximum(pixels.min(axis=0), 0.0), np.minimum(pixels.max(axis=0), limits)
        least = SMALLEST if thing.label in WHOLES else READABLE
        if (high <= low).any() or (high - low).max() < larger * least:
            continue
        seen, at = _seen(canvas, thing.on)
        if seen.mean() < thing.least:
            continue
        if smooth is not None and _faint(canvas, smooth, thing, seen, at):
            continue
        keypoints = None if thing.keypoints is None else _keypoints(canvas, thing)
        angle = math.degrees(math.acos(min(1.0, facing)))
        box = np.r_[low, high]
        found.append(Label(thing.label, box, keypoints, distance, angle, prop.kind))
    return found


def _seen(canvas: Canvas, points: np.ndarray, margin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Which points are in the picture with nothing in front, and their pixels."""
    there = (points - canvas.view.position) @ canvas.view.rotation
    depth = np.where(there[:, 2] > 0.04, there[:, 2], np.nan)
    with np.errstate(invalid="ignore"):
        pixels = canvas.pixels(np.c_[there[:, :2], depth])
        inside = ((pixels > margin) & (pixels < np.array(canvas.view.size) - margin)).all(axis=1)
    at = np.where(inside[:, None], pixels, 0.0).astype(int)
    front = canvas.near[at[:, 1], at[:, 0]]
    return inside & (front * (0.97 * np.nan_to_num(depth, nan=1.0) - 0.02) < 1.0), at


def _faint(
    canvas: Canvas, image: np.ndarray, thing: Thing, seen: np.ndarray, at: np.ndarray
) -> bool:
    colours = image[at[seen, 1], at[seen, 0]].astype(int)
    enough = len(colours) >= 5
    if enough and np.ptp(np.percentile(colours, (10, 90), axis=0), axis=0).max() > 2.0 * FAINTEST:
        return False  # it has a picture of its own
    there = (thing.beside - canvas.view.position) @ canvas.view.rotation
    pixels = canvas.pixels(np.c_[there[:, :2], np.maximum(there[:, 2], 0.05)])
    inside = seen & ((pixels > 0) & (pixels < np.array(canvas.view.size))).all(axis=1)
    if not inside.any():
        return not enough
    beside = pixels[inside].astype(int)
    away = image[at[inside, 1], at[inside, 0]].astype(int) - image[beside[:, 1], beside[:, 0]]
    return bool(np.percentile(np.abs(away).max(axis=1), 70) < FAINTEST)


def _keypoints(canvas: Canvas, thing: Thing) -> np.ndarray:
    known = np.isfinite(thing.keypoints[:, 0])
    points = np.where(known[:, None], thing.keypoints, canvas.view.position)
    seen, _ = _seen(canvas, points, EDGE)
    seen &= known
    there = (points - canvas.view.position) @ canvas.view.rotation
    pixels = canvas.pixels(np.where(seen[:, None], there, 1.0))
    keypoints = np.c_[pixels, np.full(len(pixels), 2.0)]
    keypoints[~seen] = 0.0
    if thing.label in SYMMETRY:
        # Turned, it looks the same: the first two corners are those higher in the picture, and
        # they go round clockwise there, from below too
        whole = canvas.pixels(np.c_[there[:, :2], np.maximum(there[:, 2], 0.05)])
        x, y = whole.T
        if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() < 0.0:
            whole, keypoints = whole[[1, 0, 3, 2]], keypoints[[1, 0, 3, 2]]
        turns = range(0, len(whole), SYMMETRY[thing.label])
        best = min(turns, key=lambda i: np.roll(whole, -i, axis=0)[:2, 1].sum())
        keypoints = np.roll(keypoints, -best, axis=0)
    return keypoints


# Pictures


@dataclass(frozen=True)
class Task:
    out: Path | None
    seed: int
    index: int  # of the world
    views: int
    quality: tuple[int, int] = (45, 92)
    backgrounds: tuple[Path, ...] = ()
    approach: str = ""
    rate: float = 5.0


def make(task: Task) -> tuple[list[str], dict[str, Session], list]:
    """One world's pictures. Returns the lines for frames.jsonl, its session, and the pictures if
    they are not to be written."""
    cv2.setNumThreads(1)
    game = Game.from_file(props.GAME)
    rng = np.random.default_rng((task.seed, task.index))
    real = None
    if task.backgrounds:
        real = cv2.imread(str(task.backgrounds[rng.integers(len(task.backgrounds))]))
    made, there = world(rng, game)
    session = f"s{task.seed}w{task.index:04d}"
    styles = {
        "front": str(rng.choice(["cold", "auto", "vivid"], p=[0.45, 0.35, 0.2])),
        "down": str(rng.choice(["blue", "cold", "auto"], p=[0.5, 0.25, 0.25])),
    }
    lines, pictures, count = [], [], 0
    views = drive(rng, made, task) if task.approach else None
    if views is not None:
        x, y, _, yaw = there.props["gate"]
        origin = x - DOCK * math.cos(yaw), y - DOCK * math.sin(yaw), yaw
    for n in range(10 * task.views):
        if views is not None:
            view = next(views, None)
            if view is None:
                break
        else:
            if count == task.views:
                break
            here = np.random.default_rng((task.seed, task.index, n))
            which = "down" if here.random() < DOWN_SHARE else "front"
            view = place_view(here, made, which, count + task.index * task.views)
            if view is None:
                continue
        here = np.random.default_rng((task.seed, task.index, n, 1))
        if real is not None and view.camera == "front":
            canvas, eye = _into(real, here, made, view)
        else:
            canvas = made.see(view, here if view.camera == "down" else None)
            # On a drive it is the same camera all the way
            settings = here if views is None else np.random.default_rng((task.seed, task.index))
            eye = camera(settings, styles[view.camera], here, made.reddest(view.position[2]))
            larger = view.size[0] / PICTURES[view.camera][0]
            motion = larger * eye.motion[0], larger * eye.motion[1]
            eye = replace(eye, blur=larger * eye.blur, motion=motion)
        if (canvas.near > 1.0 / 0.25).mean() > 0.4:  # inside something
            continue
        if made.murky:
            canvas.drift(here, int(here.integers(10, 120)))
        image = eye.develop(canvas.light)
        quality = int(here.integers(*task.quality))
        encoded = cv2.imencode(".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, quality))[1]
        labels = label(made, canvas, image)
        if views is not None:
            view = from_origin(view, *origin)
        name = f"images/{session}/{count:04d}.jpg"
        frame = Frame(name, session, view.camera, view.size, labels, view, view.stamp)
        if task.out is None:
            pictures.append((cv2.imdecode(encoded, cv2.IMREAD_COLOR), frame))
        else:
            lines.append(dataset.write(task.out, frame, encoded.tobytes()))
        count += 1
    if views is not None:
        ours = {name: pose_from(at, *origin) for name, at in there.props.items()}
        others = {k: [pose_from(at, *origin) for at in some] for k, some in there.others.items()}
        there = replace(there, props=ours, others=others)
    return lines, {session: there}, pictures


def origin_of(view: View) -> tuple[float, float, float]:
    """x, y and yaw of an odom that starts where the view is."""
    forward = view.rotation @ ((0.0, 0.0, 1.0) if view.camera == "front" else (0.0, -1.0, 0.0))
    return float(view.position[0]), float(view.position[1]), math.atan2(forward[1], forward[0])


def pose_from(pose: Pose, x: float, y: float, yaw: float) -> Pose:
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = pose[0] - x, pose[1] - y
    return c * u + s * v, c * v - s * u, pose[2], math.remainder(pose[3] - yaw, math.tau)


def from_origin(view: View, x: float, y: float, yaw: float) -> View:
    turn = attitude(-yaw, 0.0, 0.0)
    position = turn @ (view.position - (x, y, 0.0))
    return replace(view, rotation=turn @ view.rotation, position=position)


def _into(
    real: np.ndarray, rng: np.random.Generator, made: World, view: View
) -> tuple[Canvas, Camera]:
    """The props in a real picture: its water has the colour that is behind the horizon there, and
    its light makes a floor as bright as its brightest parts."""
    width, height = view.size
    scale = rng.uniform(1.0, 1.4) * max(width / real.shape[1], height / real.shape[0])
    how = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    large = cv2.resize(real, None, fx=scale, fy=scale, interpolation=how)
    y = int(rng.integers(0, large.shape[0] - height + 1))
    x = int(rng.integers(0, large.shape[1] - width + 1))
    light = LINEAR[large[y : y + height, x : x + width]]
    veil = np.median(light[int(0.42 * height) : int(0.55 * height)].reshape(-1, 3), axis=0)
    floor = sum(made.daylight(-made.size[2]))
    white = np.percentile(light.reshape(-1, 3), 95, axis=0) * rng.uniform(0.7, 1.1) / floor
    there = replace(made, picture=light, water=replace(made.water, veil=veil))
    # The same light as in the world, in the picture's colours
    there.lights, there.rod_lights = (
        [replace(x, around=x.around * white, sun=x.sun * white) for x in lights]
        for lights in (made.lights, made.rod_lights)
    )
    blur, noise = rng.uniform(0.3, 1.2), rng.uniform(1.0, 4.0)
    eye = Camera(np.ones(3), 1.0, None, blur=blur, noise=noise, grain=rng)
    return there.see(view), eye


def drive(rng: np.random.Generator, made: World, task: Task) -> Iterator[View]:
    """What a camera sees on the way to a prop: from as far as the course allows, at half a metre a
    second and not quite straight, ``rate`` pictures a second."""
    which = "down" if task.approach in ("bins", "table") else "front"
    aim = AIMS[which][task.approach]
    prop = next((p for p in made.props if p.kind == task.approach), None)
    if prop is None:
        return
    target, forward = _target(rng, prop, task.approach, "front" if which == "front" else "")
    way = math.atan2(forward[1], forward[0]) + rng.uniform(-0.5, 0.5)
    level = float(np.clip(target[2] + rng.uniform(-0.3, 0.3), 0.5 - made.size[2], -0.4))
    far, near = min(aim.far, 9.0), max(aim.near, 0.8)
    if which == "down":
        far, near, level = 2.5, -1.0, float(rng.uniform(-0.85, -0.45))
    phase = rng.uniform(0.0, math.tau, 6)
    ahead, left = np.array([(math.cos(way), math.sin(way)), (-math.sin(way), math.cos(way))])
    for n in range(int((far - near) / 0.5 * task.rate)):
        t = n / task.rate
        sway = np.sin(t * np.array([0.9, 0.6, 1.1, 0.8, 0.7, 1.3]) + phase)
        x, y = target[:2] - (far - 0.5 * t) * ahead + 0.1 * sway[0] * left
        if _within(x, y, made):
            at, turned = (x, y, level + 0.05 * sway[1]), way + 0.08 * sway[2]
            yield as_taken(view_from(which, at, turned, 0.04 * sway[3], 0.03 * sway[4]), 1.0 + t)


def draw(image: np.ndarray, labels: list[Label]) -> np.ndarray:
    out = image.copy()
    for x in labels:
        hue = np.uint8([[[sum(map(ord, x.label)) * 37 % 180, 255, 255]]])
        colour = tuple(int(c) for c in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])
        low, high = (tuple(int(round(v)) for v in p) for p in (x.box[:2], x.box[2:]))
        cv2.rectangle(out, low, high, colour, 1)
        for i, (u, v, there) in enumerate(() if x.keypoints is None else x.keypoints):
            if there:
                cv2.circle(out, (int(u), int(v)), 5 if i == 0 else 2, colour, 1 if i == 0 else -1)
        name = f"{x.label} {x.range:.1f}" if x.range else x.label
        cv2.putText(out, name, (low[0], max(10, low[1] - 3)), 0, 0.4, colour, 1, cv2.LINE_AA)
    return out


def sheet(pictures: list[tuple[np.ndarray, Frame]]) -> np.ndarray:
    """All of them in one, with their labels."""
    height, width = (max(image.shape[i] for image, _ in pictures) for i in (0, 1))
    columns, cells = max(1, round(math.sqrt(len(pictures)))), []
    for image, frame in pictures:
        cell, drawn = np.zeros((height + 4, width, 3), np.uint8), draw(image, frame.labels)
        cell[: drawn.shape[0], : drawn.shape[1]] = drawn
        cells.append(cell)
    cells += [np.zeros_like(cells[0])] * (-len(cells) % columns)
    return np.vstack([np.hstack(cells[i : i + columns]) for i in range(0, len(cells), columns)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("out", type=Path, nargs="?", help="folder of the set; what else is in it stays")
    add("--worlds", type=int, default=200)
    add("--views", type=int, default=40, help="pictures in each world")
    add("--seed", type=int, default=0)
    add("--first", type=int, default=0, help="number of the first world, to add to a set")
    add("--jobs", type=int, default=1, help="processes, each of which takes about 250 MB")
    add("--backgrounds", type=Path, help="folder of real pictures of a pool without props")
    several = {"nargs": "+", "choices": APPROACHES, "metavar": "PROP"}
    add("--approach", **several, help=f"drives to some of {', '.join(APPROACHES)}")
    add("--rate", type=float, default=5.0, help="pictures a second on a drive")
    add("--sheet", type=Path, help="only one picture with all of them and their labels")
    args = parser.parse_args(argv)
    if (args.out is None) == (args.sheet is None):
        parser.error("either a folder or --sheet")
    real = sorted(args.backgrounds.rglob("*")) if args.backgrounds else []
    real = tuple(p for p in real if p.suffix.lower() in dataset.SUFFIXES)
    if args.backgrounds and not real:
        parser.error(f"no pictures in {args.backgrounds}")

    task = Task(args.out, args.seed, 0, args.views, backgrounds=real, rate=args.rate)
    kinds = args.approach or [""]
    numbers = range(args.first, args.first + args.worlds)
    tasks = [replace(task, index=i, approach=kinds[i % len(kinds)]) for i in numbers]
    start, lines, sessions, pictures = time.time(), [], {}, []
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs) if args.jobs > 1 else nullcontext() as pool:
        worlds = (pool.imap if pool else map)(make, tasks)
        for n, (some, session, seen) in enumerate(worlds, 1):
            lines += some
            sessions |= session
            pictures += seen
            count = len(lines) + len(pictures)
            rate = count / (time.time() - start) / max(1, args.jobs)
            done = f"{n}/{len(tasks)} worlds, {count} pictures, {rate:.1f}/s per process"
            print(f"\r{done}", end="", file=sys.stderr)
    print(file=sys.stderr)
    if args.sheet:
        cv2.imwrite(str(args.sheet), sheet(pictures))
        return 0
    dataset.save(args.out, lines, sessions)
    images = (args.out / "images").resolve()
    dataset.describe(args.out / "data.yaml", images, images, drawn=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
