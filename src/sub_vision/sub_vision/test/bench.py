"""A synthetic course and the vehicle's two cameras: what detectors report on the way, with the
errors they make. The props come from the game file and stand still in odom; the truth of every one
is known."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from sub_description.game import load_game
from sub_description.vehicle import load_vehicle
from sub_vision.detect import LEVEL
from sub_vision.detection import Detection, View
from sub_vision.pose import rot_z, wrap

GAME = load_game()
TEMPLATES = Path(__file__).parents[1] / "templates"
VEHICLE = load_vehicle("marlin_v3")
SIZE = {"front": (1920, 1080), "down": (1280, 1024)}
FOCAL = {"front": 1361.0, "down": 931.0}
MOUNT = {camera: VEHICLE.pose(f"{camera}_camera_optical").M for camera in SIZE}
MATRIX = {
    c: np.array([[FOCAL[c], 0.0, SIZE[c][0] / 2], [0.0, FOCAL[c], SIZE[c][1] / 2], [0.0, 0.0, 1.0]])
    for c in SIZE
}
AHEAD, DOWN = LEVEL["front"], LEVEL["down"]
FLOOR = -2.1  # where the props' feet are

# The farthest each label is found from, where the released models and 1080p frames get to [m]
REACH = {
    "gate": 12.0,
    "torpedo_board": 7.0,
    "table": 7.0,
    "red_pole": 6.0,
    "white_pole": 6.0,
    "path": 4.0,
}
REACH_OTHERS, REACH_DOWN = 5.0, 2.6
# How much of a thing must be in the image for it to be found
IN_VIEW = {"gate": 0.35, "red_pole": 0.25, "white_pole": 0.25}

# A course as OSU measured one of 2026's: each prop's x, y, yaw from the start, x towards the gate
COURSE = {
    "gate": (5.0, -0.3, 0.08),
    "path_1": (6.8, -0.4, 0.15),
    "slalom_1": (8.5, 0.1, 0.12),
    "slalom_2": (10.6, 1.2, 0.05),
    "slalom_3": (12.6, 0.5, 0.0),
    "path_2": (13.8, 0.3, -0.7),
    "bins": (15.3, -4.9, 0.6),
    "torpedo_board": (17.0, 3.6, 0.35),
    "octagon": (19.2, 0.0, 0.4),
}
NEIGHBOUR = 13.0  # [m] to the next course, which has the same props


@dataclass
class Prop:
    name: str  # as Perception names it; "bins" is the whole pipeline
    pose: np.ndarray  # [x, y, z, yaw] in odom

    def world(self, points) -> np.ndarray:
        return np.atleast_2d(points) @ rot_z(self.pose[3]).T + self.pose[:3]


@dataclass
class Thing:
    """One thing a detector can find. ``outline`` and ``keypoints`` are in odom."""

    label: str
    prop: Prop
    outline: np.ndarray
    keypoints: np.ndarray | None = None
    normal: np.ndarray | None = None  # towards the side it is seen from; None: seen from all
    down_only: bool = False
    pole: bool = False
    behind: np.ndarray | None = None  # keypoints as they are named from behind
    bias: dict = field(default_factory=dict)


def _circle(diameter: float) -> np.ndarray:
    a = np.arange(16) * np.pi / 8
    return np.c_[0.0 * a, np.cos(a), np.sin(a)] * diameter / 2


def _upright(y: float, z: float, width: float, height: float, x: float = 0.0) -> np.ndarray:
    """A picture's corners as looked at along the prop's x: UL, UR, LR, LL."""
    w, h = width / 2, height / 2
    return np.array([(x, y + w, z + h), (x, y - w, z + h), (x, y - w, z - h), (x, y + w, z - h)])


def _flat(x: float, y: float, z: float, side: float) -> np.ndarray:
    """A level square's corners, the upper left first as seen from above."""
    s = side / 2
    return np.array([(x + s, y + s, z), (x + s, y - s, z), (x - s, y - s, z), (x - s, y + s, z)])


def _area(box: np.ndarray) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _art(square: np.ndarray, art, round_off: float = 0.25) -> np.ndarray:
    """The outline of the art printed on ``square`` (corners UL, UR, LR, LL): its box with the
    corners cut."""
    right, up, width, height = art
    middle = square.mean(axis=0) + right * (square[1] - square[0]) + up * (square[0] - square[3])
    w, h = width / 2 * (square[1] - square[0]), height / 2 * (square[0] - square[3])
    c = 1.0 - 2.0 * round_off
    signs = [(-1, c), (-c, 1), (c, 1), (1, c), (1, -c), (c, -1), (-c, -1), (-1, -c)]
    return np.array([middle + a * w + b * h for a, b in signs])


class Course:
    """Every prop of one course, ``side`` [m] to the left of COURSE. ``survey_left`` and ``layout``
    are what varies, ``floor`` in another pool, and ``hung`` how far to the left of the drawing the
    gate's two panels are."""

    def __init__(
        self,
        places=COURSE,
        side=0.0,
        survey_left=True,
        layout="v1",
        seed=0,
        floor=FLOOR,
        hung=(0.0, 0.0),
    ):
        rng = np.random.default_rng([seed, int(side) + 100])
        self.survey_left, self.layout, self.hung = survey_left, layout, hung
        self.props: dict[str, Prop] = {}
        self.things: list[Thing] = []

        def prop(name, at, z, spread=0.0) -> Prop:
            x, y, yaw = at
            self.props[name] = Prop(
                name, np.array([x, y + side, z + rng.uniform(-1, 1) * spread, yaw])
            )
            return self.props[name]

        p = GAME.props
        for name, at in places.items():
            if name == "gate":
                self._gate(prop(name, at, -0.25, 0.1))
            elif name.startswith("path"):
                self._path(prop(name, at, floor + p["path"]["height"], 0.05))
            elif name.startswith("slalom"):
                self._row(prop(name, at, -1.2, 0.1))
            elif name == "bins":
                self._bins(prop(name, at, floor, 0.03))
            elif name == "torpedo_board":
                self._board(prop(name, at, floor + 0.877, 0.05))
            elif name == "octagon":
                self._octagon(prop(name, at, 0.0))
                self._table(prop("table", at, floor + p["table"]["height"]))

    def _add(self, label, prop, outline, **more) -> None:
        for key in ("keypoints", "behind"):
            if key in more:
                more[key] = prop.world(more[key])
        if "normal" in more:
            more["normal"] = rot_z(prop.pose[3]) @ more["normal"]
        self.things.append(Thing(label, prop, prop.world(outline), **more))

    def _gate(self, gate: Prop) -> None:
        points = {name: np.array(at) for name, at in GAME.gate_keypoints.items()}
        for side, aside in zip(("left", "right"), self.hung, strict=True):
            for name in points:
                if name.startswith(f"{side}_panel"):
                    points[name][1] += aside
        keypoints = np.array(list(points.values()))
        other = {"left": "right", "right": "left"}
        mirrored = np.array(
            [points["_".join(other.get(w, w) for w in name.split("_"))] for name in points]
        )
        self._add("gate", gate, keypoints[:4], keypoints=keypoints, behind=mirrored)
        # From behind the panels are blank
        roles, front = list(GAME.roles.values()), np.array([-1.0, 0.0, 0.0])
        for side, role in zip(
            ("left", "right"), roles if self.survey_left else roles[::-1], strict=True
        ):
            square = np.array([v for k, v in points.items() if k.startswith(f"{side}_panel")])
            for art in role.images:
                outline = _art(square, GAME.art["gate"][art])
                self._add(art, gate, outline, keypoints=square, normal=front)
        # The released models take the divider and the coloured part of the legs for red poles
        leg = points["lower_left"][1]
        for y, top, bottom in (
            (0.0, 0.0, -GAME.props["gate"]["divider"]),
            (leg, -0.15, -1.4),
            (-leg, -0.15, -1.4),
        ):
            self._add("red_pole", gate, np.array([(0.0, y, top), (0.0, y, bottom)]), pole=True)

    def _path(self, path: Prop) -> None:
        length, width = GAME.props["path"]["length"] / 2, GAME.props["path"]["width"] / 2
        corners = np.array(
            [(length, width, 0), (length, -width, 0), (-length, -width, 0), (-length, width, 0)]
        )
        self._add("path", path, corners, keypoints=corners)

    def _row(self, row: Prop) -> None:
        slalom = GAME.props["slalom"]
        half = slalom["pole_height"] / 2
        for label, y in (
            ("red_pole", 0.0),
            ("white_pole", slalom["spacing"]),
            ("white_pole", -slalom["spacing"]),
        ):
            ends = np.array([(0.0, y, half), (0.0, y, -half)])
            self._add(label, row, ends, keypoints=ends, pole=True)

    def _board(self, board: Prop) -> None:
        towards = np.array([-1.0, 0.0, 0.0])
        size = GAME.props["torpedo_board"]["size"]
        sheet = _upright(0, 0, size, size)
        self._add("torpedo_board", board, sheet, keypoints=sheet, normal=towards)
        for art, picture in GAME.pictures(self.layout).items():
            self._add(
                art, board, _art(_upright(*picture.at, *picture.size), (0, 0, 1, 1)), normal=towards
            )
        for opening in GAME.openings(self.layout):
            ring = _circle(opening.ring) + np.array([0.0, *opening.at])
            self._add("opening", board, ring, normal=towards)
            name = f"opening_{opening.role}_{opening.size}"
            self.props[name] = Prop(
                name, np.array([*board.world((0.0, *opening.at))[0], board.pose[3]])
            )

    def _bins(self, bins: Prop) -> None:
        for i, crate in enumerate(GAME.crates):
            c, s = np.cos(crate.up), np.sin(crate.up)
            half = GAME.props["bins"]["image"] / 2
            up, right = np.array([c, s, 0.0]) * half, np.array([s, -c, 0.0]) * half
            middle = np.array([*crate.at, crate.picture])
            square = np.array(
                [middle + up - right, middle + up + right, middle - up + right, middle - up - right]
            )
            # Seen from above, through the rim
            above = {"normal": np.array([0.0, 0.0, 1.0]), "down_only": True}
            outline = _art(square, GAME.art["bins"][crate.art])
            self._add(crate.art, bins, outline, keypoints=square, **above)
            role = GAME.role_of[crate.art]
            n = 1 + sum(GAME.role_of[c.art] == role for c in GAME.crates[:i])
            at = bins.world([*crate.at, crate.rim])[0]
            self.props[f"bin_{role}_{n}"] = Prop(f"bin_{role}_{n}", np.array([*at, bins.pose[3]]))

    def _octagon(self, octagon: Prop) -> None:
        spec = GAME.props["octagon"]
        size, z = spec["picture"]["size"], spec["picture"]["z"]
        for i, art in enumerate(spec["pictures"]):
            turn = rot_z(i * np.pi / 2)
            square = _upright(0, z, size, size, spec["radius"]) @ turn.T
            role, outline = GAME.role_of[art], _art(square, GAME.art["octagon"][art])
            inwards = turn @ (-1.0, 0.0, 0.0)
            self._add(art, octagon, outline, keypoints=square, normal=inwards)
            at = octagon.world(turn @ (spec["radius"], 0.0, z))[0]
            name = f"image_{role}_{GAME.roles[role].images.index(art) + 1}"
            self.props[name] = Prop(name, np.array([*at, wrap(octagon.pose[3] + i * np.pi / 2)]))

    def _table(self, table: Prop) -> None:
        spec = GAME.props["table"]
        above = {"normal": np.array([0.0, 0.0, 1.0]), "down_only": True}
        top = _flat(0, 0, 0, spec["size"])
        self._add("table", table, top, keypoints=top)
        baskets = spec["baskets"]
        for sign, art in zip((1, -1), spec["basket_order"], strict=True):
            bottom = _flat(sign * baskets["x"], 0.0, baskets["rim"] - baskets["depth"], 0.16)
            self._add(art, table, _art(bottom, (0, 0, 1, 1)), **above)
            role = GAME.role_of[art]
            at = table.world((sign * baskets["x"], 0.0, baskets["rim"]))[0]
            self.props[f"basket_{role}"] = Prop(f"basket_{role}", np.array([*at, table.pose[3]]))
        places = [(0.15, 0.12), (-0.14, 0.10), (0.12, -0.16), (-0.15, -0.13)]
        for (art, shape), (x, y) in zip(spec["object_shapes"].items(), places, strict=True):
            size = spec["objects"][shape]
            printed = _flat(x, y, size["height"], size.get("diameter", size.get("side")))
            self._add(art, table, _art(printed, (0, 0, 1, 1)), **above)
            role = GAME.role_of[art]
            name = f"object_{role}_{GAME.roles[role].objects.index(art) + 1}"
            self.props[name] = Prop(name, np.array([*table.world((x, y, size["height"]))[0], 0.0]))


@dataclass
class Noise:
    """What the detections are off by, one sigma each. A bias stays for ``tau`` seconds (inf: for
    the whole run)."""

    white: float = 2.5  # [px] each point, each frame
    point: float = 3.0  # [px] bias of each point
    shift: float = 3.0  # [px] bias common to all points of a thing
    scale: float = 0.015  # bias of its size
    tilt: float = 0.2  # [deg] of the camera's attitude, for the whole run
    tau: float = np.inf
    miss: float = 0.1
    false: float = 0.02  # false detections a frame
    keypoints: tuple[str, ...] = ("gate", "path")  # what the models give keypoints for
    # From behind, the gate's keypoints are where its panels are, or else as the front has them
    mirrored_gate: bool = True


class Bench:
    """A drive past ``courses``: iterate over ``drive`` for each frame's view and detections."""

    def __init__(self, courses: list[Course], noise: Noise | None = None, seed: int = 0):
        self.noise = noise or Noise()
        self.rng = np.random.default_rng(seed)
        self.things = [thing for course in courses for thing in course.things]
        self.outlines = np.concatenate([t.outline for t in self.things])
        self.starts = np.cumsum([0] + [len(t.outline) for t in self.things])
        self.tilt = np.radians(self.noise.tilt) * self.rng.normal(size=(2, 3))
        # Label, corners in odom, from, until, and whether these are its keypoints
        self.false: list[tuple[str, np.ndarray, float, float, bool]] = []
        for thing in self.things:
            n = len(thing.keypoints) if thing.keypoints is not None else 0
            sizes = {"point": (n, 2), "edge": 4, "shift": 2, "scale": None}
            thing.bias = {key: self.rng.normal(size=size) for key, size in sizes.items()}
            thing.bias["stamp"] = 0.0

    def add_false(
        self, label: str, at, size=(0.3, 0.3), since=0.0, until=np.inf, corners=False
    ) -> None:
        """Something at ``at`` in odom that is taken for ``label`` meanwhile, its ``corners`` for the
        keypoints."""
        outline = np.asarray(at, float) + _upright(0, 0, *size)
        self.false.append((label, outline, since, until, corners))

    def drive(
        self, waypoints, rate=12.0, speed=0.35, turn=0.5, cameras=("front",), start=0.0
    ) -> Iterator:
        """Frames along [x, y, z, yaw] waypoints of base_link, a still one after another waiting for
        ``hold`` if a fifth number is given. Yields the view, its detections and base_link's true
        pose."""
        stamp = start
        poses = []
        for a, b in itertools.pairwise(waypoints):
            a4, b4 = np.array(a[:4], float), np.array(b[:4], float)
            delta = b4 - a4
            seconds = max(
                np.linalg.norm(delta[:3]) / speed, abs(delta[3]) / turn, b[4] if len(b) > 4 else 0.0
            )
            n = max(1, int(np.ceil(seconds * rate)))
            poses += [a4 + delta * i / n for i in range(n)]
        phase = self.rng.uniform(0, 6, 4)
        for pose in poses:
            sway = np.sin(stamp * np.array([0.9, 1.1, 0.7, 1.3]) + phase) * (
                0.02,
                0.02,
                0.01,
                np.radians(1.0),
            )
            truth = pose + sway
            lean = np.radians(0.7) * np.sin(stamp * np.array([1.7, 1.4]) + phase[:2])
            for camera in cameras:
                yield *self.frame(camera, truth, lean, stamp), truth
            stamp += 1.0 / rate

    def frame(
        self, camera: str, base: np.ndarray, lean, stamp: float
    ) -> tuple[View, list[Detection]]:
        c, s = np.cos(lean), np.sin(lean)
        roll = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]])
        pitch = np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
        rotation = rot_z(base[3]) @ pitch @ roll
        at = rotation @ MOUNT[camera][:3, 3] + base[:3]
        optical = rotation @ MOUNT[camera][:3, :3]
        detections = self._see(camera, optical, at, stamp)
        self.rng.shuffle(detections)
        # What odometry says: the attitude is a little off
        a, b, g = self.tilt[int(camera == "down")]
        off = np.array([[1, -g, b], [g, 1, -a], [-b, a, 1]])
        u, _, vt = np.linalg.svd(off @ optical)
        return View(
            camera, stamp, u @ vt, at, MATRIX[camera], np.zeros(5), SIZE[camera]
        ), detections

    def _see(self, camera, rotation, at, stamp) -> list[Detection]:
        noise, rng = self.noise, self.rng
        width, height = SIZE[camera]
        focal, center = FOCAL[camera], np.array(SIZE[camera]) / 2

        def pixels(points):
            p = (points - at) @ rotation
            with np.errstate(divide="ignore", invalid="ignore"):
                return focal * p[:, :2] / p[:, 2:] + center, p[:, 2]

        px, depth = pixels(self.outlines)
        found = []
        for i, thing in enumerate(self.things):
            here = slice(self.starts[i], self.starts[i + 1])
            d = depth[here]
            if (
                (d < 0.15).any()
                or (thing.down_only and camera == "front")
                or (thing.pole and camera == "down")
            ):
                continue
            middle = thing.outline.mean(axis=0)
            distance = np.linalg.norm(middle - at)
            reach = REACH_DOWN if camera == "down" else REACH.get(thing.label, REACH_OTHERS)
            if distance > reach or rng.uniform() < noise.miss:
                continue
            if thing.normal is not None and thing.normal @ (at - middle) / distance < np.cos(
                np.radians(70)
            ):
                continue
            if thing.label in ("fire", "blood") and camera == "down":
                # The crate's rim, 0.25 m above the picture, hides it from the side
                over = (at - middle)[:2] * 0.25 / (at - middle)[2]
                if np.abs(over).max() > 0.13:
                    continue
            p = px[here]
            if thing.pole:
                half = focal * GAME.props["slalom"]["pole_diameter"] / 2 / d.mean()
                p = np.concatenate([p - np.array([half, 0.0]), p + np.array([half, 0.0])])
            box = np.r_[p.min(axis=0), p.max(axis=0)]
            clipped = np.clip(box, 0, [width, height, width, height])
            if _area(clipped) < IN_VIEW.get(thing.label, 0.5) * _area(box):
                continue
            bias = self._bias(thing, stamp)
            c = (box[:2] + box[2:]) / 2
            shift = bias["shift"] * noise.shift
            grow = bias["scale"] * noise.scale
            box = (
                box + np.tile(shift, 2) + (box - np.tile(c, 2)) * grow
                + bias["edge"] * noise.point + rng.normal(size=4) * noise.white
            )  # fmt: skip
            if (box[2:] - box[:2] < 2.0).any():
                continue
            box = np.clip(box, 0, [width, height, width, height])
            keypoints = None
            if thing.keypoints is not None and thing.label in noise.keypoints:
                points = thing.keypoints
                front = (at - middle) @ rot_z(thing.prop.pose[3])[:, 0] < 0
                if thing.behind is not None and not front:
                    # Named as they are seen from behind; a network may still draw the front's
                    # layout
                    points = thing.behind
                    if not noise.mirrored_gate:
                        flat = GAME.gate_keypoints.values()
                        points = thing.prop.world(np.array(list(flat)) * (1.0, -1.0, 1.0))
                k, kd = pixels(points)
                if (kd < 0.15).any():
                    continue
                k = (
                    k
                    + shift
                    + (k - c) * grow
                    + bias["point"] * noise.point
                    + rng.normal(size=k.shape) * noise.white
                )
                inside = (k > 0).all(axis=1) & (k < (width, height)).all(axis=1)
                if thing.label == "path":
                    turn = 2 * rng.integers(2)  # either way round
                    k, inside = np.roll(k, turn, axis=0), np.roll(inside, turn)
                keypoints = np.c_[np.clip(k, 0, (width, height)), np.where(inside, 0.9, 0.2)]
            found.append(Detection(thing.label, float(rng.uniform(0.5, 0.95)), box, keypoints))
        for label, outline, since, until, corners in self.false:
            p, d = pixels(outline)
            if since <= stamp < until and (d > 0.3).all():
                box = np.r_[p.min(axis=0), p.max(axis=0)] + rng.normal(size=4) * noise.white
                if (box > 2).all() and (box[2:] < (width - 2, height - 2)).all():
                    keypoints = np.c_[p, np.full(len(p), 0.9)] if corners else None
                    found.append(Detection(label, 0.6, box, keypoints))
        if rng.uniform() < noise.false:
            corner = rng.uniform((0, 0), (width - 200, height - 200))
            label = str(
                rng.choice(
                    ["gate", "red_pole", "white_pole", "opening", "fire", "blood", "compass", "sos"]
                )
            )
            found.append(Detection(label, 0.55, np.r_[corner, corner + rng.uniform(20, 200, 2)]))
        return found

    def _bias(self, thing: Thing, stamp: float) -> dict:
        """An Ornstein-Uhlenbeck process: the longer unseen, the less is left of the last bias."""
        bias = thing.bias
        keep = np.exp(-max(0.0, stamp - bias["stamp"]) / self.noise.tau)
        fresh = np.sqrt(1.0 - keep**2)
        for key in ("point", "edge", "shift", "scale"):
            bias[key] = keep * bias[key] + fresh * self.rng.normal(size=np.shape(bias[key]))
        bias["stamp"] = stamp
        return bias


class Odometry:
    """What a vehicle takes its way for whose gyro is off by a ``scale`` of every turn and by a
    ``drift`` [rad/s]."""

    def __init__(self, scale: float = 0.0, drift: float = 0.0):
        self.scale, self.drift = scale, drift
        self.off, self.shift = 0.0, np.zeros(3)  # from the pool to odom: a turn, then this
        self._last: tuple[float, np.ndarray] | None = None

    def go(self, stamp: float, truth: np.ndarray) -> None:
        """On to where base_link truly is ``[x, y, z, yaw]`` at ``stamp``."""
        if self._last is not None:
            before, last = self._last
            there = self.pose(truth * (1.0, 1.0, 1.0, 0.0))
            self.off += self.scale * wrap(truth[3] - last[3]) + self.drift * (stamp - before)
            # It turns about the vehicle
            self.shift += there[:3] - self.pose(truth * (1.0, 1.0, 1.0, 0.0))[:3]
        self._last = stamp, np.array(truth)

    def pose(self, truth: np.ndarray) -> np.ndarray:
        """Where something that is at ``truth`` is in odom, by a look at it now."""
        at = rot_z(self.off) @ truth[:3] + self.shift
        return np.array([*at, wrap(truth[3] + self.off)])

    def view(self, view: View) -> View:
        turned = rot_z(self.off)
        rotation, position = turned @ view.rotation, turned @ view.position + self.shift
        return replace(view, rotation=rotation, position=position)


def error(pose, truth) -> np.ndarray:
    """x, y, z and yaw."""
    off = np.asarray(pose) - truth
    off[3] = wrap(off[3])
    return off


def looking(camera: str, stamp=0.0, at=(0.0, 0.0, -1.0), yaw=0.0) -> View:
    """The view of a level vehicle's camera that is turned by ``yaw``."""
    lens = MATRIX[camera], np.zeros(5), SIZE[camera]
    return View(camera, stamp, rot_z(yaw) @ LEVEL[camera], np.array(at, dtype=float), *lens)


def pixels(points: np.ndarray, view: View) -> np.ndarray:
    """Where ``points`` in odom are in its image."""
    seen = (points - view.position) @ view.rotation
    return seen[:, :2] / seen[:, 2:] * view.matrix[0, 0] + view.matrix[:2, 2]


def around(points: np.ndarray) -> np.ndarray:
    """The box of these."""
    return np.array([*points.min(axis=0), *points.max(axis=0)])


def near(place: str, x: float, y: float, yaw: float = 0.0, z: float = -1.2) -> tuple[float, ...]:
    """A waypoint at x, y of a prop's frame, turned by ``yaw`` from it."""
    at = np.array(COURSE[place])
    return (*(at[:2] + rot_z(at[2])[:2, :2] @ (x, y)), z, at[2] + yaw)


def waypoints(place: str, *places: tuple[float, ...], **height: float) -> tuple:
    """Waypoints ``(x, y)`` or ``(x, y, yaw)`` in a prop's frame."""
    return tuple(near(place, *at, **height) for at in places)


def print_on(image: np.ndarray, view: View, corners: np.ndarray, picture: np.ndarray) -> None:
    """Draws ``picture`` between ``corners`` in odom (UL, UR, LR, LL) as it looks through some
    metres of water."""
    rays, still = (corners - view.position) @ view.rotation, np.zeros(3)
    pixels = cv2.projectPoints(rays, still, still, view.matrix, view.distortion)[0][:, 0]
    height, width = picture.shape[:2]
    square = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    transform = cv2.getPerspectiveTransform(square, np.float32(pixels))
    water = cv2.GaussianBlur(picture, (0, 0), 1.5) * (0.6, 0.5, 0.15) + (90.0, 80.0, 10.0)
    into = {"dst": image, "borderMode": cv2.BORDER_TRANSPARENT}
    cv2.warpPerspective(water.astype(np.uint8), transform, view.size, **into)
