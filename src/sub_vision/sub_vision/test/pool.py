"""A course in a pool, the vehicle's cameras, and what networks find in their pictures.

Sizes and places come from sub_description. Where a thing shows in a picture is worked out here from
scratch, so that sub_vision's own geometry is never its own witness."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from sub_description.game import art_on, hanging, load_game, lying
from sub_description.vehicle import load_vehicle
from sub_vision.course import CourseMap
from sub_vision.detection import Detection, View

GAME = load_game()
MARLIN = load_vehicle("marlin_v3")
CAMERAS = FRONT, DOWN = "front", "down"
FLOOR = -2.1  # z of the props' feet [m]
# The props that a course map holds; the others are on these
MAPPED = {
    name
    for name in GAME.prop_names()
    if name.startswith(("gate", "path", "slalom", "bin", "torpedo_board", "octagon", "table"))
}
NEIGHBOUR = 13.0  # [m] to the next course, which has the same props

# x, y [m] and yaw [rad] from the release, x towards the gate: one of the courses of 2026
PLACES = {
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
# How far away networks find a thing [m], other things up to 5 m, and all of them from above
REACH = {"gate": 12.0, "torpedo_board": 7.0, "table": 7.0, "red_pole": 6.0, "white_pole": 6.0}
REACH_FRONT, REACH_DOWN = 5.0, 2.6
FLAT = math.cos(math.radians(70.0))  # the most oblique view of a flat thing
INTO_A_CRATE = math.cos(math.radians(27.0))  # beyond it the crate's wall hides the picture
# What networks find now and then where there is nothing
FALSE_FINDS = "gate", "red_pole", "white_pole", "opening", "fire", "blood", "compass", "sos"


def turned(points: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
    return np.stack([c * x - s * y, s * x + c * y, z], axis=-1)


def on(pose: np.ndarray, points) -> np.ndarray:
    """``points`` of a prop that stands at ``pose`` [x, y, z, yaw]."""
    return turned(points, pose[3]) + pose[:3]


def away(pose, truth) -> np.ndarray:
    """From the one to the other: x, y, z and yaw, by the short way."""
    off = np.asarray(pose, dtype=float) - truth
    off[3] = math.remainder(off[3], math.tau)
    return off


# --- The course


@dataclass
class Thing:
    """Something that networks know. ``outline`` and ``keypoints`` are in the pool, ``normal`` is of
    the side that shows it, and ``behind`` are the keypoints as they are named from there."""

    label: str
    prop: str
    outline: np.ndarray
    keypoints: np.ndarray | None = None
    behind: np.ndarray | None = None
    normal: np.ndarray | None = None
    limit: float = FLAT
    camera: str | None = None  # the only one that finds it


def print_of(corners: np.ndarray) -> np.ndarray:
    """The outline of a picture on this sheet, which leaves the sheet's corners white."""
    side = np.roll(corners, -1, axis=0) - corners
    return np.concatenate([corners + 0.25 * side, corners + 0.75 * side])


def ring_of(middle, diameter: float) -> np.ndarray:
    a = np.arange(16) * math.pi / 8
    return np.asarray(middle) + np.c_[0.0 * a, np.cos(a), np.sin(a)] * diameter / 2


def pole_of(top, bottom) -> np.ndarray:
    radius = GAME.props["slalom"]["pole_diameter"] / 2
    around = radius * np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)])
    return np.concatenate([around + top, around + bottom])


class Course:
    """``poses`` [x, y, z, yaw] are where the props are, by the names that missions use, and the
    bins' pipeline. ``left`` is the role on the gate's left panel, ``hung`` how far aside its two
    panels hang [m]; ``aside`` [m] and ``turned_by`` [rad] move the whole course around the
    release."""

    def __init__(
        self,
        places=PLACES,
        left="SURVEY",
        layout="v1",
        floor=FLOOR,
        aside=0.0,
        hung=(0.0, 0.0),
        turned_by=0.0,
        seed=0,
    ):
        random = np.random.default_rng(seed)
        self.left, self.layout, self.floor, self.hung = left, layout, floor, hung
        self.poses: dict[str, np.ndarray] = {}
        self.things: list[Thing] = []
        props = GAME.props
        heights = {  # and how well the crew keeps them
            "gate": (-0.25, 0.1),
            "path": (floor + props["path"]["height"], 0.05),
            "slalom": (-1.2, 0.1),
            "bins": (floor, 0.03),
            "torpedo": (floor + 0.877, 0.05),
            "octagon": (0.0, 0.0),
        }
        for name, (x, y, yaw) in places.items():
            kind = name.split("_")[0]
            height, sigma = heights[kind]
            pose = np.array([x, y + aside, height + sigma * random.uniform(-1, 1), yaw])
            pose[:3], pose[3] = turned(pose[:3], turned_by), yaw + turned_by
            self.poses[name] = pose
            getattr(self, f"_{kind}")(name, pose)

    @property
    def bearing(self) -> float:
        """The gate's from the release [rad], which the crew knows after the coin flip."""
        return math.atan2(*self.poses["gate"][1::-1])

    def near(self, place: str, x: float, y: float, yaw=0.0, z=-1.1) -> tuple[float, ...]:
        """A waypoint at ``x``, ``y`` of a prop's frame, turned by ``yaw`` from it."""
        pose = self.poses[place]
        return *on(pose, (x, y, 0.0))[:2], z, pose[3] + yaw

    def way(self, *places: str) -> list[tuple[float, ...]]:
        """How a mission goes from the release past these, or past everything."""
        low = self.floor + 1.45
        points = {
            "gate": [("gate", -2.6, 0.2), ("gate", 1.0, 0.75)],
            "slalom": [
                ("slalom_1", -1.8, 0.76),
                ("slalom_1", 0.5, 0.76),
                ("slalom_2", 0.5, 0.76),
                ("slalom_3", 0.6, 0.76),
            ],
            "path_2": [("path_2", 0.3, 0.0, 0.0, low)],
            "bins": [
                ("bins", x, y, 0.0, low)
                for x, y in ((-1.0, -0.2), (0.4, -0.2), (0.3, 0.4), (-0.2, 0.2))
            ],
            "torpedo_board": [
                ("torpedo_board", x, y, 0.0, self.floor + 0.9)
                for x, y in ((-3.5, 0.3), (-1.6, 0.0))
            ],
            "octagon": [("octagon", -2.2, 0.2, 0.0, -0.95)]
            + [("octagon", 0.2, 0.0, yaw, -0.6) for yaw in (0.0, 3.14, 6.28)],
        }
        start = [(0.0, 0.0, -1.1, self.poses["gate"][3])]
        return start + [self.near(*point) for place in places or points for point in points[place]]

    def _add(self, label: str, name: str, pose, outline, normal=None, **more) -> None:
        points = {k: on(pose, v) for k, v in more.items() if k in ("keypoints", "behind")}
        normal = None if normal is None else turned(normal, pose[3])
        self.things.append(
            Thing(label, name, on(pose, outline), normal=normal, **{**more, **points})
        )

    def _part(self, name: str, pose, at, yaw=0.0) -> str:
        self.poses[name] = np.array([*on(pose, at), pose[3] + yaw])
        return name

    def _gate(self, name, pose):
        points = {k: np.array(v) for k, v in GAME.gate_keypoints.items()}
        for side, by in zip(("left", "right"), self.hung, strict=True):
            for corner in (k for k in points if k.startswith(side)):
                points[corner][1] += by
        swap = {"left": "right", "right": "left"}
        behind = [points["_".join(swap.get(w, w) for w in k.split("_"))] for k in points]
        corners = np.array(list(points.values()))
        front = {"camera": "front"}
        self._add("gate", name, pose, corners[:4], keypoints=corners, behind=behind, **front)
        roles = sorted(GAME.roles, key=lambda role: role != self.left)
        for side, role in zip(("left", "right"), roles, strict=True):
            panel = np.array([v for k, v in points.items() if k.startswith(side)])
            for art in GAME.roles[role].images:
                picture = print_of(art_on(panel, GAME.art["gate"][art]))
                self._add(art, name, pose, picture, normal=(-1, 0, 0), **front)
        # Networks take the red divider and the red part of the legs for poles
        leg = points["lower_left"][1]
        for y, low in ((0.0, -GAME.props["gate"]["divider"]), (leg, -1.4), (-leg, -1.4)):
            post = pole_of((0.0, y, -0.15 * (y != 0.0)), (0.0, y, low))
            self._add("red_pole", name, pose, post, **front)

    def _path(self, name, pose):
        path = GAME.props["path"]
        corners = lying((0, 0, 0), path["width"], path["length"])
        self._add("path", name, pose, corners, keypoints=corners)

    def _slalom(self, name, pose):
        half, spacing = GAME.props["slalom"]["pole_height"] / 2, GAME.props["slalom"]["spacing"]
        for label, y in (("red_pole", 0), ("white_pole", spacing), ("white_pole", -spacing)):
            self._add(label, name, pose, pole_of((0, y, half), (0, y, -half)), camera="front")

    def _bins(self, name, pose):
        numbers = {role: itertools.count(1) for role in GAME.roles}
        size = GAME.props["bins"]["image"]
        for crate in GAME.crates:
            role = GAME.role_of[crate.art]
            part = self._part(f"bin_{role}_{next(numbers[role])}", pose, (*crate.at, crate.rim))
            sheet = lying((*crate.at, crate.picture), size, size, crate.up)
            picture = print_of(art_on(sheet, GAME.art["bins"][crate.art]))
            above = {"normal": (0, 0, 1), "limit": INTO_A_CRATE, "camera": "down"}
            self._add(crate.art, part, pose, picture, **above)

    def _torpedo(self, name, pose):
        size, towards = GAME.props["torpedo_board"]["size"], {"normal": (-1, 0, 0)}
        self._add("torpedo_board", name, pose, hanging((0, 0, 0), size, size), **towards)
        for art, picture in GAME.pictures(self.layout).items():
            sheet = hanging((0, *picture.at), *picture.size)
            self._add(art, name, pose, print_of(sheet), **towards)
        for opening in GAME.openings(self.layout):
            at = (0.0, *opening.at)
            part = self._part(f"opening_{opening.role}_{opening.size}", pose, at)
            self._add("opening", part, pose, ring_of(at, opening.ring), **towards)

    def _octagon(self, name, pose):
        octagon, table = GAME.props["octagon"], GAME.props["table"]
        size, z = octagon["picture"]["size"], octagon["picture"]["z"]
        for i, art in enumerate(octagon["pictures"]):
            role, yaw = GAME.role_of[art], i * math.pi / 2
            sheet = turned(hanging((octagon["radius"], 0, z), size, size), yaw)
            image = f"image_{role}_{GAME.roles[role].images.index(art) + 1}"
            at = turned((octagon["radius"], 0, z), yaw)
            self._part(image, pose, at, yaw)
            picture = print_of(art_on(sheet, GAME.art["octagon"][art]))
            self._add(art, image, pose, picture, normal=turned((-1.0, 0, 0), yaw), camera="front")

        top = pose + np.array([0, 0, self.floor + table["height"], 0])
        self.poses["table"] = top
        sheet = lying((0, 0, 0), table["size"], table["size"])
        self._add("table", "table", top, sheet)
        above = {"normal": (0, 0, 1), "camera": "down"}
        baskets = table["baskets"]
        for x, art in zip((baskets["x"], -baskets["x"]), table["basket_order"], strict=True):
            part = self._part(f"basket_{GAME.role_of[art]}", top, (x, 0, baskets["rim"]))
            sheet = lying((x, 0, baskets["rim"] - baskets["depth"]), 0.16, 0.16)
            self._add(art, part, top, print_of(sheet), **above)
        places = [(0.15, 0.12), (-0.14, 0.10), (0.12, -0.16), (-0.15, -0.13)]
        for (art, shape), (x, y) in zip(table["object_shapes"].items(), places, strict=True):
            role, spec = GAME.role_of[art], table["objects"][shape]
            number = GAME.roles[role].objects.index(art) + 1
            part = self._part(f"object_{role}_{number}", top, (x, y, spec["height"]))
            side = spec.get("diameter", spec.get("side"))
            self._add(art, part, top, print_of(lying((x, y, spec["height"]), side, side)), **above)

    def measured(self, sigma=0.5, off=0.3, seed=0) -> CourseMap:
        """The course map of a team that is ``off`` by so much [m]. The crates hang on one frame."""
        random, gate = np.random.default_rng(seed), self.poses["gate"]
        props, errors = {}, {}
        for name, pose in self.poses.items():
            if name not in MAPPED or name == "gate":
                continue
            x, y, _ = turned(pose[:3] - gate[:3], -gate[3])
            what = "bins" if name.startswith("bin_") else name
            error = errors.setdefault(what, random.normal(0.0, off, 2))
            props[name] = np.array([x + error[0], y + error[1], pose[2], pose[3] - gate[3]])
        from_start = math.hypot(gate[0], gate[1]), 0.0, gate[3] - self.bearing
        return CourseMap(props, sigma, np.array(from_start))


# --- What networks find


@dataclass(frozen=True)
class Errors:
    """Of the detections, one sigma each. Those that last are the same for ``fade`` seconds."""

    white: float = 2.5  # [px] of every edge and point, in every picture
    point: float = 3.0  # [px] of every edge and point, lasting
    shift: float = 3.0  # [px] of all of a thing together, lasting
    scale: float = 0.015  # of its size, lasting
    fade: float = math.inf
    mounted: float = 0.2  # [deg] of the camera
    miss: float = 0.1  # of what is in view
    false: float = 0.02  # finds in a picture that are nothing


@dataclass(frozen=True)
class Decoy:
    """Something flat, ``size`` [m] wide and high, that networks take for a ``label`` for a
    while."""

    label: str
    at: tuple[float, float, float]
    size: tuple[float, float]
    since: float = 0.0
    until: float = math.inf


class Camera:
    """One of the vehicle's, as its description has it, but for its lens's ``distortion``."""

    def __init__(self, name: str, distortion=(0.0,) * 5):
        spec, pose = MARLIN.devices[f"{name}_camera"].camera, MARLIN.pose(f"{name}_camera_optical")
        self.name, self.size = name, (spec.width, spec.height)
        self.focal = spec.width / 2 / math.tan(math.radians(spec.horizontal_fov) / 2)
        self.matrix = np.diag([self.focal, self.focal, 1.0])
        self.matrix[:2, 2] = spec.width / 2, spec.height / 2
        self.mount, self.distortion = pose.M, np.array(distortion)

    def view(self, base: np.ndarray, stamp=0.0, lean=(0.0, 0.0)) -> View:
        """From a vehicle at ``base`` [x, y, z, yaw] that leans by so much [rad]."""
        c, s = np.cos(lean), np.sin(lean)
        roll = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]])
        pitch = np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
        level = turned((pitch @ roll @ self.mount[:3]).T, base[3]).T
        at = level[:, 3] + base[:3]
        return View(self.name, stamp, level[:, :3], at, self.matrix, self.distortion, self.size)


def pixels(points: np.ndarray, view: View) -> tuple[np.ndarray, np.ndarray]:
    """Where these are in its picture, and how far ahead of it [m]."""
    seen, still = (np.atleast_2d(points) - view.position) @ view.rotation, np.zeros(3)
    return cv2.projectPoints(seen, still, still, view.matrix, view.distortion)[0][:, 0], seen[:, 2]


def paint(image: np.ndarray, view: View, corners: np.ndarray, picture: np.ndarray) -> None:
    """Hangs ``picture`` between these (upper left first, clockwise), as metres of water show it."""
    height, width = picture.shape[:2]
    square = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    transform = cv2.getPerspectiveTransform(square, np.float32(pixels(corners, view)[0]))
    water = cv2.GaussianBlur(picture, (0, 0), 1.5) * (0.6, 0.5, 0.15) + (90.0, 80.0, 10.0)
    into = {"dst": image, "borderMode": cv2.BORDER_TRANSPARENT}
    cv2.warpPerspective(water.astype(np.uint8), transform, view.size, **into)


def box_of(points: np.ndarray) -> np.ndarray:
    return np.concatenate([points.min(axis=0), points.max(axis=0)])


class Networks:
    """All of them together, looking at ``courses``. ``decoys`` may be added at any time."""

    def __init__(self, courses: Iterable[Course], errors: Errors, seed: int):
        self.random, self.errors = np.random.default_rng([seed, 1]), errors
        self.things = [thing for course in courses for thing in course.things]
        self.decoys: list[Decoy] = []
        self.middles = np.array([t.outline.mean(axis=0) for t in self.things])
        none = np.zeros(3)
        self.normals = np.array([none if t.normal is None else t.normal for t in self.things])
        self.limits = np.array([-1.0 if t.normal is None else t.limit for t in self.things])
        self.reach = {
            "front": np.array([REACH.get(t.label, REACH_FRONT) for t in self.things]),
            "down": np.full(len(self.things), REACH_DOWN),
        }
        for camera, reach in self.reach.items():
            reach[[t.camera not in (None, camera) for t in self.things]] = 0.0
        # Of each: two for the shift, one for the size, four edges, x and y of up to 12 points
        self.lasting = self.random.normal(size=(len(self.things), 31))
        self.last_seen = np.zeros(len(self.things))
        turns = math.radians(errors.mounted) * self.random.normal(size=(2, 3))
        self.mounts = {c: cv2.Rodrigues(turn)[0] for c, turn in zip(CAMERAS, turns, strict=True)}

    def look(self, view: View) -> list[Detection]:
        to = self.middles - view.position
        distance = np.linalg.norm(to, axis=1)
        shown = -(to * self.normals).sum(axis=1) >= self.limits * distance
        near = distance < self.reach[view.camera]
        found = [self._find(i, view) for i in np.flatnonzero(shown & near)]
        found += [self._decoy(d, view) for d in self.decoys if d.since <= view.stamp < d.until]
        if self.random.uniform() < self.errors.false:
            corner = self.random.uniform((0, 0), np.array(view.size) - 200)
            box = np.concatenate([corner, corner + self.random.uniform(20, 200, 2)])
            found.append(Detection(str(self.random.choice(FALSE_FINDS)), 0.55, box))
        return [d for d in found if d is not None]

    def _find(self, i: int, view: View) -> Detection | None:
        thing, errors, random = self.things[i], self.errors, self.random
        outline, ahead = pixels(thing.outline, view)
        if ahead.min() < 0.15 or random.uniform() < errors.miss:
            return None
        whole, limits = box_of(outline), np.tile(view.size, 2)
        size = whole[2:] - whole[:2]
        in_view = np.prod(np.diff(np.clip(whole, 0, limits).reshape(2, 2), axis=0) / size)
        if in_view < (0.25 if thing.label in ("gate", "red_pole", "white_pole") else 0.5):
            return None

        keep = math.exp(-(view.stamp - self.last_seen[i]) / errors.fade)
        fresh = math.sqrt(1.0 - keep**2) * random.normal(size=self.lasting.shape[1])
        lasting = self.lasting[i] = keep * self.lasting[i] + fresh
        self.last_seen[i] = view.stamp
        shift, grow = lasting[:2] * errors.shift, 1.0 + lasting[2] * errors.scale
        middle = whole.reshape(2, 2).mean(axis=0)

        def seen(points: np.ndarray, own: np.ndarray) -> np.ndarray:
            white = random.normal(size=points.shape) * errors.white
            off = own[: points.size].reshape(points.shape) * errors.point
            return middle + (points - middle) * grow + shift + off + white

        box = np.clip(seen(whole.reshape(2, 2), lasting[3:7]).ravel(), 0, limits)
        if (box[2:] - box[:2] < 2.0).any():
            return None
        keypoints = None
        if thing.keypoints is not None:
            from_behind = thing.behind is not None and self._is_behind(thing, view)
            points, ahead = pixels(thing.behind if from_behind else thing.keypoints, view)
            if ahead.min() < 0.15:
                return None
            points = seen(points, lasting[7:])
            inside = ((points > 0) & (points < view.size)).all(axis=1)
            scored = np.where(inside, 0.9, 0.2)
            keypoints = np.column_stack([np.clip(points, 0, view.size), scored])
            if thing.label == "path":  # whose ends look the same
                keypoints = np.roll(keypoints, 2 * random.integers(2), axis=0)
        return Detection(thing.label, float(random.uniform(0.5, 0.95)), box, keypoints)

    @staticmethod
    def _is_behind(thing: Thing, view: View) -> bool:
        right, up = thing.outline[1] - thing.outline[0], thing.outline[0] - thing.outline[3]
        return np.cross(right, up) @ (view.position - thing.outline[0]) < 0.0

    def _decoy(self, decoy: Decoy, view: View) -> Detection | None:
        points, ahead = pixels(hanging(decoy.at, *decoy.size), view)
        if ahead.min() < 0.3:
            return None
        box = box_of(points) + self.random.normal(size=4) * self.errors.white
        whole = (box > 2.0).all() and (box[2:] < np.array(view.size) - 2).all()
        return Detection(decoy.label, 0.6, box) if whole else None
