from __future__ import annotations

import math
import zlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache

import numpy as np

from sub_description.game import Game, Role
from sub_description.vehicle import Transform, Vehicle
from sub_sim.truth import Truth, at, turned
from sub_sim.visible_things import BEHIND, ON, Thing, Window, transform_points
from sub_vision.detection import KEYPOINTS, Detection
from sub_vision.models import Spec

# [m] The released networks' reach in renders of clear water, front camera
RANGES = {
    "gate": 12.0,
    "red_pole": 8.0,
    "white_pole": 8.0,
    "torpedo_board": 8.0,
    "opening": 8.0,
    "path": 5.0,
}
PICTURE_RANGE = 7.0  # [m]
HALF_FOUND_SIDE = 20.0  # [px] side of a square that is found half the time
SMALL_SLOPE = 4.0  # [px]
BLUR = 12.0  # [px] of motion that hides two of three
EXPOSURE = {"front": 0.010, "down": 0.002}  # [s]
NEAREST = 0.15  # [m]
EPISODE = 2.0  # [s]

LYING = {"path", "table", "crate", "fire", "blood", "warning", "helmet"}
OBJECTS = {"nut_bolt", "plug", "pill", "bandage"}
FINDS = {"front": frozenset(KEYPOINTS) - {"crate"}, "down": frozenset(LYING | OBJECTS)}
WITH_KEYPOINTS = frozenset(("gate", "path"))


# [m] and the chance up to there, nearest first: beyond the last nothing is found
Recalls = Sequence[tuple[float, float]]


@dataclass(frozen=True)
class Quality:
    """`good` guesses at networks trained for these props, `measured` is as the released did."""

    recall: float  # in plain view, within RANGES
    lost: float  # for an EPISODE
    pixels: float  # [px] sigma of a corner or an edge, half of its variance constant for the run
    fraction: float  # the same by the thing's size, whichever is more
    mistaken: float  # up close; five times that at the end of its range
    ghosts: float  # [1/min] per camera, for one frame each
    clarity: float  # of the water: share of RANGES
    latency: float  # [s]
    front: Mapping[str, Recalls] = field(default_factory=dict)
    down: Mapping[str, Recalls] = field(default_factory=dict)

    @property
    def known(self) -> dict[str, Mapping[str, Recalls]]:
        return {"front": self.front, "down": self.down}

    def __post_init__(self):
        chances = [("recall", self.recall), ("lost", self.lost), ("mistaken", self.mistaken)]
        for camera, known in self.known.items():
            for label, recalls in known.items():
                if label not in KEYPOINTS:
                    raise ValueError(f"{camera}: networks have no label {label!r}")
                distances = [distance for distance, _ in recalls]
                if not distances or distances[0] <= 0.0 or distances != sorted(set(distances)):
                    raise ValueError(f"{camera}: {label} takes [metres, chance], nearest first")
                chances += [(f"{camera}: {label}", chance) for _, chance in recalls]
        for name, chance in chances:
            if not 0.0 <= chance <= 1.0:
                raise ValueError(f"{name} must be a chance from 0 to 1, not {chance}")
        for name in ("pixels", "fraction", "ghosts", "clarity", "latency"):
            if not 0.0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must not be negative")


GOOD = Quality(
    recall=0.9,
    lost=0.03,
    pixels=4.0,
    fraction=0.01,
    mistaken=0.01,
    ghosts=8.0,
    clarity=1.0,
    latency=0.08,
)
QUALITIES = {
    "perfect": replace(
        GOOD, recall=1.0, lost=0.0, pixels=0.0, fraction=0.0, mistaken=0.0, ghosts=0.0, latency=0.0
    ),
    "good": GOOD,
    # The released networks in photographs of the 2026 finals (remora's pose/README.md, `real`):
    # these, and nothing else of 97.
    "measured": replace(
        GOOD,
        recall=0.02,
        front={"opening": ((1.5, 0.14), (3.2, 0.58)), "torpedo_board": ((8.0, 0.16),)},
        down={"fire": ((2.0, 0.06),), "blood": ((2.0, 0.06),)},
    ),
}


@dataclass(frozen=True)
class Camera:
    """Without lens distortion, as the simulator's."""

    name: str
    width: int
    height: int
    focal: float  # [px]
    pose: Transform  # of the optical frame, in base_link

    @classmethod
    def of(cls, vehicle: Vehicle, name: str) -> Camera:
        spec = vehicle.devices[f"{name}_camera"].camera
        focal = spec.width / 2 / math.tan(math.radians(spec.horizontal_fov) / 2)
        return cls(name, spec.width, spec.height, focal, vehicle.pose(f"{name}_camera_optical"))

    def off_by(self, x: float, y: float, z: float, focal: float) -> Camera:
        return replace(self, focal=self.focal * (1.0 + focal), pose=self.pose @ turned(x, y, z))

    @cached_property
    def matrix(self) -> np.ndarray:
        x, y = self.size / 2
        return np.array([[self.focal, 0.0, x], [0.0, self.focal, y], [0.0, 0.0, 1.0]])

    @cached_property
    def size(self) -> np.ndarray:
        return np.array([self.width, self.height], dtype=float)


@dataclass(frozen=True)
class Image:
    camera: Camera
    optical: np.ndarray  # the optical frame in the pool frame
    t: float  # [s]
    blur: float  # [px]

    @cached_property
    def key(self) -> int:
        return zlib.crc32(self.camera.name.encode())

    def rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng((*key, self.key, round(self.t * 1000)))

    def points(self, pose: np.ndarray, points: np.ndarray) -> np.ndarray:
        return (transform_points(pose, points) - self.optical[:3, 3]) @ self.optical[:3, :3]


@dataclass(frozen=True)
class Box:
    whole: np.ndarray
    inside: np.ndarray

    @classmethod
    def around(cls, points: np.ndarray, camera: Camera) -> Box:
        """`points` are in the optical frame, all of them ahead."""
        pixels = camera.focal * points[:, :2] / points[:, 2:] + camera.size / 2
        whole = np.concatenate([pixels.min(axis=0), pixels.max(axis=0)])
        return cls(whole, np.clip(whole, 0.0, np.tile(camera.size, 2)))

    @property
    def size(self) -> np.ndarray:
        return np.maximum(self.whole[2:] - self.whole[:2], 1e-6)

    @property
    def area(self) -> float:
        return float(np.maximum(self.inside[2:] - self.inside[:2], 0.0).prod())

    def off_by(self, sigma: float, noise: np.ndarray, camera: Camera) -> np.ndarray:
        """At most by a part of a thin thing's width, and not where the image cuts it."""
        edges = noise * np.minimum(sigma, 0.2 * np.tile(self.size, 2))
        off = np.clip(self.whole + edges, 0.0, np.tile(camera.size, 2))
        return np.where(self.inside == self.whole, off, self.inside)


def _pictures(role: Role) -> tuple[str, ...]:
    return (*role.images, role.bin, role.openings["small"], *role.objects, role.basket)


class SimulatedDetector:
    """Repeatable by seed, poses and times. `finds`: by camera and label, whether with keypoints."""

    def __init__(
        self,
        truth: Truth,
        game: Game,
        quality: Quality,
        seed: int = 0,
        finds: Mapping[str, Mapping[str, bool]] | None = None,
    ):
        self.quality = quality
        self.seed = seed
        self.finds = finds_everything() if finds is None else finds
        # The other role's in its place
        ours, theirs = (_pictures(role) for role in game.roles.values())
        self._mistaken = dict(zip((*ours, *theirs), (*theirs, *ours), strict=True))
        self._mistaken |= {"red_pole": "white_pole", "white_pole": "red_pole"}

        self._things: list[Thing] = []
        self._keys: list[int] = []
        poses = []
        self._objects: dict[str, int] = {}
        for i, prop in enumerate(truth.props):
            for thing in ON[prop.kind](prop, game) if prop.kind in ON else ():
                if thing.is_lookalike and not quality.mistaken:
                    continue
                if prop.kind == "object":
                    self._objects[prop.name] = len(self._things)
                self._things.append(thing)
                self._keys.append(zlib.crc32(f"{i} {thing.name}".encode()))
                poses.append(prop.pose.M)
        self._poses = np.array(poses)
        self._middles = np.zeros((len(poses), 3))
        self._normals = np.zeros((len(poses), 3))
        for i in range(len(poses)):
            self._place(i, self._poses[i])
        self._limits = np.array([t.min_facing_cosine if t.normal else -1.0 for t in self._things])
        self._recalls = {
            camera: [known.get(thing.label) or self._usual_recall(thing) for thing in self._things]
            for camera, known in quality.known.items()
        }
        self._ranges = {
            camera: np.array([recalls[-1][0] for recalls in of_things])
            for camera, of_things in self._recalls.items()
        }
        self._looked_at: dict[str, float] = {}

    def _usual_recall(self, thing: Thing) -> Recalls:
        away = self.quality.clarity * RANGES.get(thing.label, PICTURE_RANGE)
        return ((away, self.quality.recall),)

    def _place(self, i: int, pose: np.ndarray) -> None:
        thing = self._things[i]
        self._poses[i] = pose
        self._middles[i] = transform_points(pose, thing.outline).mean(axis=0)
        self._normals[i] = pose[:3, :3] @ (thing.normal or (0.0, 0.0, 0.0))

    def move(self, name: str, pose: Transform) -> None:
        self._place(self._objects[name], pose.M)

    def detect(
        self, camera: Camera, vehicle: Transform, t: float, turning: float = 0.0
    ) -> list[Detection]:
        """`vehicle` is base_link in the pool frame, `turning` in [rad/s]."""
        blur = turning * camera.focal * EXPOSURE[camera.name]
        image = Image(camera, (vehicle @ camera.pose).M, t, blur)
        found = [
            self._find(image, self._things[i], self._poses[i], self._keys[i], away, recall)
            for i, away, recall in self._in_range(image)
        ]
        found.append(self._false_detection(image))
        return [detection for detection in found if detection is not None]

    def _in_range(self, image: Image) -> Iterator[tuple[int, float, float]]:
        """Index, share of the range, and the chance to be found."""
        camera, optical = image.camera.name, image.optical
        ranges = self._ranges[camera]
        to = self._middles - optical[:3, 3]
        distance = np.linalg.norm(to, axis=1)
        facing = -(to * self._normals).sum(axis=1) > self._limits * distance
        ahead = to @ optical[:3, 2] > NEAREST
        for i in np.flatnonzero(facing & ahead & (distance < ranges)):
            if self._things[i].label in self.finds[camera]:
                recalls = self._recalls[camera][i]
                recall = next(chance for limit, chance in recalls if distance[i] < limit)
                yield i, distance[i] / ranges[i], recall

    def _find(
        self,
        image: Image,
        thing: Thing,
        pose: np.ndarray,
        key: int,
        away: float,
        recall: float,
    ) -> Detection | None:
        """`away` is the share of the range."""
        box = _box_of(thing, pose, image)
        if box is None:
            return None
        quality, camera = self.quality, image.camera
        rng = image.rng(self.seed, key)
        lost, mistaken = _episode(self.seed, key, image.key, int(image.t // EPISODE))
        clear = recall * self._clearness(box, image.blur)
        if lost < quality.lost or rng.random() >= clear:
            return None
        label, other = thing.label, self._mistaken.get(thing.label)
        if mistaken < quality.mistaken * (1.0 + 4.0 * away) and other in self.finds[camera.name]:
            label = other

        keypoints = None
        if thing.keypoints is not None and self.finds[camera.name][thing.label]:
            keypoints = image.points(pose, thing.keypoints)
        count = 4 + (0 if keypoints is None else keypoints.size)
        noise = _constant_error(self.seed, key, count) + rng.standard_normal(count)
        noise /= math.sqrt(2.0)
        sigma = max(quality.pixels, quality.fraction * float(box.size.max()))
        if keypoints is not None:
            keypoints = _seen_keypoints(
                thing.label, keypoints, sigma * noise[4:].reshape(-1, 3), camera
            )
        score = float(np.clip(0.55 + 0.4 * clear + 0.03 * rng.standard_normal(), 0.5, 0.99))
        return Detection(label, score, box.off_by(sigma, noise[:4], camera), keypoints)

    def _clearness(self, box: Box, blur: float) -> float:
        if not self.quality.pixels:
            return 1.0
        small = 1.0 + math.exp((HALF_FOUND_SIDE - math.sqrt(box.area)) / SMALL_SLOPE)
        return math.exp(-((blur / BLUR) ** 2)) / small

    def _false_detection(self, image: Image) -> Detection | None:
        camera, optical, t = image.camera, image.optical, image.t
        since = min(max(t - self._looked_at.get(camera.name, t), 0.0), 1.0)
        self._looked_at[camera.name] = t
        rng = image.rng(self.seed)
        looks = [thing for thing in self._things if thing.label in self.finds[camera.name]]
        if not looks or rng.random() >= self.quality.ghosts / 60.0 * since:
            return None
        thing = replace(looks[rng.integers(len(looks))], window=None)
        away = rng.uniform(1.5, 6.0) if camera.name == "front" else rng.uniform(0.8, 1.6)
        ray = rng.uniform(-0.4, 0.4, 2) * camera.size / camera.focal
        place = optical[:3, 3] + optical[:3, :3] @ np.array([*ray, 1.0]) * away
        yaw = math.atan2(optical[1, 2], optical[0, 2]) + rng.uniform(-0.5, 0.5)
        if thing.normal == BEHIND:
            yaw += math.pi
        pose = at(0.0, 0.0, 0.0, yaw).M
        pose[:3, 3] = place - pose[:3, :3] @ thing.outline.mean(axis=0)
        key = zlib.crc32(f"{thing.name} {t}".encode())
        found = self._find(replace(image, blur=0.0), thing, pose, key, away=0.0, recall=1.0)
        return None if found is None else replace(found, score=0.5 + 0.3 * (found.score - 0.5))


def _box_of(thing: Thing, pose: np.ndarray, image: Image) -> Box | None:
    outline = thing.outline
    if thing.window is not None:
        outline = _through(thing.window, outline, pose, image.optical[:3, 3])
        if outline is None:
            return None
    points = image.points(pose, outline)
    if points[:, 2].min() < NEAREST:
        return None
    box = Box.around(points, image.camera)
    enough = 0.35 if thing.label == "gate" else 0.5
    return box if box.area >= enough * box.size.prod() else None


def _seen_keypoints(
    label: str, points: np.ndarray, noise: np.ndarray, camera: Camera
) -> np.ndarray:
    ahead = points[:, 2] > NEAREST
    pixels = camera.focal * points[:, :2] / np.where(ahead, points[:, 2], 1.0)[:, None]
    pixels = pixels + camera.size / 2 + noise[:, :2]
    if label == "path" and pixels[:2, 1].mean() > pixels[2:, 1].mean():
        pixels = np.roll(pixels, 2, axis=0)
    inside = ahead & (pixels > 0.0).all(axis=1) & (pixels < camera.size).all(axis=1)
    at_edge = np.clip(pixels, 0.0, camera.size)
    if label == "path" and ahead.all():
        # Its long sides end at the image's edge, as in sub_vision's marker.corners
        for side in ((1, 2), (3, 0)):
            if (part := _part_within(pixels[list(side)], camera.size)) is not None:
                at_edge[list(side)] = part
    return np.column_stack([at_edge, np.where(inside, 0.9, 0.05)])


def _part_within(line: np.ndarray, size: np.ndarray) -> np.ndarray | None:
    start, along = line[0], line[1] - line[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        edges = np.sort([-start / along, (size - start) / along], axis=0)
    # 0 / 0 along an edge that it never crosses
    first, last = np.nanmax([0.0, *edges[0]]), np.nanmin([1.0, *edges[1]])
    return start + np.outer((first, last), along) if first < last else None


def finds_nothing() -> dict[str, dict[str, bool]]:
    return {camera: {} for camera in FINDS}


def finds_everything(keypoints: bool = False) -> dict[str, dict[str, bool]]:
    return {
        camera: {label: keypoints or label in WITH_KEYPOINTS for label in labels}
        for camera, labels in FINDS.items()
    }


def finds_configured(networks: Iterable[Spec]) -> dict[str, dict[str, bool]]:
    finds = finds_nothing()
    for network in networks:
        for camera in network.cameras:
            for label in network.labels & FINDS[camera]:
                known = finds[camera].get(label, label == "path")
                finds[camera][label] = known or network.keypoints
    return finds


def _through(
    window: Window, outline: np.ndarray, pose: np.ndarray, camera: np.ndarray
) -> np.ndarray | None:
    """None if less than half is seen."""
    camera = pose[:3, :3].T @ (camera - pose[:3, 3])
    floor = outline[0, 2]
    if camera[2] < window.height + 0.05:
        return None
    # Projected onto the floor from the camera, the window is larger by this
    reach = (camera[2] - floor) / (camera[2] - window.height)
    middle = camera[:2] + (np.array(window.middle) - camera[:2]) * reach
    half = np.array(window.half) * reach
    low, high = outline[:, :2].min(axis=0), outline[:, :2].max(axis=0)
    seen_low, seen_high = np.maximum(low, middle - half), np.minimum(high, middle + half)
    if (seen_high <= seen_low).any():
        return None
    if (seen_high - seen_low).prod() < 0.5 * (high - low).prod():
        return None
    return np.column_stack([np.clip(outline[:, :2], seen_low, seen_high), outline[:, 2]])


@lru_cache(4096)
def _episode(seed: int, key: int, camera: int, number: int) -> tuple[float, float]:
    rng = np.random.default_rng((seed, key, camera, number, 1))
    return rng.random(), rng.random()


@lru_cache(4096)
def _constant_error(seed: int, key: int, count: int) -> np.ndarray:
    return np.random.default_rng((seed, key, 2)).standard_normal(count)
