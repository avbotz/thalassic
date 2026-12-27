"""What sub_vision's networks would find in a camera's image, from the ground truth. No ROS here.

Which props are in view is geometry; what the networks are off by, miss and mix up comes from a
`Quality`. Half of the variance of a corner's error is constant for a thing for the whole run, and the
other half is new in each frame. A thing is lost or mistaken for up to two seconds.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache

import numpy as np

from sub_description.game import Game, Role
from sub_description.vehicle import Transform, Vehicle
from sub_sim.truth import Truth, at, turned
from sub_sim.visible_things import BEHIND, ON, Thing, Window, transform_points
from sub_vision.detection import KEYPOINTS, Detection
from sub_vision.models import Spec

# How far away the released networks still found a thing in renders of clear water [m], front camera
RANGES = {
    "gate": 12.0,
    "red_pole": 8.0,
    "white_pole": 8.0,
    "torpedo_board": 8.0,
    "opening": 8.0,
    "path": 5.0,
}
PICTURE_RANGE = 7.0  # and everything else
SMALL, SMALL_SLOPE = 20.0, 4.0  # [px] the side of a square as large as what is found half the time
BLUR = 12.0  # [px] of motion that hides two things out of three
EXPOSURE = {"front": 0.010, "down": 0.002}  # [s], as in the vehicle's layout.scn.j2
NEAREST = 0.15  # [m] from the lens
EPISODE = 2.0  # [s] a thing stays lost or mistaken

# What the down camera finds. The front one finds everything but the crates' rims
DOWN = {"path", "table", "crate", "fire", "blood", "nut_bolt", "plug", "pill", "bandage"}
DOWN |= {"warning", "helmet"}
FINDS = {"front": frozenset(KEYPOINTS) - {"crate"}, "down": frozenset(DOWN)}
# Those that come with keypoints from the released networks and sub_vision's marker.py
WITH_KEYPOINTS = frozenset(("gate", "path"))


# How far away [m] a thing is found with which chance, nearest first: beyond the last not at all
Recalls = Sequence[tuple[float, float]]


@dataclass(frozen=True)
class Quality:
    """How well the networks do. `good` is a guess at what networks would do that were trained for
    these props; `measured` is what the released ones did."""

    recall: float  # chance of finding what is in plain view, within RANGES
    lost: float  # chance of losing it for a while
    pixels: float  # sigma of a corner or an edge, half of its variance constant for the run [px]
    fraction: float  # the same in sizes of the thing, whichever is more
    mistaken: float  # chance of the wrong label up close; five times that at the end of its range
    ghosts: float  # things found for one frame that are not there [1/min], per camera
    clarity: float  # of the water: how much of RANGES it leaves
    latency: float  # [s] from the image to its detections
    # What is known better than by `recall` and RANGES, by camera and label
    front: Mapping[str, Recalls] = field(default_factory=dict)
    down: Mapping[str, Recalls] = field(default_factory=dict)

    def __post_init__(self):
        chances = [("recall", self.recall), ("lost", self.lost), ("mistaken", self.mistaken)]
        for camera, known in (("front", self.front), ("down", self.down)):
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


QUALITIES = {
    "perfect": Quality(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "good": Quality(0.9, 0.03, 4.0, 0.01, 0.01, 8.0, 1.0, 0.08),
    # The released networks in photographs of the 2026 finals (pose/README.md in remora, column
    # `real`): openings and the board as below, the bins' pictures once in 16, and nothing else of 97.
    # As most of those are small and drawn on, 0.02 is a guess, and the other numbers are `good`'s.
    # Footage of a pool will tell: evaluate.py there, then a file like config/conditions/pool.yaml.
    "measured": Quality(
        *(0.02, 0.03, 4.0, 0.01, 0.01, 8.0, 1.0, 0.08),
        front={"opening": ((1.5, 0.14), (3.2, 0.58)), "torpedo_board": ((8.0, 0.16),)},
        down={"fire": ((2.0, 0.06),), "blood": ((2.0, 0.06),)},
    ),
}


@dataclass(frozen=True)
class Camera:
    """One without lens distortion, as the simulator's."""

    name: str  # front or down
    width: int
    height: int
    focal: float  # [px]
    pose: Transform  # of its optical frame, in base_link

    @classmethod
    def of(cls, vehicle: Vehicle, name: str) -> Camera:
        spec = vehicle.devices[f"{name}_camera"].camera
        focal = spec.width / 2 / math.tan(math.radians(spec.horizontal_fov) / 2)
        return cls(name, spec.width, spec.height, focal, vehicle.pose(f"{name}_camera_optical"))

    def off_by(self, x: float, y: float, z: float, focal: float) -> Camera:
        """What takes the pictures, if this is what the vehicle takes it for: turned about its own
        axes [deg], and its focal length another by a share."""
        return replace(self, focal=self.focal * (1.0 + focal), pose=self.pose @ turned(x, y, z))

    @cached_property
    def matrix(self) -> np.ndarray:
        x, y = self.width / 2, self.height / 2
        return np.array([[self.focal, 0.0, x], [0.0, self.focal, y], [0.0, 0.0, 1.0]])


def _pictures(role: Role) -> tuple[str, ...]:
    return (*role.images, role.bin, role.openings["small"], *role.objects, role.basket)


class SimulatedDetector:
    """`detect` gives one camera's detections. Objects are where `move` last put them, everything
    else where the truth has it. The same seed, poses and times give the same detections.

    `finds` is what the networks look for in each camera's images, and whether they give its
    keypoints (its box always)."""

    def __init__(
        self,
        truth: Truth,
        game: Game,
        quality: Quality,
        seed: int = 0,
        finds: Mapping[str, Mapping[str, bool]] | None = None,
    ):
        self.quality, self.seed = quality, seed
        self.finds = finds_everything() if finds is None else finds
        # What each picture is taken for: the other role's in its place
        ours, theirs = (_pictures(role) for role in game.roles.values())
        self._mistaken = dict(zip((*ours, *theirs), (*theirs, *ours), strict=True))
        self._mistaken |= {"red_pole": "white_pole", "white_pole": "red_pole"}

        self._things: list[Thing] = []
        self._keys: list[int] = []
        self._objects: dict[str, int] = {}
        poses = []
        for i, prop in enumerate(truth.props):
            for thing in ON[prop.kind](prop, game) if prop.kind in ON else ():
                if thing.mistake and not quality.mistaken:
                    continue
                if prop.kind == "object":
                    self._objects[prop.name] = len(self._things)
                self._things.append(thing)
                self._keys.append(zlib.crc32(f"{i} {thing.name}".encode()))
                poses.append(prop.pose.M)
        self._poses = np.array(poses)
        self._middles = np.array(
            [transform_points(p, t.outline).mean(axis=0) for p, t in self._placed()]
        )
        self._normals = np.array(
            [p[:3, :3] @ (t.normal or (0.0, 0.0, 0.0)) for p, t in self._placed()]
        )
        self._limits = np.array([t.limit if t.normal else -1.0 for t in self._things])
        # By camera, each thing's: up to how far away it is found with which chance
        self._recalls = {
            camera: [self._recall(known.get(t.label), t.label) for t in self._things]
            for camera, known in (("front", quality.front), ("down", quality.down))
        }
        self._ranges = {
            camera: np.array([recalls[-1][0] for recalls in of_things])
            for camera, of_things in self._recalls.items()
        }
        # Things that are not there: what they may look like, and when each camera last looked
        self._looks = {
            camera: [thing for thing in self._things if thing.label in labels]
            for camera, labels in self.finds.items()
        }
        self._last: dict[str, float] = {}

    def _placed(self):
        return zip(self._poses, self._things, strict=True)

    def _recall(self, known: Recalls | None, label: str) -> Recalls:
        away = self.quality.clarity * RANGES.get(label, PICTURE_RANGE)
        return known or ((away, self.quality.recall),)

    def move(self, name: str, pose: Transform) -> None:
        """An object, by its middle, in the pool frame."""
        i = self._objects[name]
        self._poses[i] = pose.M
        self._middles[i] = transform_points(pose.M, self._things[i].outline).mean(axis=0)
        self._normals[i] = pose.M[:3, :3] @ self._things[i].normal

    def detect(
        self, camera: Camera, vehicle: Transform, t: float, turning: float = 0.0
    ) -> list[Detection]:
        """`vehicle` is base_link in the pool frame at time `t` [s], `turning` its rate [rad/s]."""
        optical = (vehicle @ camera.pose).M
        blur = turning * camera.focal * EXPOSURE[camera.name]
        detections = []
        to = self._middles - optical[:3, 3]
        distance = np.linalg.norm(to, axis=1)
        facing = -(to * self._normals).sum(axis=1) > self._limits * distance
        ahead = to @ optical[:3, 2] > NEAREST
        ranges, recalls = self._ranges[camera.name], self._recalls[camera.name]
        for i in np.flatnonzero(facing & ahead & (distance < ranges)):
            thing = self._things[i]
            if thing.label not in self.finds[camera.name]:
                continue
            away, key = distance[i] / ranges[i], self._keys[i]
            recall = next(chance for limit, chance in recalls[i] if distance[i] < limit)
            found = self._find(camera, optical, thing, self._poses[i], t, blur, key, away, recall)
            if found is not None:
                detections.append(found)
        if (found := self._false_detection(camera, optical, t)) is not None:
            detections.append(found)
        return detections

    def _find(
        self,
        camera: Camera,
        optical: np.ndarray,
        thing: Thing,
        pose: np.ndarray,
        t: float,
        blur: float,
        key: int,
        away: float,
        recall: float,
    ) -> Detection | None:
        """`away` is the distance as a part of the range."""
        quality = self.quality
        outline = thing.outline
        if thing.window is not None:
            outline = _through(thing.window, outline, pose, optical[:3, 3])
            if outline is None:
                return None
        points = (transform_points(pose, outline) - optical[:3, 3]) @ optical[:3, :3]
        if points[:, 2].min() < NEAREST:
            return None
        middle = np.array([camera.width, camera.height]) / 2
        limits = np.array([camera.width, camera.height, camera.width, camera.height], dtype=float)
        pixels = camera.focal * points[:, :2] / points[:, 2:] + middle
        box = np.concatenate([pixels.min(axis=0), pixels.max(axis=0)])
        size = np.maximum(box[2:] - box[:2], 1e-6)
        inside = np.clip(box, 0.0, limits)
        seen = np.maximum(inside[2:] - inside[:2], 0.0)
        area = float(seen.prod())
        if area < (0.35 if thing.label == "gate" else 0.5) * size.prod():
            return None

        camera_key = zlib.crc32(camera.name.encode())
        rng = np.random.default_rng((self.seed, key, camera_key, round(t * 1000)))
        lost, mistaken = _episode(self.seed, key, camera_key, int(t // EPISODE))
        clear = recall
        if quality.pixels:
            clear /= 1.0 + math.exp((SMALL - math.sqrt(area)) / SMALL_SLOPE)
            clear *= math.exp(-((blur / BLUR) ** 2))
        if lost < quality.lost or rng.random() >= clear:
            return None
        label = thing.label
        other = self._mistaken.get(label, label)
        # Only for one that this camera's networks know
        if mistaken < quality.mistaken * (1.0 + 4.0 * away) and other in self.finds[camera.name]:
            label = other

        keypoints = None
        if thing.keypoints is not None and self.finds[camera.name][thing.label]:
            keypoints = (transform_points(pose, thing.keypoints) - optical[:3, 3]) @ optical[:3, :3]
        sigma = max(quality.pixels, quality.fraction * float(size.max()))
        constant = _constant_error(self.seed, key, 4 + (0 if keypoints is None else keypoints.size))
        noise = (constant + rng.standard_normal(len(constant))) * sigma / math.sqrt(2.0)
        # A thin thing's edges are off by a part of its width, and one the image cuts is the image's
        edges = noise[:4] / sigma if sigma else noise[:4]
        edges = edges * np.minimum(sigma, 0.2 * np.tile(size, 2))
        box = np.where(inside == box, np.clip(box + edges, 0.0, limits), inside)
        if keypoints is not None:
            keypoints = self._keypoints(thing, keypoints, noise[4:].reshape(-1, 3), camera)
        score = float(np.clip(0.55 + 0.4 * clear + 0.03 * rng.standard_normal(), 0.5, 0.99))
        return Detection(label, score, box, keypoints)

    @staticmethod
    def _keypoints(
        thing: Thing, points: np.ndarray, noise: np.ndarray, camera: Camera
    ) -> np.ndarray:
        """Rows of x, y, score. Those out of the image are at its edge, with a low score."""
        ahead = points[:, 2] > NEAREST
        size = np.array([camera.width, camera.height], dtype=float)
        pixels = camera.focal * points[:, :2] / np.where(ahead, points[:, 2], 1.0)[:, None]
        pixels = pixels + size / 2 + noise[:, :2]
        if thing.label == "path" and pixels[:2, 1].mean() > pixels[2:, 1].mean():
            pixels = np.roll(pixels, 2, axis=0)  # the end higher in the image comes first
        inside = ahead & (pixels > 0.0).all(axis=1) & (pixels < size).all(axis=1)
        at_edge = np.clip(pixels, 0.0, size)
        if thing.label == "path" and ahead.all():
            # Its long sides end where the image does, as sub_vision's marker.corners has them
            for side in ((1, 2), (3, 0)):
                if (part := _part_within(pixels[list(side)], size)) is not None:
                    at_edge[list(side)] = part
        return np.column_stack([at_edge, np.where(inside, 0.9, 0.05)])

    def _false_detection(self, camera: Camera, optical: np.ndarray, t: float) -> Detection | None:
        """At the rate of `ghosts`, a random thing at a random place in view; else none."""
        since = min(max(t - self._last.get(camera.name, t), 0.0), 1.0)
        self._last[camera.name] = t
        rng = np.random.default_rng((self.seed, zlib.crc32(camera.name.encode()), round(t * 1000)))
        looks = self._looks[camera.name]
        if not looks or rng.random() >= self.quality.ghosts / 60.0 * since:
            return None
        thing = replace(looks[rng.integers(len(looks))], window=None)
        away = rng.uniform(1.5, 6.0) if camera.name == "front" else rng.uniform(0.8, 1.6)
        ray = rng.uniform(-0.4, 0.4, 2) * [camera.width, camera.height] / camera.focal
        place = optical[:3, 3] + optical[:3, :3] @ np.array([*ray, 1.0]) * away
        yaw = math.atan2(optical[1, 2], optical[0, 2]) + rng.uniform(-0.5, 0.5)
        if thing.normal == BEHIND:
            yaw += math.pi
        pose = at(0.0, 0.0, 0.0, yaw).M
        pose[:3, 3] = place - pose[:3, :3] @ thing.outline.mean(axis=0)
        key = zlib.crc32(f"{thing.name} {t}".encode())
        found = self._find(camera, optical, thing, pose, t, blur=0.0, key=key, away=0.0, recall=1.0)
        return None if found is None else replace(found, score=0.5 + 0.3 * (found.score - 0.5))


def _part_within(line: np.ndarray, size: np.ndarray) -> np.ndarray | None:
    """The ends of the part of a line, given by its ends, that is in an image of this size."""
    start, along = line[0], line[1] - line[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        edges = np.sort([-start / along, (size - start) / along], axis=0)
    # Along an edge it never crosses that is 0 / 0
    first, last = np.nanmax([0.0, *edges[0]]), np.nanmin([1.0, *edges[1]])
    return start + np.outer((first, last), along) if first < last else None


def finds_nothing() -> dict[str, dict[str, bool]]:
    return {camera: {} for camera in FINDS}


def finds_everything(keypoints: bool = False) -> dict[str, dict[str, bool]]:
    """Networks that know every prop, with the keypoints of the released ones or of `keypoints`
    all."""
    return {
        camera: {label: keypoints or label in WITH_KEYPOINTS for label in labels}
        for camera, labels in FINDS.items()
    }


def finds_configured(networks: Iterable[Spec]) -> dict[str, dict[str, bool]]:
    """What the networks of sub_vision's models.yaml find."""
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
    """What a camera sees of a picture that lies below a window; None if less than half."""
    camera = pose[:3, :3].T @ (camera - pose[:3, 3])
    floor = outline[0, 2]
    if camera[2] < window.height + 0.05:
        return None
    # A point of the floor is seen through the window's plane nearer to the camera by this much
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
    """What decides for a while whether a thing is lost, and whether it is mistaken."""
    rng = np.random.default_rng((seed, key, camera, number, 1))
    return rng.random(), rng.random()


@lru_cache(4096)
def _constant_error(seed: int, key: int, count: int) -> np.ndarray:
    """The part of a thing's errors that stays for the whole run, of unit variance."""
    return np.random.default_rng((seed, key, 2)).standard_normal(count)
