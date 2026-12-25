"""What sub_vision's networks would find in a camera's image, from the ground truth. No ROS here.

Only the networks are made up: which props are in view is geometry, and what they are off by, miss
and mix up comes from a `Quality`. Most of that does not change from frame to frame, as with a real
network: a corner is off by an amount that wanders over seconds, and a thing is lost, or taken for
another, for up to two seconds at a time.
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
from sub_sim.truth import (
    BOARD_HEIGHT,
    GATE_ROLES,
    Placed,
    Truth,
    at,
    basket_poses,
    board_layout,
    crates_by_name,
    object_height,
    octagon_pictures,
    turned,
)
from sub_vision.detection import CORNERS, KEYPOINTS, Detection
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
FLAT_LIMIT = math.cos(math.radians(70.0))  # the most oblique view a flat thing is found in
PATH_LIMIT = math.cos(math.radians(80.0))
SMALL, SMALL_SLOPE = 20.0, 4.0  # [px] the side of a square as large as what is found half the time
BLUR = 12.0  # [px] of motion that hides two things out of three
EXPOSURE = {"front": 0.010, "down": 0.002}  # [s], as in the vehicle's layout.scn.j2
NEAREST = 0.15  # [m] from the lens
EPISODE = 2.0  # [s] a thing stays lost or mistaken
# Most things that are not there are gone with the frame; one in this many lasts for so long [s],
# which with `good` networks makes about one in ten minutes. However little the networks find of what
# is there, they find these with this chance
GHOSTS_PER_LASTING, GHOST_TIME, GHOST_RECALL = 200, 2.0, 0.9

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
    """How well the networks do. `good` and `poor` are guesses at what networks would do that were
    trained for these props; `measured` is what the released ones did."""

    recall: float  # chance of finding what is in plain view, within RANGES
    lost: float  # chance of losing it for a while
    pixels: float  # sigma of a corner or an edge, half of its variance constant for seconds [px]
    fraction: float  # the same in sizes of the thing, whichever is more
    mistaken: float  # chance of the wrong label up close; five times that at the end of its range
    ghosts: float  # things found that are not there [1/min], per camera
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
    "poor": Quality(0.7, 0.10, 7.0, 0.02, 0.03, 25.0, 0.5, 0.20),
    # The released networks in pictures of the 2026 finals: the column `real` of the table "What the
    # released networks find" in sub_vision/training/README.md. It proves two things. Of the board's
    # openings torp found 28 of 48 from 1.5 to 3 m, 3 of 22 nearer and none of 2 further, and of the
    # board itself 3 of 19. And the bins' pictures, large and from above, were found once in 16.
    # Nothing else was found: none of 7 gates, 26 red poles, 10 paths and 54 pictures from the front.
    # That proves little, as most of those photographs are a sixth as wide as the front camera's, and
    # drawn on: 2 in 100 is a guess. So are RANGES here, which the renders gave, and the other
    # numbers, which are `good`'s. evaluate.py there measures all of it on the first footage of a pool:
    # what it says belongs into a file of one's own like config/conditions/pool.yaml.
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


@dataclass(frozen=True)
class Window:
    """An opening above what lies in a crate or a basket: its middle, half its sides, its height."""

    middle: tuple[float, float]
    half: tuple[float, float]
    height: float


@dataclass(frozen=True)
class Thing:
    """Something a network finds, in the frame of the prop it is on (x ahead, y left, z up)."""

    name: str  # its own among the prop's, for its random numbers
    label: str
    outline: np.ndarray  # (N, 3) points its box goes around
    keypoints: np.ndarray | None = None  # (K, 3) in KEYPOINTS[label]'s order
    normal: tuple[float, float, float] | None = None  # out of the side that shows it
    limit: float = FLAT_LIMIT  # cosine of the most oblique view
    window: Window | None = None
    mistake: bool = False  # it is not one, and only a perfect network knows


# Geometry of flat things: corners in detection.CORNERS' order


def hanging(
    middle: tuple[float, float, float], width: float, height: float, facing: float = -1.0
) -> np.ndarray:
    """Across x, seen looking along x; along -x if it is `facing` ahead."""
    x, y, z = middle
    w, h = -facing * width / 2, height / 2
    return np.array([(x, y + w, z + h), (x, y - w, z + h), (x, y - w, z - h), (x, y + w, z - h)])


def lying(
    middle: tuple[float, float, float], width: float, height: float, up: float = 0.0
) -> np.ndarray:
    """Face up, the way up of the picture being `up` from x [rad]."""
    x, y, z = middle
    c, s = math.cos(up), math.sin(up)
    a, b = height / 2, width / 2  # up and to the left
    corners = ((a, b), (a, -b), (-a, -b), (-a, b))
    return np.array([(x + c * i - s * j, y + s * i + c * j, z) for i, j in corners])


def art_on(square: np.ndarray, art: tuple[float, float, float, float]) -> np.ndarray:
    """The outline of the art on the square it is printed on (Game.art)."""
    x, y, width, height = art
    right, up = square[1] - square[0], square[0] - square[3]
    middle = square.mean(axis=0) + x * right + y * up
    w, h = width / 2 * right, height / 2 * up
    return drawn(np.array([middle - w + h, middle + w + h, middle + w - h, middle - w - h]))


def drawn(corners: np.ndarray) -> np.ndarray:
    """The outline of a picture that reaches the sides of this rectangle: without its corners, as a
    network's box of a turned drop is much smaller than that of the rectangle around the drop."""
    along = np.roll(corners, -1, axis=0) - corners
    return np.concatenate([corners + CUT * along, corners + (1.0 - CUT) * along])


# What there is to find on each kind of prop

FRONT, BEHIND, ABOVE = (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
# How much of a side a picture does not reach at each end: the boxes are then those that training
# takes from the pictures themselves (sub_vision/training/props.py), to 15 %
CUT = 0.35
# The width and height of the art as a share of the object's side, and the baskets' sheets [m], as made
# by scripts/make_octagon_props.py
OBJECT_ART = {
    "nut_bolt": (0.62, 0.62),
    "plug": (0.33, 0.72),
    "pill": (0.62, 0.62),
    "bandage": (0.72, 0.72),
}
SHEET, SHEET_ART = (0.26, 0.178), (0.15, 0.15)


def _on_gate(prop: Placed, game: Game) -> list[Thing]:
    points, names = game.gate_keypoints, KEYPOINTS["gate"]
    corners = np.array([points[name] for name in names])
    # From behind left is right, a network names what it sees, and the panels are blank
    mirror = {"left": "right", "right": "left"}
    seen = ["_".join(mirror.get(word, word) for word in name.split("_")) for name in names]
    behind = np.array([points[name] for name in seen])
    things = [
        Thing("gate", "gate", corners[:4], corners, FRONT),
        Thing("gate behind", "gate", corners[:4], behind, BEHIND),
    ]
    for side, role in zip(("left", "right"), GATE_ROLES[prop.args["visual"]], strict=True):
        panel = np.array([points[f"{side}_panel_{corner}"] for corner in CORNERS])
        for art in game.roles[role].images:
            things.append(Thing(art, art, art_on(panel, game.art["gate"][art]), panel, FRONT))
    # Red and upright: ffc_rs_26 and slalom_redpoles_osu both take these for a slalom's poles
    divider = ((0.0, 0.0, 0.0), (0.0, 0.0, -game.props["gate"]["divider"]))
    legs = [(points[f"upper_{side}"], points[f"lower_{side}"]) for side in ("left", "right")]
    for name, ends in zip(("divider", "left leg", "right leg"), (divider, *legs), strict=True):
        outline = _pole(np.array(ends), game.props["slalom"]["pole_diameter"] / 2)
        things.append(Thing(name, "red_pole", outline, np.array(ends), mistake=True))
    return things


def _on_path(prop: Placed, game: Game) -> list[Thing]:
    path = game.props["path"]
    corners = lying((0.0, 0.0, path["height"]), path["width"], path["length"])
    return [Thing("path", "path", corners, corners, ABOVE, PATH_LIMIT)]


def _on_slalom(prop: Placed, game: Game) -> list[Thing]:
    slalom, things = game.props["slalom"], []
    half = slalom["pole_height"] / 2
    for label, side in (("white_pole", 1), ("red_pole", 0), ("white_pole", -1)):
        ends = np.array([(0.0, side * slalom["spacing"], z) for z in (half, -half)])
        outline = _pole(ends, slalom["pole_diameter"] / 2)
        things.append(Thing(f"{label} {side}", label, outline, ends))
    return things


def _pole(ends: np.ndarray, radius: float) -> np.ndarray:
    turns = np.arange(8) * math.tau / 8
    ring = np.stack([radius * np.cos(turns), radius * np.sin(turns), 0.0 * turns], axis=1)
    return np.concatenate([ring + end for end in ends])


def _on_bins(prop: Placed, game: Game) -> list[Thing]:
    bins, things = game.props["bins"], []
    side = bins["opening"]
    for name, crate in crates_by_name(game).items():
        rim = lying((*crate.at, crate.rim), side, side)
        sheet = lying((*crate.at, crate.picture), bins["image"], bins["image"], crate.up)
        art = art_on(sheet, game.art["bins"][crate.art])
        window = Window(crate.at, (side / 2, side / 2), crate.rim)
        things.append(Thing(f"{name} rim", "crate", rim, rim, ABOVE))
        things.append(Thing(name, crate.art, art, sheet, ABOVE, window=window))
    return things


def _on_board(prop: Placed, game: Game) -> list[Thing]:
    size, layout = game.props["torpedo_board"]["size"], board_layout(prop)
    sheet = hanging((0.0, 0.0, BOARD_HEIGHT), size, size)
    things = [Thing("board", "torpedo_board", sheet, sheet, FRONT)]
    turns = np.arange(16) * math.tau / 16
    ring = np.stack([0.0 * turns, np.cos(turns), np.sin(turns)], axis=1)
    for opening in game.openings(layout):
        middle = (0.0, opening.at[0], opening.at[1] + BOARD_HEIGHT)
        outline = opening.ring / 2 * ring + middle
        things.append(Thing(f"{opening.role} {opening.size}", "opening", outline, normal=FRONT))
    for art, picture in game.pictures(layout).items():
        middle = (0.0, picture.at[0], picture.at[1] + BOARD_HEIGHT)
        things.append(Thing(art, art, drawn(hanging(middle, *picture.size)), normal=FRONT))
    return things


def _on_octagon(prop: Placed, game: Game) -> list[Thing]:
    size, things = game.props["octagon"]["picture"]["size"], []
    for art, pose in octagon_pictures(game).items():
        square = _moved(pose.M, hanging((0.0, 0.0, 0.0), size, size))
        outline = art_on(square, game.art["octagon"][art])
        things.append(Thing(art, art, outline, square, pose.rotate(FRONT)))
    return things


def _on_table(prop: Placed, game: Game) -> list[Thing]:
    table = game.props["table"]
    top = lying((0.0, 0.0, table["height"]), table["size"], table["size"])
    things = [Thing("table", "table", top, top, ABOVE)]
    baskets = table["baskets"]
    half = (baskets["size"][0] / 2, baskets["size"][1] / 2)
    for art, pose in basket_poses(game).items():
        x, y, rim = pose.xyz
        rim += table["height"]
        floor = (x, y, rim - baskets["depth"])
        window = Window((x, y), half, rim)
        outline, sheet = drawn(lying(floor, *SHEET_ART)), lying(floor, *SHEET)
        things.append(Thing(art, art, outline, sheet, ABOVE, window=window))
    return things


def _object(art: str, game: Game) -> Thing:
    """The picture on an object's top, in the frame of its middle."""
    table = game.props["table"]
    shape = table["object_shapes"][art]
    size = table["objects"][shape]
    side = size.get("diameter") or size["side"]
    top = (0.0, 0.0, object_height(game, art) / 2)
    width, height = OBJECT_ART[art]
    printed = drawn(lying(top, width * side, height * side))
    return Thing(art, art, printed, lying(top, side, side), ABOVE)


ON = {
    "gate": _on_gate,
    "path": _on_path,
    "slalom": _on_slalom,
    "bin": _on_bins,
    "torpedo": _on_board,
    "octagon": _on_octagon,
    "table": _on_table,
    "object": lambda prop, game: [_object(prop.name, game)],
}


def _moved(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ pose[:3, :3].T + pose[:3, 3]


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
        self._middles = np.array([_moved(p, t.outline).mean(axis=0) for p, t in self._placed()])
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
        # Things that are not there: what they may look like, and which, where and until when
        self._looks = {
            camera: [thing for thing in self._things if thing.label in labels]
            for camera, labels in self.finds.items()
        }
        self._ghosts: dict[str, list[tuple[Thing, np.ndarray, float]]] = {}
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
        self._middles[i] = _moved(pose.M, self._things[i].outline).mean(axis=0)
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
        for thing, pose, until in self._haunt(camera, optical, t):
            key = zlib.crc32(f"{thing.name} {until}".encode())
            found = self._find(camera, optical, thing, pose, t, 0.0, key, 0.0, GHOST_RECALL)
            if found is not None:
                detections.append(replace(found, score=0.5 + 0.3 * (found.score - 0.5)))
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
        points = (_moved(pose, outline) - optical[:3, 3]) @ optical[:3, :3]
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
        if mistaken < quality.mistaken * (1.0 + 4.0 * away):
            label = self._mistaken.get(label, label)

        keypoints = None
        if thing.keypoints is not None and self.finds[camera.name][thing.label]:
            keypoints = (_moved(pose, thing.keypoints) - optical[:3, 3]) @ optical[:3, :3]
        sigma = max(quality.pixels, quality.fraction * float(size.max()))
        constant = _wander(self.seed, key, t, 4 + (0 if keypoints is None else keypoints.size))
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

    def _haunt(
        self, camera: Camera, optical: np.ndarray, t: float
    ) -> list[tuple[Thing, np.ndarray, float]]:
        """The things that are not there, now: each a real one's looks at a place of its own."""
        ghosts = [ghost for ghost in self._ghosts.get(camera.name, []) if ghost[2] >= t]
        since = min(max(t - self._last.get(camera.name, t), 0.0), 1.0)
        self._last[camera.name] = t
        rng = np.random.default_rng((self.seed, zlib.crc32(camera.name.encode()), round(t * 1000)))
        looks = self._looks[camera.name]
        if looks and rng.random() < self.quality.ghosts / 60.0 * since:
            thing = looks[rng.integers(len(looks))]
            away = rng.uniform(1.5, 6.0) if camera.name == "front" else rng.uniform(0.8, 1.6)
            ray = rng.uniform(-0.4, 0.4, 2) * [camera.width, camera.height] / camera.focal
            place = optical[:3, 3] + optical[:3, :3] @ np.array([*ray, 1.0]) * away
            yaw = math.atan2(optical[1, 2], optical[0, 2]) + rng.uniform(-0.5, 0.5)
            if thing.normal == BEHIND:
                yaw += math.pi
            pose = at(0.0, 0.0, 0.0, yaw).M
            pose[:3, 3] = place - pose[:3, :3] @ thing.outline.mean(axis=0)
            lasts = GHOST_TIME if rng.random() * GHOSTS_PER_LASTING < 1.0 else 0.0
            ghosts.append((replace(thing, window=None), pose, t + lasts))
        self._ghosts[camera.name] = ghosts
        return ghosts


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
def _waves(seed: int, key: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng((seed, key, 2))
    return rng.uniform(6.0, 25.0, (3, count)), rng.uniform(0.0, math.tau, (3, count))


def _wander(seed: int, key: int, t: float, count: int) -> np.ndarray:
    """`count` numbers of unit variance that change over 6 to 25 s, the same for the same time."""
    periods, phases = _waves(seed, key, count)
    return math.sqrt(2.0 / 3.0) * np.sin(math.tau * t / periods + phases).sum(axis=0)
