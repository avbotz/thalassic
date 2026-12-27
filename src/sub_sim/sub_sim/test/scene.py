"""The true course as things that a network has labels for, and as OpenCV projects them into the
vehicle's cameras."""

import math
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
from pilot import GAME, VEHICLE

from sub_description.vehicle import Transform
from sub_sim.truth import at
from sub_vision.detection import KEYPOINTS

SHEET = (0.178, 0.26)  # [m] the picture in a basket, along and across the table
WHOLE_SQUARE = (0.0, 0.0, 1.0, 1.0)


@dataclass(frozen=True)
class Thing:
    """Something that a network has a label for. In `pose` x is the way it is looked at, or if it lies
    face up, along it."""

    label: str
    pose: Transform
    corners: np.ndarray  # around the origin of `pose`, in the order of the label's keypoints
    lies: bool = False
    any_side: bool = False
    box_alone: bool = False  # no network gives keypoints of it
    art: tuple = WHOLE_SQUARE  # of a picture: right, up, width and height on its square, in sides
    window: tuple = ()  # seen through an opening: how far above it, and half its length and width

    @cached_property
    def outline(self) -> np.ndarray:
        """In the pool frame."""
        if self.art == WHOLE_SQUARE:
            return _moved(self.pose, self.corners)
        right, up, width, height = self.art
        across, upwards = self.corners[1] - self.corners[0], self.corners[0] - self.corners[3]
        parts = [(right + a * width, up + b * height) for a in (-0.5, 0.5) for b in (-0.5, 0.5)]
        return _moved(self.pose, np.array([a * across + b * upwards for a, b in parts]))


def _moved(pose: Transform, points: np.ndarray) -> np.ndarray:
    return points @ pose.M[:3, :3].T + pose.xyz


def hanging(width: float, height: float) -> np.ndarray:
    w, h = width / 2, height / 2
    return np.array([(0, w, h), (0, -w, h), (0, -w, -h), (0, w, -h)])


def lying(length: float, width: float) -> np.ndarray:
    a, b = length / 2, width / 2
    return np.array([(a, b, 0), (a, -b, 0), (-a, -b, 0), (-a, b, 0)])


def scene(truth) -> list[Thing]:
    """All that there is on the run's own course."""
    places = truth.named(GAME)
    things = [*_gate(truth, places["gate"]), *_slalom(places), *_board(truth, places)]
    path, square = GAME.props["path"], GAME.props["octagon"]["picture"]["size"]
    flat = lying(path["length"], path["width"])
    things += [Thing("path", places[f"path_{i}"], flat, lies=True) for i in (1, 2)]
    for role in GAME.roles.values():
        things += _bins(role, places)
        for i, art in enumerate(role.images):
            pose = places[f"image_{role.name}_{i + 1}"]
            things.append(Thing(art, pose, hanging(square, square), art=GAME.art["octagon"][art]))
        things += _on_the_table(role, places)
    side = GAME.props["table"]["size"]
    return [*things, Thing("table", places["table"], lying(side, side), lies=True)]


def _gate(truth, gate: Transform) -> list[Thing]:
    corners = np.array([GAME.gate_keypoints[name] for name in KEYPOINTS["gate"]])
    things = [Thing("gate", gate, corners)]
    for role, panel in zip(truth.gate[1].values(), (corners[4:8], corners[8:]), strict=True):
        middle = panel.mean(axis=0)
        for art in GAME.roles[role].images:
            pose = gate @ at(*middle)
            things.append(Thing(art, pose, panel - middle, art=GAME.art["gate"][art]))
    return things


def _slalom(places) -> list[Thing]:
    slalom = GAME.props["slalom"]
    ends = np.array([(0, 0, slalom["pole_height"] / 2), (0, 0, -slalom["pole_height"] / 2)])
    return [
        Thing(label, places[f"slalom_{i}"] @ at(0.0, y * slalom["spacing"]), ends, any_side=True)
        for i in (1, 2, 3)
        for y, label in ((-1, "white_pole"), (0, "red_pole"), (1, "white_pole"))
    ]


def _board(truth, places) -> list[Thing]:
    board, sheet = GAME.props["torpedo_board"], places["torpedo_board"]
    turns = np.linspace(0.0, math.tau, 40, endpoint=False)
    ring = np.column_stack([0.0 * turns, np.cos(turns), np.sin(turns)])
    return [
        Thing("torpedo_board", sheet, hanging(board["size"], board["size"])),
        *(
            Thing(art, sheet @ at(0.0, *picture.at), hanging(*picture.size), box_alone=True)
            for art, picture in GAME.pictures(truth.layout).items()
        ),
        *(
            Thing("opening", places[f"opening_{role}_{size}"], ring * across / 2, box_alone=True)
            for role in GAME.roles
            for size, across in board["rings"].items()
        ),
    ]


def _bins(role, places) -> list[Thing]:
    side, things = GAME.props["bins"]["opening"], []
    square = lying(side, side)
    for i, crate in enumerate(crate for crate in GAME.crates if crate.art == role.bin):
        rim, depth = places[f"bin_{role.name}_{i + 1}"], crate.rim - crate.picture
        picture = rim @ at(0.0, 0.0, -depth, crate.up)
        window, art = (depth, side / 2, side / 2), GAME.art["bins"][role.bin]
        things.append(Thing("crate", rim, square, lies=True))
        things.append(Thing(role.bin, picture, square, lies=True, art=art, window=window))
    return things


def _on_the_table(role, places) -> list[Thing]:
    table = GAME.props["table"]
    (length, width), depth = table["baskets"]["size"], table["baskets"]["depth"]
    floor = places[f"basket_{role.name}"] @ at(0.0, 0.0, -depth)
    window = depth, length / 2, width / 2
    things = [Thing(role.basket, floor, lying(*SHEET), lies=True, window=window)]
    for i, art in enumerate(role.objects):
        size = table["objects"][table["object_shapes"][art]]
        side = size.get("diameter") or size["side"]
        things.append(
            Thing(art, places[f"object_{role.name}_{i + 1}"], lying(side, side), lies=True)
        )
    return things


class Look:
    """What a camera has of a thing from where the vehicle is."""

    def __init__(self, camera: str, vehicle: Transform, thing: Thing):
        self.thing, self.label = thing, thing.label
        self._spec = VEHICLE.devices[f"{camera}_camera"].camera
        self._lens = vehicle @ VEHICLE.pose(f"{camera}_camera_optical")
        self._to_lens = self._lens.inverse().M
        self._from_thing = (thing.pose.inverse() @ self._lens).xyz

    def project(self, points: np.ndarray) -> np.ndarray:
        width, height = self._spec.width, self._spec.height
        focal = width / 2 / math.tan(math.radians(self._spec.horizontal_fov / 2))
        matrix = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
        turn, _ = cv2.Rodrigues(self._to_lens[:3, :3])
        return cv2.projectPoints(points, turn, self._to_lens[:3, 3], matrix, None)[0][:, 0]

    @cached_property
    def box(self) -> np.ndarray:
        pixels = self.project(self.thing.outline)
        return np.concatenate([pixels.min(axis=0), pixels.max(axis=0)])

    @cached_property
    def angle(self) -> float:
        """Between the line of sight and what is square to the thing [deg]; over 90 from behind."""
        x, y, z = self._from_thing
        return math.degrees(math.acos((z if self.thing.lies else -x) / math.hypot(x, y, z)))

    @cached_property
    def hidden(self) -> float:
        """How much of a picture the sides of its crate or basket are in front of."""
        if not self.thing.window:
            return 0.0
        (x, y, z), (above, *half) = self._from_thing, self.thing.window
        if z <= above:
            return 1.0
        a, b = self.thing.corners[0, :2]
        spots = np.stack(np.meshgrid(np.linspace(-a, a, 9), np.linspace(-b, b, 9)), axis=-1)
        crossings = spots + (np.array([x, y]) - spots) * above / z
        return 1.0 - (np.abs(crossings) < half).all(axis=-1).mean()

    @property
    def is_plain(self) -> bool:
        """Nobody would miss it."""
        far, oblique = self._limits(8.0, 4.5), self._oblique > 65
        if self._depths.min() < 0.25 or self._away > far or oblique or self.hidden > 0.3:
            return False
        return self.box[:2].min() > 2 and (self.box[2:] < self._size - 2).all()

    @property
    def is_nowhere(self) -> bool:
        """Nobody could see it."""
        far, oblique = self._limits(12.5, 8.5), self._oblique > 81
        if self._depths.max() < 0.0 or self._away > far or oblique or self.hidden > 0.7:
            return True
        beside = (self.box[2:] < 0).any() or (self.box[:2] > self._size).any()
        return beside and self._depths.min() > 0.25

    def _limits(self, gate: float, others: float) -> float:
        return gate if self.label == "gate" else others

    @cached_property
    def _oblique(self) -> float:
        if self.label == "gate":  # which is found from behind as well
            return min(self.angle, 180 - self.angle)
        return 0.0 if self.thing.any_side else self.angle

    @cached_property
    def _depths(self) -> np.ndarray:
        return self.thing.outline @ self._to_lens[2, :3] + self._to_lens[2, 3]

    @cached_property
    def _away(self) -> float:
        return math.dist(self._lens.xyz, self.thing.outline.mean(axis=0))

    @property
    def _size(self) -> np.ndarray:
        return np.array([self._spec.width, self._spec.height])

    def is_shown_by(self, detection) -> bool:
        """A box is smaller than a picture's frame, as nothing is drawn into the corners."""
        size, off = self.box[2:] - self.box[:2], detection.box - self.box
        if self.label in GAME.role_of:
            middle = np.abs(off[:2] + off[2:]) / 2
            inside = (off[:2] > -3).all() and (off[2:] < 3).all()
            return inside and (middle < 3 + 0.1 * size).all()
        return np.abs(off).max() < 3 + 0.02 * size.max()

    def corners_off(self, detection) -> float:
        """How far its keypoints are from where they should be, at most [px]. A corner that is not in
        the image is at its edge, with a score that says so."""
        if self.thing.box_alone:
            return 0.0 if detection.keypoints is None else math.inf
        corners = self.thing.corners
        if self.label == "gate" and self.angle > 90:  # a network names what it sees: left is right
            corners = corners[[1, 0, 3, 2, 9, 8, 11, 10, 5, 4, 7, 6]]
        true = self.project(_moved(self.thing.pose, corners))
        at_edge = np.clip(true, 0.0, self._size)
        expected = np.column_stack([at_edge, np.where((at_edge == true).all(axis=1), 0.9, 0.05)])
        # The two ends of a path look the same
        turns = (0, 2) if self.label == "path" else (0,)
        found = [np.roll(detection.keypoints, turn, axis=0) for turn in turns]
        return min(np.abs(each - expected).max() for each in found)
