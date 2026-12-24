"""What the vehicle touches, by the shapes that the simulator's physics go by. No ROS here."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory

from sub_description.vehicle import Transform, Vehicle
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.truth import FLIP, LANE_LINE, LANE_LINES, POOL, Truth

TOUCHING = 0.01  # [m] bodies do not go into each other: this near is touching
# [m] At most, between the points that stand for a surface: the frame's plates are 3 mm thin, and must
# not fit between two of them
SPACING = 2 * TOUCHING
# The directions of the 26 planes that a part is shut in between: the axes and what is between them
WAYS = np.array([way for way in product((1, 0, -1), repeat=3) if way > (0, 0, 0)], dtype=float)
WAYS /= np.linalg.norm(WAYS, axis=1)[:, None]
# What missions call a prop, where that is not its kind
NAMES = {"bin": "bins", "torpedo": "torpedo_board"}
NUMBERED = ("path", "slalom")


class Contacts:
    """Call it with base_link's pose in the pool frame, for the names of what the vehicle touches
    there: any course's props, the lane lines, the walls and the floor. Its jaws do not count, nor do
    objects, which those are there to touch."""

    def __init__(self, truth: Truth, vehicle: Vehicle):
        parts = shell(vehicle)
        along = [part @ WAYS.T for part in parts]
        self._parts = [(d.min(axis=0) - TOUCHING, d.max(axis=0) + TOUCHING) for d in along]
        # The outermost points of each part
        ends = [
            part[[*d.argmin(axis=0), *d.argmax(axis=0)]]
            for part, d in zip(parts, along, strict=True)
        ]
        self._ends = np.concatenate(ends)
        self._low, self._high = self._ends.min(axis=0) - TOUCHING, self._ends.max(axis=0) + TOUCHING
        self._reach = np.linalg.norm(self._ends, axis=1).max() + TOUCHING

        two = any(prop.area == "A" for prop in truth.props)
        self._lines = LANE_LINES if two else LANE_LINES[1:]
        # As much of one as the vehicle can reach at once, for x = y = 0
        lying = Transform.from_xyz_rpy((0.0, 0.0, -LANE_LINE / 2), (math.pi / 2, 0.0, 0.0))
        self._line = _moved(lying.M, _cylinder(LANE_LINE / 2, 2 * self._reach))
        self._props: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        count: Counter[tuple[str, str]] = Counter()
        for prop in truth.props:
            if not prop.file or prop.kind == "object":
                continue
            count[prop.area, prop.kind] += 1
            name = NAMES.get(prop.kind, prop.kind)
            if prop.kind in NUMBERED:
                name += f"_{count[prop.area, prop.kind]}"
            if prop.area != truth.area:
                name = f"course {prop.area}'s {name}"
            points = _moved(prop.pose.M, surface(prop.file))
            middle = (points.min(axis=0) + points.max(axis=0)) / 2
            radius = np.linalg.norm(points - middle, axis=1).max()
            self._props.append((name, points, middle, radius))

    def __call__(self, pose: np.ndarray) -> list[str]:
        here = pose[:3, 3]
        found = []
        for name, points, middle, radius in self._props:
            if np.linalg.norm(middle - here) < radius + self._reach and self._touches(pose, points):
                found.append(name)
        for line in self._lines:
            beside = np.array((line, here[1], 0.0))
            away = math.hypot(line - here[0], LANE_LINE / 2 + here[2])
            if away < LANE_LINE / 2 + self._reach and self._touches(pose, self._line + beside):
                found.append("lane line")
        length, width, depth = POOL
        x, y, z = _moved(pose, self._ends).T
        if np.abs(x).max() > length - TOUCHING or np.abs(y).max() > width - TOUCHING:
            found.append("wall")
        if z.min() < TOUCHING - depth:
            found.append("floor")
        return found

    def _touches(self, pose: np.ndarray, points: np.ndarray) -> bool:
        near = (points - pose[:3, 3]) @ pose[:3, :3]
        near = near[((near > self._low) & (near < self._high)).all(axis=1)] @ WAYS.T
        return any(((near > low) & (near < high)).all(1).any() for low, high in self._parts)


def shell(vehicle: Vehicle) -> list[np.ndarray]:
    """Points all over each part of the vehicle that others run into, in base_link, but for the parts
    that move."""
    file = render_robot_scenario(vehicle, cameras=False)
    try:
        robots = {robot.get("name"): robot for robot in ET.parse(file).getroot().iter("robot")}
    finally:
        file.unlink()
    drawings = vehicle.pose("base_link_ned")
    return [
        _moved((drawings @ _pose(part.find("compound_transform"))).M, _shape(part))
        for part in robots[vehicle.name].find("base_link").iter("external_part")
    ]


@lru_cache
def surface(file: str) -> np.ndarray:
    """Points all over what a prop's file has for collisions, in the prop's frame."""
    data = Path(get_package_share_directory("sub_sim")) / "data"
    bodies = [b for b in ET.parse(data / file).getroot() if b.tag in ("static", "dynamic")]
    return np.concatenate([_moved(FLIP, _shape(body, data)) for body in bodies])


def _shape(body: ET.Element, data: Path = Path("/")) -> np.ndarray:
    """Points all over a body that is a mesh or a cylinder, in its own frame."""
    if body.get("type") == "model":
        body = body.find("physical")
        points = _mesh(data / body.find("mesh").get("filename"))
    elif body.get("type") == "cylinder":
        size = body.find("dimensions")
        points = _cylinder(float(size.get("radius")), float(size.get("height")))
    else:
        raise ValueError(
            f"{body.get('name')}: nobody can tell when a {body.get('type')} is touched"
        )
    return _moved(_pose(body.find("origin")).M, points)


def _cylinder(radius: float, height: float) -> np.ndarray:
    turns = np.arange(0.0, math.tau, min(SPACING / radius, math.pi / 4))
    ups = np.linspace(-height / 2, height / 2, 2 + int(height / SPACING))
    return np.array([(radius * math.cos(a), radius * math.sin(a), z) for a in turns for z in ups])


def _mesh(path: Path) -> np.ndarray:
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        kind, *values = line.split() or [""]
        if kind == "v":
            vertices.append([float(v) for v in values[:3]])
        elif kind == "f":
            corners = [int(v.split("/")[0]) - 1 for v in values]
            faces += [(corners[0], *side) for side in pairwise(corners[1:])]
    triangles, small = np.array(vertices)[np.array(faces, dtype=int).reshape(-1, 3)], []
    while len(triangles):
        sides = np.linalg.norm(triangles - np.roll(triangles, -1, axis=1), axis=2)
        large = sides.max(axis=1) > SPACING
        small.append(triangles[~large].reshape(-1, 3))
        # Halved across their longest sides, each from a to b
        rows, first = np.arange(large.sum()), sides[large].argmax(axis=1)
        a, b, c = (triangles[large][rows, (first + i) % 3] for i in range(3))
        middle = (a + b) / 2
        triangles = np.concatenate([np.stack(t, axis=1) for t in ((a, middle, c), (middle, b, c))])
    points = np.concatenate([np.empty((0, 3)), *small])
    # One for each cube of 1 cm, by a number that no other has
    cubes = np.floor(points / 0.01).astype(int) @ (1, 10_000, 100_000_000)
    return points[np.unique(cubes, return_index=True)[1]]


def _pose(element: ET.Element) -> Transform:
    return Transform.from_xyz_rpy(
        *(tuple(map(float, element.get(key).split())) for key in ("xyz", "rpy"))
    )


def _moved(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ pose[:3, :3].T + pose[:3, 3]
