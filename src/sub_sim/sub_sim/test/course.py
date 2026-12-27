"""Scenarios as sim_launch.py renders them, and what the simulator makes of them."""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from pilot import VEHICLE

from sub_sim.conditions import Conditions
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.randomize_locs import randomize_scenario_locations, truth_file
from sub_sim.truth import Placed, Truth

DATA = Path(__file__).parents[1] / "data"
FULL = ["A1", "C2", "D1", "semi_A", "M1", "M2", "M3", "M4"]  # with a torpedo board and an octagon
# One dock for each way that the props are placed
PLACES = [*FULL, "practice_B1", "practice_B2"]


def render(course="D1", seed=0, conditions="ideal", robot=None, **options) -> tuple[Path, Truth]:
    """The scenario and its truth. Without a `robot` it includes none that exists."""
    limits = Conditions.load(conditions)
    drawn = {"errors": limits.draw(f"{course} {seed}"), "conditions": conditions}
    scenario = randomize_scenario_locations(
        **limits.props.jitter,
        **{**drawn, **options},
        seed=seed,
        course=course,
        robot_name=VEHICLE.name,
        render_robot=robot or (lambda **_: "robot.scn"),
    )
    return scenario, Truth.load(truth_file(scenario))


def with_robot(**pose) -> str:
    return render_robot_scenario(VEHICLE, **pose, cameras=False).as_posix()


def includes(scenario: Path) -> list[tuple[str, dict[str, str]]]:
    """Each file that it includes, and with which arguments."""
    return [
        (include.get("file"), {arg.get("name"): arg.get("value") for arg in include.iter("arg")})
        for include in ET.parse(scenario).getroot().iter("include")
    ]


@lru_cache
def vertices(mesh: str) -> np.ndarray:
    lines = (DATA / mesh).read_text().splitlines()
    return np.array([line.split()[1:4] for line in lines if line.startswith("v ")], dtype=float)


@dataclass
class Solid:
    """Something of a prop, or that has to be free around it."""

    prop: Placed
    outline: np.ndarray  # x, y in the simulator's world, as seen from above
    low: np.ndarray  # x, y, z of its box there
    high: np.ndarray

    @classmethod
    def of(cls, prop: Placed, points: np.ndarray) -> "Solid":
        """`points` are in the prop's own frame: x, right, down."""
        c, s = math.cos(prop.yaw), math.sin(prop.yaw)
        points = points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + (prop.x, prop.y, prop.z)
        outline = cv2.convexHull(points[:, :2].astype(np.float32))
        return cls(prop, outline, points.min(axis=0), points.max(axis=0))

    def meets(self, other: "Solid") -> bool:
        if (self.low > other.high).any() or (other.low > self.high).any():
            return False
        return cv2.intersectConvexConvex(self.outline, other.outline)[0] > 1e-4


@lru_cache
def bodies(file: str) -> list[ET.Element]:
    return list(ET.parse(DATA / file).getroot().iter("static"))


def solids(prop: Placed) -> list[Solid]:
    found = []
    for body in bodies(prop.file):
        if (mesh := body.find("physical/mesh")) is not None:
            if mesh.get("filename") == "empty.obj":
                continue
            origin = [float(v) for v in body.find("physical/origin").get("xyz").split()]
            points = vertices(mesh.get("filename")) + origin
        else:  # a post, which stands on its origin
            radius, height = (float(body.find("dimensions").get(k)) for k in ("radius", "height"))
            points = np.array(
                [
                    (x, y, z)
                    for x in (-radius, radius)
                    for y in (-radius, radius)
                    for z in (-height, 0)
                ]
            )
        found.append(Solid.of(prop, points))
    return found
