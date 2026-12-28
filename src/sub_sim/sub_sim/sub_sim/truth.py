"""The file is in the simulator's world (NED): x along the pool, y right, z down. The code is in the
pool frame, y left and z up from the surface.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory

from sub_description.game import Crate, Game
from sub_description.vehicle import Transform

# [m] inside of pools/woollett: half the length, half the width, the depth
POOL = (24.95, 11.37, 2.146)
# By a part of the body's name
POOL_PARTS = {"side": "wall", "bottom": "floor", "trim": "floor", "separator": "lane line"}

# [m] The board's middle, its origin in the game file, above its mesh's
BOARD_HEIGHT = 0.777

# Left and right, by the gate's mesh
GATE_ROLES = {"gate.obj": ("SURVEY", "SEARCH"), "gate_swapped.obj": ("SEARCH", "SURVEY")}

PINGER_TASKS = ("torpedo_board", "octagon")

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # y right, z down to y left, z up, or back


def from_ned(pose: Transform) -> Transform:
    return Transform(FLIP @ pose.M @ FLIP)


def at(x: float, y: float, z: float = 0.0, yaw: float = 0.0) -> Transform:
    return Transform.from_xyz_rpy((x, y, z), (0.0, 0.0, yaw))


def turned(x: float, y: float, z: float) -> Transform:
    """[deg] about the frame's own axes."""
    return Transform.from_xyz_rpy((0.0, 0.0, 0.0), tuple(map(math.radians, (x, y, z))))


@dataclass(frozen=True)
class Placed:
    """In the simulator's world (NED) [m, rad]."""

    kind: str
    area: str
    file: str  # empty: not drawn
    x: float
    y: float
    z: float
    yaw: float
    args: dict[str, str | float]

    @property
    def name(self) -> str:
        return Path(self.file).stem

    @property
    def pose(self) -> Transform:
        ned = Transform.from_xyz_rpy((self.x, self.y, self.z), (0.0, 0.0, self.yaw))
        return from_ned(ned)


@dataclass(frozen=True)
class Errors:
    """Angles in [deg]."""

    # The vehicle at the release, in the simulator's world [m], clockwise: Truth.start includes it
    start_x: float = 0.0
    start_y: float = 0.0
    start_turn: float = 0.0
    bearing: float = 0.0  # counter-clockwise, of what the crew types in
    # Against the course map, in the same frame and units
    path_1_x: float = 0.0
    path_1_y: float = 0.0
    path_1_turn: float = 0.0
    path_2_x: float = 0.0
    path_2_y: float = 0.0
    path_2_turn: float = 0.0
    slalom_x: float = 0.0
    slalom_y: float = 0.0
    slalom_turn: float = 0.0
    octagon_x: float = 0.0
    octagon_y: float = 0.0
    octagon_turn: float = 0.0
    gyro_scale: float = 0.0  # share of every turn
    gyro_drift: float = 0.0  # counter-clockwise, in a minute
    dvl_scale: float = 0.0  # share of the velocity
    dvl_turn: float = 0.0  # its mount, clockwise
    dvl_gaps: float = 0.0  # [1/min] without bottom lock
    dvl_gap: float = 0.0  # [s]
    # Against the description: about the optical axes, a share of the focal length, [s] to the stamp
    front_x: float = 0.0
    front_y: float = 0.0
    front_z: float = 0.0
    front_focal: float = 0.0
    front_late: float = 0.0
    down_x: float = 0.0
    down_y: float = 0.0
    down_z: float = 0.0
    down_focal: float = 0.0
    down_late: float = 0.0
    # The tubes against the description, each shot against its tube
    tubes_left: float = 0.0
    tubes_up: float = 0.0
    shot_0_left: float = 0.0
    shot_0_up: float = 0.0
    shot_1_left: float = 0.0
    shot_1_up: float = 0.0


EXACT = Errors()


@dataclass(frozen=True)
class Truth:
    game: str
    seed: int | None
    course: str
    area: str
    coin_flip: str
    pinger: str
    random_pinger: bool
    start: dict[str, float]  # base_link_ned's x, y, z, yaw, and the `turn` the coin flip put in yaw
    props: list[Placed]
    conditions: str = "ideal"
    errors: Errors = EXACT

    @classmethod
    def load(cls, path: Path | str) -> Truth:
        data = json.loads(Path(path).read_text())
        data["props"] = [Placed(**p) for p in data["props"]]
        data["errors"] = Errors(**data["errors"])
        return cls(**data)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    def of(self, kind: str) -> list[Placed]:
        return [p for p in self.props if p.kind == kind and p.area == self.area]

    @cached_property
    def start_frame(self) -> Transform:
        """At the surface, facing away from the dock's wall whatever the coin flip."""
        # base_link_ned's y points back
        heading = math.pi / 2 - (self.start["yaw"] - self.start["turn"])
        return at(self.start["x"], -self.start["y"], 0.0, heading)

    @cached_property
    def gate(self) -> tuple[Transform, dict[str, str]]:
        """x is the way through from the start, and the roles' sides are as seen from there."""
        [gate] = self.of("gate")
        pose, (left, right) = gate.pose, GATE_ROLES[gate.args["visual"]]
        if (self.start_frame.inverse() @ pose).M[0, 0] < 0:
            pose, left, right = pose @ at(0.0, 0.0, yaw=math.pi), right, left
        return pose, {"left": left, "right": right}

    @cached_property
    def start_heading(self) -> float:
        """[rad] of the gate from the vehicle's nose at the release, counter-clockwise."""
        nose = self.start_frame @ at(0.0, 0.0, yaw=-self.start["turn"])
        x, y, _ = (nose.inverse() @ self.gate[0]).xyz
        return math.atan2(y, x)

    @property
    def told_heading(self) -> float:
        return self.start_heading + math.radians(self.errors.bearing)

    @cached_property
    def layout(self) -> str | None:
        return next((board_layout(board) for board in self.of("torpedo")), None)

    def named(self, game: Game) -> dict[str, Transform]:
        """By the names missions use, objects where they started."""
        props = {"gate": self.gate[0]}
        for i, path in enumerate(self.of("path")):
            props[f"path_{i + 1}"] = path.pose @ at(0.0, 0.0, game.props["path"]["height"])
        for i, row in enumerate(self.of("slalom")):
            props[f"slalom_{i + 1}"] = row.pose
        [bins] = self.of("bin")
        for name, crate in crates_by_name(game).items():
            props[name] = bins.pose @ at(*crate.at, crate.rim)
        for board in self.of("torpedo"):
            props["torpedo_board"] = board.pose @ at(0.0, 0.0, BOARD_HEIGHT)
            for opening in game.openings(board_layout(board)):
                name = f"opening_{opening.role}_{opening.size}"
                props[name] = props["torpedo_board"] @ at(0.0, *opening.at)
        for octagon, table in zip(self.of("octagon"), self.of("table"), strict=True):
            props["octagon"] = octagon.pose
            props["table"] = table.pose @ at(0.0, 0.0, game.props["table"]["height"])
            pictures, baskets = octagon_pictures(game), basket_poses(game)
            objects = {p.name: p.pose for p in self.of("object")}
            for role in game.roles.values():
                for i, art in enumerate(role.images):
                    props[f"image_{role.name}_{i + 1}"] = octagon.pose @ pictures[art]
                props[f"basket_{role.name}"] = props["table"] @ baskets[role.basket]
                for i, art in enumerate(role.objects):
                    top = at(0.0, 0.0, object_height(game, art) / 2)
                    props[f"object_{role.name}_{i + 1}"] = objects[art] @ top
        return props


def bodies(truth: Truth) -> dict[str, str]:
    """By the simulator's body names, without the objects, which are there to be touched."""
    data = Path(get_package_share_directory("sub_sim")) / "data"
    found, props, named = {}, Counter(), Counter()
    for prop in truth.props:
        if not prop.file or prop.kind == "object":
            continue
        props[prop.area, prop.kind] += 1
        name = {"bin": "bins", "torpedo": "torpedo_board"}.get(prop.kind, prop.kind)
        if prop.kind in ("path", "slalom"):
            name += f"_{props[prop.area, prop.kind]}"
        if prop.area != truth.area:
            name = f"course {prop.area}'s {name}"
        for body in ET.parse(data / prop.file).getroot().iter("static"):
            # The simulator numbers bodies of the same name, in the scenario's order
            before = named[body.get("name")]
            named[body.get("name")] += 1
            found[body.get("name") + (str(before) if before else "")] = name
    for file in sorted((data / "pools" / "woollett").glob("*.scn")):
        for body in ET.parse(file).getroot().iter("static"):
            [part] = [part for key, part in POOL_PARTS.items() if key in body.get("name")]
            found[body.get("name")] = part
    return found


def crates_by_name(game: Game) -> dict[str, Crate]:
    return {
        f"bin_{role.name}_{i + 1}": crate
        for role in game.roles.values()
        for i, crate in enumerate(crate for crate in game.crates if crate.art == role.bin)
    }


def board_layout(board: Placed) -> str:
    return board.name.removeprefix("torpboard_")


def octagon_pictures(game: Game) -> dict[str, Transform]:
    """Middles in the octagon's frame, x the way they are looked at from inside."""
    octagon = game.props["octagon"]
    names = octagon["pictures"]
    out = at(octagon["radius"], 0.0, octagon["picture"]["z"])
    return {art: at(0, 0, yaw=i * math.tau / len(names)) @ out for i, art in enumerate(names)}


def basket_poses(game: Game) -> dict[str, Transform]:
    table = game.props["table"]
    x, rim = table["baskets"]["x"], table["baskets"]["rim"]
    return {
        art: at(side * x, 0.0, rim)
        for art, side in zip(table["basket_order"], (1, -1), strict=True)
    }


def object_height(game: Game, art: str) -> float:
    table = game.props["table"]
    return table["objects"][table["object_shapes"][art]]["height"]
