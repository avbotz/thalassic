"""The courses before the random draws, in the simulator's world (NED)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import yaml
from ament_index_python.packages import get_package_share_directory


class Spot(NamedTuple):
    x: float  # [m]
    y: float
    yaw: float = 0.0  # [rad], clockwise, seen from above

    def moved(self, ahead: float, left: float) -> Spot:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Spot(self.x + c * ahead + s * left, self.y + s * ahead - c * left, self.yaw)

    def facing(self, other: Spot) -> Spot:
        return self._replace(yaw=math.atan2(other.y - self.y, other.x - self.x))


@dataclass(frozen=True)
class Area:
    gate: Spot
    paths: Sequence[Spot]
    slalom: Spot
    slalom_sets: Sequence[tuple[float, float]]  # [m] ahead and to the left of `slalom`
    bin: Spot
    torpedo: Spot | None = None
    octagon: Spot | None = None
    table_yaw: float = 0.0

    def __post_init__(self):
        if (self.torpedo is None) != (self.octagon is None):
            raise ValueError("an area has both a torpedo board and an octagon, or neither")


@dataclass(frozen=True)
class Course:
    start: Spot  # base_link_ned's, whose x is to the vehicle's right
    area: str
    areas: dict[str, Area]
    before_finals: bool
    measured: bool


def course_names() -> list[str]:
    return list(_load()["docks"])


def load_course(name: str) -> Course:
    data = _load()
    dock, measured = data["docks"][name], data["measured"].get(name)
    start = Spot(dock["x"], dock["y"], math.pi if dock["y"] < 0 else 0.0)
    before_finals = dock["area"] not in data["finals"]
    in_the_pool = data["before_finals" if before_finals else "finals"]
    areas = {area: _drawn(data["areas"][area], data["slalom_sets"]) for area in in_the_pool}
    if measured:
        areas[dock["area"]] = _measured(measured, start)
    return Course(start, dock["area"], areas, before_finals, measured is not None)


def _load() -> dict:
    path = Path(get_package_share_directory("sub_sim")) / "config" / "courses.yaml"
    return yaml.safe_load(path.read_text())


def _drawn(area: dict, slalom_sets: Sequence[tuple[float, float]]) -> Area:
    spots = {kind: Spot(**spot) for kind, spot in area.items() if kind != "paths"}
    paths = [Spot(**path) for path in area["paths"]]
    return Area(paths=paths, slalom_sets=slalom_sets, table_yaw=0.0, **spots)


def _measured(layout: dict, start: Spot) -> Area:
    vehicle = start._replace(yaw=start.yaw - math.pi / 2)

    def turned(degrees: float) -> float:
        return vehicle.yaw - math.radians(degrees)

    def spot(kind: str) -> Spot:
        ahead, left, degrees = layout[kind]
        return vehicle.moved(ahead, left)._replace(yaw=turned(degrees))

    gate, slalom, bins = spot("gate"), spot("slalom"), spot("bin")
    past_the_slalom = slalom.moved(*layout["slalom_sets"][-1]).moved(1.0, 0.0)
    return Area(
        gate=gate,
        paths=[gate.facing(slalom).moved(1.8, 0.0), past_the_slalom.facing(bins)],
        slalom=slalom,
        slalom_sets=layout["slalom_sets"],
        bin=bins,
        torpedo=spot("torpedo"),
        octagon=spot("octagon"),
        table_yaw=turned(layout["table"]),
    )
