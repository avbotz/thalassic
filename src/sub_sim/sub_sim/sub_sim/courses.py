"""The courses before the random draws of the props, in the simulator's world (NED)."""

import math
from collections.abc import Sequence
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory

from sub_sim.layout import Area, Course, Spot, path_spots
from sub_sim.random_course import draw_course, is_random


def load_course(name: str) -> Course:
    data = _load()
    if is_random(name):
        return draw_course(name, data["random"])
    if name not in data["docks"]:
        raise ValueError(f"no course {name!r}: there are {', '.join(data['docks'])}, R0, R1, ...")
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
    return Area(
        gate=gate,
        paths=path_spots(gate, slalom, layout["slalom_sets"], bins),
        slalom=slalom,
        slalom_sets=layout["slalom_sets"],
        bin=bins,
        torpedo=spot("torpedo"),
        octagon=spot("octagon"),
        table_yaw=turned(layout["table"]),
    )
