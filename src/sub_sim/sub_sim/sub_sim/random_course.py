"""Draws whole courses: the tasks in the handbook's order, each anywhere that a vehicle can fly it."""

import math
import random
import re
from itertools import combinations

import numpy as np

from sub_sim.layout import Area, Course, Spot, path_spots
from sub_sim.truth import POOL

DOCK_Y = 10.25  # [m]
QUARTER = math.pi / 2


def is_random(name: str) -> bool:
    return re.fullmatch(r"R\d+", name) is not None


def draw_course(name: str, rules: dict) -> Course:
    """The name is the seed."""
    rng = random.Random(name)
    count = rng.choice(rules["areas"])
    width = 2 * POOL[0] / count
    starts, areas = {}, {}
    for i in range(count):
        middle = (i + 0.5) * width - POOL[0]
        starts[f"{i + 1}"], areas[f"{i + 1}"] = _draw_area(rng, rules, middle, width / 2)
    ours = rng.choice(list(areas))
    return Course(starts[ours], ours, areas, before_finals=False, measured=False)


def _draw_area(rng: random.Random, rules: dict, middle: float, half: float) -> tuple[Spot, Area]:
    while True:
        side = rng.choice([-1, 1])
        x = middle + rng.uniform(-half, half)
        start = Spot(x, side * DOCK_Y, math.pi if side < 0 else 0.0)
        area = _draw_tasks(rng, rules, start._replace(yaw=-side * QUARTER), middle, half)
        if _has_room(area, rules["room"], middle, half) and _can_be_flown(area, rules):
            return start, area


def _draw_tasks(rng: random.Random, rules: dict, dock: Spot, middle: float, half: float) -> Area:
    def after(spot: Spot, limits: dict) -> Spot:
        there = spot.moved(rng.uniform(*limits["ahead"]), rng.uniform(*limits["left"]))
        return there._replace(yaw=spot.yaw + math.radians(rng.uniform(*limits["turn"])))

    def anywhere() -> Spot:
        x, y = rng.uniform(-half, half), rng.uniform(-POOL[1], POOL[1])
        return Spot(middle + x, y, rng.uniform(-math.pi, math.pi))

    gate = after(dock, rules["gate"])
    slalom = after(gate, rules["slalom"])
    slalom_sets = [(0.0, 0.0)]
    for _ in range(2):
        ahead, left = (rng.uniform(*rules["slalom_set"][way]) for way in ("ahead", "left"))
        slalom_sets.append((slalom_sets[-1][0] + ahead, slalom_sets[-1][1] + left))
    bins = anywhere()
    return Area(
        gate=gate,
        paths=path_spots(gate, slalom, slalom_sets, bins, **rules["path"]),
        slalom=slalom,
        slalom_sets=slalom_sets,
        bin=bins,
        torpedo=anywhere(),
        octagon=anywhere(),
        table_yaw=rng.uniform(-math.pi, math.pi),
    )


def _has_room(area: Area, room: dict[str, float], middle: float, half: float) -> bool:
    assert area.torpedo and area.octagon
    slalom = [area.slalom.moved(*at) for at in area.slalom_sets]
    alone = [
        (area.gate, "gate"),
        (area.bin, "bin"),
        (area.torpedo, "torpedo"),
        (area.octagon, "octagon"),
    ]
    spots = [*alone, *((spot, "slalom") for spot in slalom)]
    in_the_pool = all(
        abs(spot.x - middle) + room[kind] <= half and abs(spot.y) + room[kind] <= POOL[1]
        for spot, kind in spots
    )
    return in_the_pool and all(
        math.dist(one[:2], other[:2]) >= room[kind] + room[other_kind]
        for (one, kind), (other, other_kind) in combinations(spots, 2)
        if (kind, other_kind) != ("slalom", "slalom")
    )


def _can_be_flown(area: Area, rules: dict) -> bool:
    assert area.torpedo and area.octagon
    slalom = [area.slalom.moved(*at) for at in area.slalom_sets]
    aim = area.torpedo.moved(-rules["aim_from"], 0.0)
    ways = [
        (area.gate, slalom[0], [area.bin, area.torpedo, area.octagon]),
        (area.paths[1], area.bin, [area.gate, area.torpedo, area.octagon]),
        (area.bin, aim, [area.gate, *slalom, area.octagon]),
        (area.bin, area.octagon, [area.gate, *slalom, area.torpedo]),
        (aim, area.octagon, [area.gate, *slalom, area.bin]),
    ]
    return (
        _angle(slalom[-1], slalom[-1].facing(area.bin)) <= math.radians(rules["bin_from_slalom"])
        and _angle(area.bin.facing(area.torpedo), area.torpedo)
        <= math.radians(rules["board_from_bin"])
        and all(
            _distance(prop, begin, end) >= rules["way"]
            for begin, end, props in ways
            for prop in props
        )
    )


def _angle(one: Spot, other: Spot) -> float:
    return abs(math.remainder(one.yaw - other.yaw, math.tau))


def _distance(prop: Spot, begin: Spot, end: Spot) -> float:
    """Of a prop's middle from the straight way between two others."""
    p, a, b = (np.array(spot[:2]) for spot in (prop, begin, end))
    along = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
    return float(np.linalg.norm(p - a - along * (b - a)))
