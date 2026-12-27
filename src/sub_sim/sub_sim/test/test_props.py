"""The game file against what the simulator has of it: sizes and places against the meshes that it
draws and feels, and what a new season may leave behind elsewhere in the simulator."""

import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import pytest
from course import DATA, vertices
from pilot import GAME

from sub_acoustics.simulate import SECTIONS
from sub_sim.randomize_locs import nominal_truth
from sub_sim.truth import BOARD_HEIGHT, POOL

TASKS = DATA / "tasks"
GATE, SLALOM = "gate_task/gate/gate", "slalom_task/slalom/slalom"
BINS, TABLE = "bin_task/bin/bin", "octagon_task/table/table_collision"
BOARD, OCTAGON = "torpedoes_task/torpboard_{0}/torpboard_{0}", "octagon_task/octagon/octagon"


@lru_cache
def parts(mesh: str) -> list[np.ndarray]:
    """A mesh's connected parts as points x ahead, y left, z up: the simulator's are x, right, down."""
    points = np.round(vertices(f"tasks/{mesh}.obj") * (1.0, -1.0, -1.0), 5)
    _, same = np.unique(points, axis=0, return_inverse=True)
    parent = np.arange(same.max() + 1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for line in (TASKS / f"{mesh}.obj").read_text().splitlines():
        if line.startswith("f "):
            first, *others = (int(corner.split("/")[0]) - 1 for corner in line.split()[1:])
            for other in others:
                parent[root(same[other])] = root(same[first])
    roots = np.array([root(i) for i in same])
    return [points[roots == r] for r in np.unique(roots)]


def middles(mesh: str, size, tolerance=0.004) -> np.ndarray:
    """Of the parts of that size."""
    boxes = [(part.min(0), part.max(0)) for part in parts(mesh)]
    fit = [(low + high) / 2 for low, high in boxes if np.allclose(high - low, size, atol=tolerance)]
    return np.array(sorted(map(tuple, fit)))


def expected() -> dict[str, tuple]:
    """By what it is: the mesh, the size of the part, and where the game file has the middle of each."""
    props = GAME.props
    path, slalom, table = props["path"], props["slalom"], props["table"]
    keypoints = GAME.gate_keypoints.items()
    panels = [
        np.mean([v for k, v in keypoints if k.startswith(f"{side}_panel")], axis=0)
        for side in ("left", "right")
    ]
    pole = slalom["pole_diameter"], slalom["pole_diameter"], slalom["pole_height"]
    poles = [(0, y * slalom["spacing"], 0) for y in (-1, 0, 1)]
    radius, picture = props["octagon"]["radius"], props["octagon"]["picture"]
    side, height = picture["size"], picture["z"]
    basket, top = table["baskets"], table["height"]
    middle = top + basket["rim"] - basket["depth"] / 2
    baskets = [(x * basket["x"], 0, middle) for x in (-1, 1)]
    return {
        "panels": (GATE, (0.005, 0.311, 0.311), panels),
        "path": ("path/path", (path["length"], path["width"], 0.015), [(0, 0, path["height"])]),
        "poles": (SLALOM, pole, poles),
        "pictures ahead": (
            OCTAGON,
            (0.005, side, side),
            [(-radius, 0, height), (radius, 0, height)],
        ),
        "pictures beside": (
            OCTAGON,
            (side, 0.005, side),
            [(0, -radius, height), (0, radius, height)],
        ),
        "tabletop": (TABLE, (table["size"], table["size"], 0.006), [(0, 0, top)]),
        "baskets": (TABLE, (*basket["size"], basket["depth"]), baskets),
    }


@pytest.mark.parametrize("what", expected())
def test_a_part_is_where_the_game_file_has_it(what):
    mesh, size, places = expected()[what]
    assert middles(mesh, size) == pytest.approx(np.array(sorted(map(tuple, places))), abs=0.01)


def test_the_crates_are_open_where_the_game_file_has_their_rims():
    side = GAME.props["bins"]["opening"]
    boxes = [(part.min(0), part.max(0)) for part in parts(BINS)]
    crates = [(a, b) for a, b in boxes if np.allclose((b - a)[:2], side, atol=0.003)]
    rims = [(*(a + b)[:2] / 2, b[2]) for a, b in crates if b[2] - a[2] > 0.2]
    places = [(*crate.at, crate.rim) for crate in GAME.crates]
    assert np.array(sorted(rims)) == pytest.approx(np.array(sorted(places)), abs=0.005)


@pytest.mark.parametrize("layout", GAME.layouts)
def test_the_boards_openings_are_round_holes_where_the_game_file_has_them(layout):
    size = GAME.props["torpedo_board"]["size"]
    [sheet] = [
        part
        for part in parts(BOARD.format(layout))
        if np.allclose(np.ptp(part, axis=0)[1:], size, atol=0.005)
    ]
    for opening in GAME.openings(layout):
        away = np.hypot(*(sheet[:, 1:] - (0.0, BOARD_HEIGHT) - opening.at).T)
        rim = away[away < opening.diameter / 2 + 0.01]
        assert len(rim) >= 32
        assert rim == pytest.approx(opening.diameter / 2, abs=0.0025)


@pytest.mark.parametrize("prop", [GATE, SLALOM])
def test_what_the_vehicle_passes_between_is_solid(prop):
    """Of a mesh that is not convex the simulator only has the skin, and the frame's thin plates went
    through that and stuck. So each part is a convex body of its own, around what is drawn there."""
    boxes = []
    for body in ET.parse(TASKS / f"{prop}.scn").getroot().iter("static"):
        mesh, origin = body.find("physical/mesh"), body.find("physical/origin")
        assert mesh.get("convex") == "true", body.get("name")
        [points] = parts(mesh.get("filename").removeprefix("tasks/").removesuffix(".obj"))
        x, y, z = map(float, origin.get("xyz").split())
        points = np.add(points, (x, -y, -z))
        boxes.append((points.min(0), points.max(0)))
    drawn = [(part.min(0), part.max(0)) for part in parts(prop)]
    for low, high in boxes:
        inside = [(a, b) for a, b in drawn if (a > low - 0.002).all() and (b < high + 0.002).all()]
        drawn = [(a, b) for a, b in drawn if not any(a is other for other, _ in inside)]
        assert np.min([a for a, _ in inside], axis=0) == pytest.approx(low, abs=0.002)
        assert np.max([b for _, b in inside], axis=0) == pytest.approx(high, abs=0.002)
    assert drawn == []


@pytest.mark.parametrize(
    "prop, mesh, height, below",
    [
        ("gate", GATE, 0.0, -0.35),  # its bar and panels are above the vehicle
        ("slalom_*", SLALOM, 0.0, 1.0),
        ("torpedo_board", BOARD.format("v1"), BOARD_HEIGHT, 1.0),
        ("table", TABLE, GAME.props["table"]["height"], 1.0),
    ],
)
def test_missions_go_around_all_that_the_hull_could_touch(prop, mesh, height, below):
    """Every corner of it is within one of the circles that the game file has for that."""
    circles = GAME.obstacles[prop]
    points = np.concatenate(parts(mesh)) - (0.0, 0.0, height)
    points = points[points[:, 2] < below]
    outside = [np.hypot(points[:, 0], points[:, 1] - left) - radius for left, radius, *_ in circles]
    assert np.min(outside, axis=0).max() < 0.01
    tops = [circle[2] for circle in circles if len(circle) > 2]  # they pass over it
    assert not tops or points[:, 2].max() < tops[0] + 0.005


def test_the_gate_is_open_for_as_wide_as_the_referee_takes_it_to_be():
    legs = [part for part in parts(GATE) if np.ptp(part[:, 2]) > 0.6 and np.ptp(part[:, 1]) > 0.07]
    assert GAME.props["gate"]["half_width"] <= min(np.abs(leg[:, 1]).min() for leg in legs) + 0.001


def test_the_simulators_own_numbers_are_the_seasons():
    assert POOL[2] == pytest.approx(GAME.pool_depth, abs=0.01)
    first, *others = (row.pose for row in nominal_truth("D1").of("slalom"))
    rows = [(0.0, 0.0), *((first.inverse() @ row).xyz[:2] for row in others)]
    assert np.array(rows) == pytest.approx(np.array(GAME.props["slalom"]["rows"]), abs=0.01)
    lowest, highest = GAME.pinger["frequencies"]
    assert all(lowest <= frequency <= highest for frequency, _ in SECTIONS.values())
    post = ET.parse(TASKS / "pinger" / "pinger.scn").find("static/dimensions")
    assert 0.0 <= float(post.get("height")) - GAME.pinger["height"] < 0.1
