"""The game file's geometry against the meshes the simulator draws, whose frames are NED: x, right,
down."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from sub_description.game import load_game
from sub_description.vehicle import load_vehicle
from sub_sim.truth import BOARD_HEIGHT

TASKS = Path(__file__).parents[1] / "data" / "tasks"
GAME = load_game()


def parts(mesh: str) -> list[np.ndarray]:
    """The mesh's connected parts, as vertices in x, left, up."""
    vertices, faces = [], []
    for line in (TASKS / mesh).read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(v) for v in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(corner.split("/")[0]) - 1 for corner in line.split()[1:]])
    points = np.round(np.array(vertices) * (1.0, -1.0, -1.0), 5)
    _, same = np.unique(points, axis=0, return_inverse=True)
    parent = np.arange(same.max() + 1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for face in faces:
        for corner in face[1:]:
            parent[root(same[corner])] = root(same[face[0]])
    roots = np.array([root(i) for i in same])
    return [points[roots == r] for r in np.unique(roots)]


def boxes(mesh: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each part's size and middle."""
    return [(np.ptp(p, axis=0), (p.min(0) + p.max(0)) / 2) for p in parts(mesh)]


def sized(mesh: str, size, tolerance=0.01) -> list[np.ndarray]:
    return [m for s, m in boxes(mesh) if np.allclose(s, size, atol=tolerance)]


def test_gate_panels_and_legs():
    keypoints = GAME.gate_keypoints
    panels = sorted(sized("gate_task/gate/gate.obj", (0.005, 0.311, 0.311)), key=lambda m: -m[1])
    for side, middle in zip(("left", "right"), panels, strict=True):
        corners = [v for k, v in keypoints.items() if k.startswith(f"{side}_panel")]
        np.testing.assert_allclose(np.mean(corners, axis=0)[1:], middle[1:], atol=0.003)
    legs = [m for s, m in boxes("gate_task/gate/gate.obj") if s[2] > 0.6 and s[1] > 0.07]
    inner = min(abs(m[1]) for m in legs) - 0.0375
    assert GAME.props["gate"]["half_width"] <= inner


@pytest.mark.parametrize("mesh", ["gate.obj", "gate_swapped.obj"])
def test_the_gates_panels_are_blank_from_behind(mesh):
    """As the real ones: what is learned from the simulator must not count on pictures there."""
    lines = [line.split() for line in (TASKS / "gate_task/gate" / mesh).read_text().splitlines()]
    points, textures, normals = (
        np.array([line[1:] for line in lines if line and line[0] == kind], dtype=float)
        for kind in ("v", "vt", "vn")
    )
    behind, in_front = [], []
    for line in lines:
        if line and line[0] == "f":
            p, t, n = (
                np.array(column, dtype=int) - 1
                for column in zip(*(c.split("/") for c in line[1:]), strict=True)
            )
            if (
                np.ptp(points[p, 1]) > 0.3
                and np.ptp(points[p, 2]) > 0.3
                and abs(points[p, 0]).max() < 0.01
            ):
                (behind if normals[n[0], 0] > 0 else in_front).append(np.ptp(textures[t], axis=0))
    assert len(behind) == len(in_front) == 4  # two triangles for each panel
    assert np.max(behind) == 0.0 and np.min(in_front) > 0.4


def test_slalom_poles():
    slalom = GAME.props["slalom"]
    size = (slalom["pole_diameter"], slalom["pole_diameter"], slalom["pole_height"])
    middles = sized("slalom_task/slalom/slalom.obj", size, 0.001)
    lateral = sorted(m[1] for m in middles)
    np.testing.assert_allclose(lateral, [-slalom["spacing"], 0.0, slalom["spacing"]], atol=1e-3)


@pytest.mark.parametrize("prop", ["gate_task/gate/gate", "slalom_task/slalom/slalom"])
def test_what_the_vehicle_passes_between_is_solid(prop):
    """Of a mesh that is not convex the simulator only has the skin, and the frame's thin plates went
    through that and stuck. So each part is a convex body of its own, where it is drawn."""
    there = []
    for body in ET.parse(TASKS / f"{prop}.scn").getroot().iter("static"):
        mesh, origin = body.find("physical/mesh"), body.find("physical/origin")
        assert mesh.get("convex") == "true", body.get("name")
        [points] = parts(mesh.get("filename").removeprefix("tasks/"))
        x, y, z = map(float, origin.get("xyz").split())
        there.append(np.add(points, (x, -y, -z)))
    around = [(points.min(0), points.max(0)) for points in there]
    drawn = [(points.min(0), points.max(0)) for points in parts(f"{prop}.obj")]
    held = [[] for _ in around]
    for low, high in drawn:
        i = next(
            i
            for i, (least, most) in enumerate(around)
            if (low > least - 0.002).all() and (high < most + 0.002).all()
        )
        held[i].append((low, high))
    for (least, most), of in zip(around, held, strict=True):
        assert np.min([low for low, _ in of], axis=0) == pytest.approx(least, abs=0.002)
        assert np.max([high for _, high in of], axis=0) == pytest.approx(most, abs=0.002)


def test_path():
    path = GAME.props["path"]
    [middle] = sized("path/path.obj", (path["length"], path["width"], 0.015), 0.002)
    assert middle[2] == pytest.approx(path["height"], abs=0.005)


@pytest.mark.parametrize(
    "prop, mesh, origin, below",
    [
        # Its bar and panels are above the vehicle
        ("gate", "gate_task/gate/gate.obj", 0.0, -0.35),
        ("slalom_*", "slalom_task/slalom/slalom.obj", 0.0, 1.0),
        (
            "torpedo_board",
            "torpedoes_task/torpboard_v1/torpboard_v1_collision.obj",
            BOARD_HEIGHT,
            1.0,
        ),
        (
            "table",
            "octagon_task/table/table_collision.obj",
            GAME.props["table"]["height"],
            GAME.obstacles["table"][0][2] + 0.005,
        ),
    ],
)
def test_missions_go_around_all_of_it(prop, mesh, origin, below):
    """Every corner that the hull could touch is within one of the circles the game file has."""
    points = np.concatenate(parts(mesh)) - (0.0, 0.0, origin)
    if prop == "table":
        assert points[:, 2].max() < below  # nor is it higher than what they pass over
    points = points[points[:, 2] < below]
    assert len(points)
    outside = [
        np.hypot(points[:, 0], points[:, 1] - left) - radius
        for left, radius, *_ in GAME.obstacles[prop]
    ]
    assert np.min(outside, axis=0).max() < 0.01


def test_missions_go_around_the_crates():
    [[left, radius, top]] = GAME.obstacles["bin_*"]
    assert (left, top) == (0.0, 0.0)  # from the middle of the crate's rim
    assert radius == pytest.approx(math.hypot(1, 1) * GAME.props["bins"]["opening"] / 2, abs=0.01)


def test_crates():
    side = GAME.props["bins"]["opening"]
    crates = [
        (m, m[2] + s[2] / 2)
        for s, m in boxes("bin_task/bin/bin.obj")
        if np.allclose(s[:2], side, atol=0.003) and s[2] > 0.2
    ]
    assert len(crates) == len(GAME.crates)
    for crate in GAME.crates:
        middle, rim = min(crates, key=lambda c: np.hypot(*(c[0][:2] - crate.at)))
        np.testing.assert_allclose(middle[:2], crate.at, atol=0.005)
        assert rim == pytest.approx(crate.rim, abs=0.003)
        assert crate.picture < crate.rim


@pytest.mark.parametrize("layout", GAME.layouts)
def test_torpedo_openings(layout):
    board = GAME.props["torpedo_board"]
    mesh = f"torpedoes_task/torpboard_{layout}/torpboard_{layout}.obj"
    [sheet] = [
        p for p in parts(mesh) if np.allclose(np.ptp(p, axis=0)[1:], board["size"], atol=0.005)
    ]
    rims = sheet[:, 1:] - (0.0, 0.777)  # from the sheet's middle
    for opening in GAME.openings(layout):
        distance = np.hypot(*(rims - opening.at).T)
        rim = distance[distance < opening.diameter / 2 + 0.01]
        assert len(rim) >= 32  # the rim, on both faces
        np.testing.assert_allclose(rim, opening.diameter / 2, atol=0.0025)


def test_octagon_pictures():
    octagon = GAME.props["octagon"]
    size = octagon["picture"]["size"]
    mesh = "octagon_task/octagon/octagon.obj"
    pictures = sized(mesh, (0.005, size, size)) + sized(mesh, (size, 0.005, size))
    assert len(pictures) == len(octagon["pictures"])
    for middle in pictures:
        assert np.hypot(*middle[:2]) == pytest.approx(octagon["radius"], abs=0.003)
        assert middle[2] == pytest.approx(octagon["picture"]["z"], abs=0.002)


def test_table_and_baskets():
    table = GAME.props["table"]
    mesh = "octagon_task/table/table_collision.obj"
    [top] = sized(mesh, (table["size"], table["size"], 0.006), 0.002)
    assert top[2] == pytest.approx(table["height"], abs=0.004)
    baskets = table["baskets"]
    size = (*baskets["size"], baskets["depth"])
    middles = sized(mesh, size, 0.003)
    assert sorted(m[0] for m in middles) == pytest.approx([-baskets["x"], baskets["x"]], abs=0.003)
    for middle in middles:
        rim = middle[2] + baskets["depth"] / 2 - table["height"]
        assert rim == pytest.approx(baskets["rim"], abs=0.005)


@pytest.mark.parametrize("name, shape", GAME.props["table"]["object_shapes"].items())
def test_objects(name, shape):
    """Their pictures lie on top, and they are little heavier than the water they displace."""
    table = GAME.props["table"]
    size = table["objects"][shape]
    side = size.get("diameter") or size["side"]
    folder = f"octagon_task/{name}"
    for mesh in (f"{folder}/{name}.obj", f"{folder}/{name}_collision.obj"):
        [(extent, middle)] = boxes(mesh)
        np.testing.assert_allclose(extent, (side, side, size["height"]), atol=0.001)
        np.testing.assert_allclose(middle, 0.0, atol=1e-6)
    body = ET.parse(TASKS / folder / f"{name}.scn").find("dynamic")
    assert body.get("name") == name
    assert body.find("sensor/ros_publisher").get("topic") == f"/sim/objects/{name}/odometry"
    [points] = parts(f"{folder}/{name}_collision.obj")
    x, y = points[points[:, 2] > 0][:, :2].T
    order = np.argsort(np.arctan2(y, x))
    x, y = x[order], y[order]
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    in_water = float(body.find("mass").get("value")) - 1000.0 * area * size["height"]
    assert in_water == pytest.approx(0.02, abs=0.001)


def test_sitting_on_the_tables_rail_the_gripper_is_at_the_right_height():
    """Missions grab like that (octagon.xml): the closing jaws have to clear the tabletop, reach half
    way down the lowest object, and pass over all of them while open."""
    vehicle, table = load_vehicle("marlin_v3"), GAME.props["table"]

    def points(mesh: str) -> np.ndarray:
        """x right, y back, z down."""
        text = (vehicle.directory / "meshes" / f"{mesh}_collision.obj").read_text()
        return np.array(
            [line.split()[1:4] for line in text.splitlines() if line[:2] == "v "], float
        )

    sides = ("front", "back", "left", "right")
    frame = max(points(f"frame/frame_{side}/frame_{side}")[:, 2].max() for side in sides)
    rail = max(p[:, 2].max() for p in parts("octagon_task/table/table_collision.obj"))
    base_link = rail - table["height"] + frame  # above the tabletop

    def jaws(angle: float) -> float:
        """How high above it their lowest point is."""
        down = []
        for name, closing in (("left", angle), ("right", -angle)):
            x, _, z = points(f"grabber/{name}/{name}").T
            hinge = vehicle.pose(f"{name}_grabber_link", "base_link_ned").xyz[2]
            down.append((hinge + z * math.cos(closing) - x * math.sin(closing)).max())
        return base_link - max(down)

    heights = [shape["height"] for shape in table["objects"].values()]
    closed = 0.8  # [rad] sim_grabber's closed_position
    lowest = min(jaws(angle) for angle in np.linspace(0.0, closed, 17))
    assert 0.005 < lowest < min(heights) / 2
    assert jaws(0.0) > max(heights) + 0.01


def test_a_pinger_is_at_the_top_of_its_post():
    post = ET.parse(TASKS / "pinger" / "pinger.scn").find("static/dimensions")
    assert 0.0 <= float(post.get("height")) - GAME.pinger["height"] < 0.1


def test_basket_pictures_lie_in_the_baskets():
    baskets = GAME.props["table"]["baskets"]
    top = GAME.props["table"]["height"]
    found = sorted(boxes("octagon_task/table/basket_pictures.obj"), key=lambda box: -box[1][0])
    for side, (extent, middle) in zip((1, -1), found, strict=True):
        assert middle[0] == pytest.approx(side * baskets["x"], abs=0.005)
        assert (extent[:2] < baskets["size"]).all()
        floor = top + baskets["rim"] - baskets["depth"]
        assert floor < middle[2] < floor + 0.015
