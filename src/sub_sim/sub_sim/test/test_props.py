"""The game file's geometry against the meshes the simulator draws, whose frames are NED: x, right, down."""

from pathlib import Path

import numpy as np
import pytest

from sub_description.game import load_game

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


def test_slalom_poles():
    slalom = GAME.props["slalom"]
    size = (slalom["pole_diameter"], slalom["pole_diameter"], slalom["pole_height"])
    middles = sized("slalom_task/slalom/slalom.obj", size, 0.001)
    lateral = sorted(m[1] for m in middles)
    np.testing.assert_allclose(lateral, [-slalom["spacing"], 0.0, slalom["spacing"]], atol=1e-3)


def test_path():
    path = GAME.props["path"]
    assert len(sized("path/path.obj", (path["length"], path["width"], 0.015), 0.002)) == 1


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
