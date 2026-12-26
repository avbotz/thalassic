import re
from pathlib import Path

import pytest
import yaml

from sub_description.game import DEFAULT_GAME, Game

PACKAGE = Path(__file__).parents[1]
GAMES = sorted((PACKAGE / "games").glob("*.yaml"))


@pytest.fixture(params=GAMES, ids=lambda p: p.stem)
def path(request) -> Path:
    return request.param


@pytest.fixture
def game(path) -> Game:
    return Game.from_file(path)


def test_every_opening_belongs_to_one_role_and_size(game):
    for layout in game.layouts:
        openings = {(o.role, o.size) for o in game.openings(layout)}
        assert openings == {(role, size) for role in game.roles for size in ("large", "small")}


def test_openings_and_pictures_are_on_the_sheet(game):
    half = game.props["torpedo_board"]["size"] / 2
    for layout in game.layouts:
        for opening in game.openings(layout):
            assert opening.diameter < opening.ring
            assert max(map(abs, opening.at)) + opening.ring / 2 < half
        for picture in game.pictures(layout).values():
            for at, size in zip(picture.at, picture.size, strict=True):
                assert abs(at) + size / 2 < half


def test_art_stays_on_its_square(game):
    assert set(game.art) == {"gate", "bins", "octagon"}
    for pictures in game.art.values():
        for right, up, width, height in pictures.values():
            assert abs(right) + width / 2 < 0.5 and abs(up) + height / 2 < 0.5


def test_each_role_has_two_bins(game):
    for role in game.roles.values():
        assert sum(crate.art == role.bin for crate in game.crates) == 2


def test_prop_names_are_unique_and_name_both_roles(game):
    names = game.prop_names()
    assert len(set(names)) == len(names)
    for role in game.roles:
        assert {f"opening_{role}_large", f"bin_{role}_2", f"basket_{role}"} <= set(names)


def test_obstacles_are_where_the_props_are(game):
    legs = {round(y, 3) for _, y, _ in game.gate_keypoints.values() if abs(y) > 1.0}
    gate = {place[0] for place in game.obstacles["gate"]}
    assert max(gate) == pytest.approx(max(legs), abs=0.01) and max(gate) == -min(gate)
    spacing = game.props["slalom"]["spacing"]
    assert [place[0] for place in game.obstacles["slalom_*"]] == [spacing, 0.0, -spacing]


def test_the_measures_are_worked_out_of_the_props():
    game = Game.from_file(PACKAGE / "games" / "robosub_2026.yaml")
    slalom, table = game.props["slalom"], game.props["table"]
    sizes = game.sizes
    assert sizes["gate_lane"] == pytest.approx(1.475 / 2, abs=1e-3)
    assert sizes["slalom_half_gap"] == pytest.approx(slalom["spacing"] / 2)
    assert [sizes["slalom_3_x"], sizes["slalom_3_y"]] == slalom["rows"][2]
    # In every layout the vehicle aims at one of these, with 2.4 cm to spare at the smaller one
    for layout in game.layouts:
        upper = {o.size: o.at for o in game.openings(layout) if o.at[1] > 0.0}
        assert set(upper) == {"large", "small"}
        for size, at in upper.items():
            hole = [sizes[f"hole_{size}_y"], sizes[f"hole_{size}_z"]]
            assert hole == pytest.approx(at, abs=0.01), f"{layout} {size}"
    # Between a basket's inner edge and the middle of the table is where the objects are
    assert 0.0 < sizes["basket_edge"] < sizes["basket_x"] < table["size"]
    assert sizes["basket_x"] - sizes["basket_edge"] < sizes["basket_half_width"]
    assert sizes["octagon_radius"] == game.props["octagon"]["radius"]


def test_the_missions_own_tests_fly_by_this_season():
    """Launched, a mission gets these from the game. Its tests have what stands in the C++."""
    game = Game.from_file(PACKAGE / "games" / f"{DEFAULT_GAME}.yaml")
    mission = PACKAGE.parent / "sub_mission" / "sub_mission"
    header = mission / "include" / "sub_mission" / "parameters.hpp"
    fixture = mission / "test" / "fixture.hpp"

    def words(name: str, file: Path) -> list[str]:
        [block] = re.findall(rf"{name} = {{(.*?)}};", file.read_text(), re.DOTALL)
        return re.findall(r'"(.*?)"', block)

    def number(name: str) -> float:
        [value] = re.findall(rf"double {name} = ([-\d.]+);", header.read_text())
        return float(value)

    sizes = [f"{name} {size}" for name, size in game.sizes.items()]
    assert words("sizes", header) == sizes, f"{header} has another season's"
    assert number("run_time") == game.limits["run_time"], f"{header} has another season's"
    assert number("floor") == pytest.approx(0.4 - game.pool_depth), f"{header} has another pool's"
    obstacles = [
        " ".join(map(str, (prop, *place)))
        for prop, places in game.obstacles.items()
        for place in places
    ]
    assert words("OBSTACLES", fixture) == obstacles, f"{fixture} has another season's"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda g: g.pop("roles"), "missing key 'roles'"),
        (lambda g: g["roles"]["SEARCH"].update(bin="fire"), "shared by two roles"),
        (
            lambda g: g["props"]["torpedo_board"]["layouts"]["v1"]["openings"].pop("fire"),
            "v1's openings",
        ),
        (lambda g: g["props"]["bins"]["crates"][0].update(art="pill"), "no role's bin"),
        (lambda g: g["props"]["bins"]["crates"][0].pop("rim"), "rim"),
        (lambda g: g["props"]["table"].update(basket_order=["warning"]), "basket_order"),
        (lambda g: g["art"]["bins"].update(flood=[0, 0, 1, 1]), "bins's flood"),
        (lambda g: g["obstacles"].update(reef=[[0.0, 1.0]]), "no such prop"),
        (lambda g: g["obstacles"].update(table=[[0.0]]), "left, radius, top"),
        (lambda g: g["props"]["octagon"].pop("radius"), "missing key 'radius'"),
        (lambda g: g["props"]["slalom"].update(spacing=float("nan")), "slalom_half_gap"),
    ],
)
def test_a_mistake_is_named(tmp_path, change, message):
    data = yaml.safe_load(GAMES[0].read_text())
    change(data)
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=message):
        game = Game.from_file(path)
        assert game.crates
