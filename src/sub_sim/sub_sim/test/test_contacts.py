"""What the vehicle touches, against places where one can work it out."""

import shutil
from pathlib import Path

import numpy as np
import pytest

import sub_sim.contacts
import sub_sim.randomize_locs
from sub_description.game import load_game
from sub_description.vehicle import load_vehicle
from sub_sim.contacts import Contacts, shell, surface
from sub_sim.randomize_locs import nominal_truth
from sub_sim.truth import POOL, at

PACKAGE = Path(__file__).parents[1]
GAME = load_game()
VEHICLE = load_vehicle("marlin_v3")
SIDE = 0.334  # [m] from base_link to the outside of the frame's side plates,
NOSE = 0.487  # to their front ends
BELOW = 0.18  # and to their lower edges


@pytest.fixture(autouse=True)
def in_the_source_tree(monkeypatch):
    for module in (sub_sim.randomize_locs, sub_sim.contacts):
        monkeypatch.setattr(module, "get_package_share_directory", lambda _: PACKAGE)
    surface.cache_clear()


@pytest.fixture
def m2():
    """A course with the pingers' posts."""
    truth = nominal_truth("M2")
    return truth.named(GAME), Contacts(truth, VEHICLE), truth


def test_the_shell_is_the_frame_and_the_tube_on_it():
    points = np.concatenate(shell(VEHICLE))
    assert points.min(axis=0) == pytest.approx((-0.46, -SIDE, -BELOW), abs=0.01)
    assert points.max(axis=0) == pytest.approx((NOSE, SIDE, 0.38), abs=0.01)


def test_beside_a_pole(m2):
    """The red one of the second row, of 1.7 cm radius."""
    props, touching, _ = m2
    row, pole = props["slalom_2"], GAME.props["slalom"]["pole_diameter"] / 2
    assert touching((row @ at(0.0, SIDE + pole + 0.03)).M) == []
    assert touching((row @ at(0.0, SIDE + pole + 0.005)).M) == ["slalom_2"]
    # In front of the nose, and with the pole's foot over the tube but under nothing
    assert touching((row @ at(-NOSE - pole - 0.03, SIDE)).M) == []
    assert touching((row @ at(-NOSE - pole - 0.005, SIDE)).M) == ["slalom_2"]


def test_a_neighbours_props_count_too(m2):
    _, touching, truth = m2
    neighbour = next(p for p in truth.props if p.kind == "slalom" and p.area == "C1")
    assert touching((neighbour.pose @ at(0.0, SIDE)).M) == ["course C1's slalom_1"]


def test_what_goes_in_between_the_plates_is_not_touched(m2):
    """From below the frame is open: a crate's rim or a basket may stand in it."""
    props, touching, _ = m2
    post = props["torpedo_board"]  # its sheet from below, 0.6 m square: does not fit
    over = post @ at(0.0, 0.0, 0.3 + BELOW - 0.05)
    assert touching(over.M) == ["torpedo_board"]
    crate = props["bin_SURVEY_2"]  # the highest: 0.335 m square
    assert touching((crate @ at(0.0, 0.0, BELOW - 0.05)).M) == []
    assert touching((crate @ at(0.2, 0.0, BELOW - 0.05)).M) == ["bins"]


def test_the_board_the_table_a_picture_and_a_pingers_post(m2):
    props, touching, truth = m2
    assert touching((props["torpedo_board"] @ at(-NOSE - 0.03, 0.0)).M) == []
    assert touching((props["torpedo_board"] @ at(-NOSE - 0.005, 0.0)).M) == ["torpedo_board"]
    baskets = props["table"] @ at(0.0, 0.0, GAME.props["table"]["baskets"]["rim"])
    assert touching((baskets @ at(0.0, 0.0, BELOW + 0.03)).M) == []
    assert touching((baskets @ at(0.0, 0.0, BELOW + 0.005)).M) == ["table"]
    picture = props["image_SURVEY_1"]  # x is the way it is looked at from inside
    assert touching((picture @ at(-NOSE - 0.005, SIDE)).M) == ["octagon"]
    assert touching((picture @ at(-NOSE - 0.005, 0.0)).M) == []  # it hangs between the plates
    [post, _] = truth.pinger_poses().values()
    assert "pinger" in touching((post @ at(0.0, SIDE + 0.045, 0.5)).M)
    assert "pinger" not in touching((post @ at(0.0, SIDE + 0.07, 0.5)).M)


def test_the_walls_and_the_floor(m2):
    _, touching, _ = m2
    length, width, depth = POOL
    assert touching(at(length - NOSE - 0.03, 0.0, -1.0).M) == []
    assert touching(at(length - NOSE - 0.005, 0.0, -1.0).M) == ["wall"]
    assert touching(at(0.0, width - SIDE - 0.005, -1.0).M) == ["wall"]
    assert touching(at(0.0, 0.0, BELOW - depth + 0.005).M) == ["floor"]


def test_a_shape_that_nobody_can_tell_is_said_at_the_start(tmp_path, monkeypatch):
    shutil.copytree(PACKAGE / "data" / "tasks" / "pinger", tmp_path / "data" / "tasks" / "pinger")
    file = tmp_path / "data" / "tasks" / "pinger" / "pinger.scn"
    file.write_text(file.read_text().replace('type="cylinder"', 'type="torus"'))
    monkeypatch.setattr(sub_sim.contacts, "get_package_share_directory", lambda _: tmp_path)
    with pytest.raises(ValueError, match="pinger: nobody can tell when a torus is touched"):
        surface("tasks/pinger/pinger.scn")
