"""What is off in a run: as much as config/conditions says, the same again for the same run, and
nothing that nobody asked for."""

import math
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from pilot import VEHICLE

from sub_sim.conditions import Conditions, pretended
from sub_sim.simulated_detector import QUALITIES
from sub_sim.truth import EXACT

FILE = Path(__file__).parents[1] / "config" / "conditions" / "pool.yaml"
POOL = yaml.safe_load(FILE.read_text())
PROPS, CAMERAS, TORPEDOES = POOL["props"], POOL["cameras"], POOL["torpedoes"]
TURN = math.degrees(PROPS["DYAW"])
LIMITS = {
    "start_(x|y)": POOL["start"]["position"],
    "start_turn": POOL["start"]["turn"],
    "bearing": POOL["bearing"],
    "(path_1|path_2|slalom|octagon)_(x|y)": PROPS["DX"],
    "(path_1|path_2|slalom|octagon)_turn": TURN,
    "gyro_scale": POOL["gyro"]["scale"],
    "gyro_drift": POOL["gyro"]["drift"],
    "dvl_scale": POOL["dvl"]["scale"],
    "dvl_turn": POOL["dvl"]["turn"],
    "(front|down)_(x|y|z)": CAMERAS["turn"],
    "(front|down)_focal": CAMERAS["focal"],
    "(front|down)_late": CAMERAS["late"],
    "tubes_(left|up)": TORPEDOES["turn"],
    r"shot_\d_(left|up)": TORPEDOES["scatter"],
}


def test_errors_are_drawn_within_their_limits():
    pool = Conditions.load("pool")
    runs = [asdict(pool.draw(f"M1 {seed}")) for seed in range(300)]
    for name in runs[0]:
        drawn = np.array([run[name] for run in runs])
        if name in ("dvl_gaps", "dvl_gap"):  # sim_dvl_remapper draws when they come
            assert set(drawn) == {POOL["dvl"][name.removeprefix("dvl_")]}
            continue
        [limit] = [limit for pattern, limit in LIMITS.items() if re.fullmatch(pattern, name)]
        least = 0.0 if name.endswith("late") else -limit  # a stamp is never too early
        assert least <= drawn.min() < least + 0.03 * limit, name
        assert 0.97 * limit < drawn.max() <= limit, name
        assert drawn.mean() == pytest.approx((least + limit) / 2, abs=0.12 * limit), name


def test_a_run_stays_the_same_but_for_what_is_changed():
    pool = Conditions.load("pool")
    once = pool.draw("D1 7")
    assert once == pool.draw("D1 7")
    values = {name: value for name, value in asdict(once).items() if not name.startswith("dvl_gap")}
    assert len(set(values.values())) == len(values)
    for other in ("D1 8", "A1 7"):
        assert not set(values.values()) & set(asdict(pool.draw(other)).values()), other
    calm = replace(pool, gyro=replace(pool.gyro, drift=0.0))
    assert calm.draw("D1 7") == replace(once, gyro_drift=0.0)


def test_ideal_conditions_are_exact_and_dark_ones_a_pool_with_nothing_to_go_by():
    ideal, pool, dark = map(Conditions.load, ("ideal", "pool", "dark"))
    assert {ideal.draw(f"D1 {seed}") for seed in range(20)} == {EXACT}
    assert not any(dark.networks.labels().values())
    same = replace(dark, name="pool", networks=pool.networks, course_map="auto", left_role="told")
    assert same == pool


@pytest.fixture
def own(tmp_path):
    def write(text: str) -> str:
        (tmp_path / "ours.yaml").write_text(text)
        return str(tmp_path / "ours.yaml")

    return write


def test_a_team_writes_down_only_what_it_measured(own):
    """A whole number will do, though a node's parameter takes none for a number with a point."""
    ours = Conditions.load(
        own("{like: pool, dvl: {gaps: 2}, networks: {recall: 0.1, front: {gate: [[8.0, 0.6]]}}}")
    )
    pool = Conditions.load("pool")
    networks = replace(ours.networks, quality=pool.networks.quality)
    dvl = replace(ours.dvl, gaps=pool.dvl.gaps)
    assert replace(ours, name="pool", dvl=dvl, networks=networks) == pool
    errors = ours.draw("D1 1")
    assert (ours.name, errors.dvl_gaps) == ("ours", 2.0)
    assert {type(error) for error in asdict(errors).values()} == {float}
    known, measured = ours.networks.quality, pool.networks.quality
    assert known.front == {**measured.front, "gate": [[8.0, 0.6]]}
    assert replace(known, front=measured.front, recall=measured.recall) == measured


@pytest.mark.parametrize(
    "text, says",
    [
        ("like: pool\ngyro: {drifts: 1.0}", "drifts"),
        ("like: pool\ngyro: {drift: -1.0}", "gyro: drift must be a number from 0 on, not -1.0"),
        ("like: pool\ncourse_map: D1", "course_map must be auto or none"),
        ("like: pool\nnetworks: {quality: best}", "quality must be one of perfect, good"),
        ("like: pool\nnetworks: {recall: 30}", "recall must be a chance from 0 to 1, not 30"),
        ("like: pool\nnetworks: {front: {gates: [[8.0, 0.6]]}}", "no label 'gates'"),
        ("like: pool\nnetworks: {down: {fire: [[2.0, 0.6], [1.0, 0.2]]}}", "nearest first"),
        ("gyro: {scale: 0.0, drift: 0.0}", "it leaves out bearing, cameras"),
        ("gyro: {", "ours.yaml"),
        ("like: poll", "no conditions 'poll': they are dark, ideal, pool"),
        ("like: ours.yaml", "is `like` itself"),
    ],
)
def test_what_is_wrong_in_a_file_is_named(own, monkeypatch, tmp_path, text, says):
    path = own(text)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=re.escape(says)) as error:
        Conditions.load("ours.yaml" if "itself" in says else path)
    assert "ours.yaml" in str(error.value) or "poll" in says


def test_what_the_launch_is_told_wins_over_the_file():
    """But what is empty was not told. The configured networks do as well as they were measured, if
    nobody says that they do better."""
    given = {"DX": "0.1", "DYAW": "0", "networks": "all", "course_map": "", "seed": "3"}
    pool = Conditions.load("pool", given)
    assert pool.props.jitter == {"DX": 0.1, "DY": 0.5, "DZ": 0.15, "DYAW": 0.0}
    assert (pool.networks.quality, pool.networks.finds) == (QUALITIES["measured"], "all")
    assert pool.course_map == "auto"
    dark = Conditions.load("dark", {"quality": "good", "course_map": "sim_D1"})
    assert (dark.networks.quality, dark.networks.finds) == (QUALITIES["good"], "nothing")
    assert dark.course_map == "sim_D1"
    ideal = Conditions.load("ideal", {"networks": "configured"}).networks
    assert (ideal.quality, ideal.finds) == (QUALITIES["measured"], "configured")
    assert "warning" not in ideal.labels()["down"]  # none knows the baskets' pictures


def test_what_the_vehicle_has_only_in_the_simulator_is_said():
    actuators = replace(VEHICLE.actuators, grabber=False)
    without = replace(VEHICLE, devices={}, actuators=actuators)
    fitted = replace(without, actuators=replace(actuators, grabber=True))
    assert pretended(without, "auto", "off") == pretended(without, "false", "off") == []
    assert pretended(without, "true", "random") == ["grabber", "hydrophones"]
    assert pretended(fitted, "true", "off") == []
    with pytest.raises(ValueError, match="description says that it has one"):
        pretended(fitted, "false", "off")  # it would have it all the same
