import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from random import Random

import numpy as np
import pytest
import yaml
from course import DATA, FULL, PLACES, Solid, bodies, includes, render, solids, with_robot
from pilot import GAME

import sub_sim.course_map
from sub_sim.randomize_locs import nominal_truth
from sub_sim.truth import EXACT, POOL, Errors, at
from sub_sim.truth import bodies as named_bodies
from sub_vision.course import CourseMap

QUARTER = math.pi / 2


HEADS = {"start_turn": -QUARTER, "coin_flip": "heads", "pinger": "random"}
TAILS = {"start_turn": math.pi, "coin_flip": "tails", "appearance": 0.5}


@pytest.mark.parametrize(
    "course, seed, digest, options",
    [
        ("D1", 0, "f5700812c53d2586", {}),
        ("practice_B1", 3, "7fc57a70017c49a3", {}),
        ("M2", 22, "708193a4eb62954a", HEADS),
        ("C2", 5, "969adf842619a818", TAILS),
    ],
)
def test_a_seed_is_the_course_that_it_always_was(course, seed, digest, options):
    """Scores are compared by seed: if this changes, the older ones no longer compare."""
    scenario, truth = render(course, seed, **options)
    placed = asdict(truth)
    assert (placed.pop("conditions"), placed.pop("errors")) == ("ideal", asdict(EXACT))
    text = ET.canonicalize(scenario.read_text(), strip_text=True) + json.dumps(placed, indent=1)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == digest


# [m] What has to be free in the prop's frame: x from, to; y from, to, on both sides; depths
LANES = {
    "gate": (-1.2, 1.2, 0.34, 1.14, 0.6, 1.3),
    "slalom": (-0.6, 0.6, 0.36, 1.16, -0.4, 0.1),
    "bin": (-0.9, 0.9, 0.0, 0.9, -1.7, -0.95),
    "torpedo": (-1.6, -0.05, 0.0, 0.4, -1.15, -0.55),
}


def lanes(prop) -> list[Solid]:
    if prop.kind not in LANES:
        return []
    x0, x1, y0, y1, *z = LANES[prop.kind]
    return [
        Solid.of(prop, np.array([(x, side * y, d) for x in (x0, x1) for y in (y0, y1) for d in z]))
        for side in (-1, 1)
    ]


@pytest.mark.parametrize("conditions", ["ideal", "pool"])
def test_any_seed_makes_a_course_that_can_be_flown(conditions):
    chance, places = Random(3), set()
    for course in PLACES:
        seed = chance.randrange(10**6)
        scenario, truth = render(course, seed, conditions, robot=with_robot)
        what = f"{course} with seed {seed} in {conditions} conditions"
        assert _tasks_in(scenario) == [
            (prop.file, prop.x, prop.y, prop.z, prop.yaw) for prop in truth.props if prop.file
        ], what
        assert _missing_files(scenario, {}) == [], what
        glued = re.findall(r'<second_body name="(\w+)"', scenario.read_text())
        assert sorted(glued) == sorted(prop.name for prop in truth.of("object")), what
        assert _in_the_way(truth) == [], what
        if conditions == "ideal":
            assert _overlapping(truth) == [], what

        on_half_a_course = ("gate", "path_", "slalom_", "bin_")
        named = {n for n in GAME.prop_names() if course in FULL or n.startswith(on_half_a_course)}
        assert set(truth.named(GAME)) == named, what
        places.add((truth.of("gate")[0].x, truth.of("bin")[0].yaw))
    assert len(places) == len(PLACES)


def test_every_random_course_can_be_flown():
    gates, areas = set(), Counter()
    for number in range(60):
        course = f"R{number}"
        truth = render(course, number)[1]
        assert _in_the_way(truth) == [], course
        assert _overlapping(truth) == [], course
        assert set(truth.named(GAME)) == set(GAME.prop_names()), course
        assert 0.0 < truth.start_frame.inverse().M[0, :3] @ truth.gate[0].M[:3, 0], course
        areas[len({prop.area for prop in truth.props})] += 1
        gates.add((round(truth.of("gate")[0].x), round(truth.of("bin")[0].y)))
    assert set(areas) == {2, 3}
    assert len(gates) > 50


def test_a_random_course_is_the_same_in_every_run():
    one, other = nominal_truth("R7"), nominal_truth("R7")
    assert one.props == other.props != nominal_truth("R8").props


def test_an_unknown_course_says_what_there_is():
    with pytest.raises(ValueError, match=r"no course 'D9': there are A1, .* R0, R1"):
        render("D9")


def _tasks_in(scenario: Path) -> list[tuple]:
    return [(file, *_place(args)) for file, args in includes(scenario) if file.startswith("tasks/")]


def _obstacles(truth) -> list[Solid]:
    props = [prop for prop in truth.props if prop.file and prop.kind != "object"]
    return [solid for prop in props for solid in solids(prop)]


def _in_the_way(truth) -> list:
    obstacles = _obstacles(truth)
    free = [lane for prop in truth.props if prop.area == truth.area for lane in lanes(prop)]
    in_a_wall = [
        solid.prop
        for solid in obstacles + free
        if (solid.low[:2] < np.negative(POOL[:2])).any() or (solid.high[:2] > POOL[:2]).any()
    ]
    return in_a_wall + [
        (lane.prop, solid.prop)
        for lane in free
        for solid in obstacles
        if solid.prop != lane.prop and lane.meets(solid)
    ]


def _overlapping(truth) -> list:
    return [
        (one.prop, other.prop)
        for one, other in combinations(_obstacles(truth), 2)
        if one.prop != other.prop
        and {one.prop.kind, other.prop.kind} != {"octagon", "table"}
        and one.meets(other)
    ]


def _place(args: dict[str, str]) -> list[float]:
    return [float(args[name]) for name in ("x", "y", "z", "yaw")]


def _missing_files(scenario: Path, args: dict[str, str]) -> list[Path]:
    text = re.sub(r"\$\(arg (\w+)\)", lambda match: args[match[1]], scenario.read_text())
    used = [DATA / name for name in re.findall(r'(?:filename|texture)="([^"]+)"', text)]
    missing = [path for path in used if not path.is_file()]
    if scenario.is_relative_to(DATA):
        return missing
    for file, given in includes(scenario):
        missing += _missing_files(DATA / file, given) if (DATA / file).is_file() else [DATA / file]
    return missing


@pytest.mark.parametrize("course", ["A2", "practice_B2", "M3"])
def test_the_vehicle_and_its_crew_know_where_the_gate_is(course):
    for turn, errors in (
        (0.0, EXACT),
        (QUARTER, Errors(start_x=0.3, start_y=-0.2, start_turn=8.0, bearing=-4.0)),
        (math.pi, Errors(start_turn=-10.0, bearing=5.0)),
    ):
        pose_as_name = "vehicle {x} {y} {yaw}".format
        scenario, truth = render(course, 4, start_turn=turn, errors=errors, robot=pose_as_name)
        files = includes(scenario)
        [vehicle] = [file.split()[1:] for file, _ in files if file.startswith("vehicle")]
        x, y, yaw = map(float, vehicle)
        gates = [_place(args) for file, args in files if "gate_task" in file]
        gate = min(gates, key=lambda place: math.dist(place[:2], (x, y)))
        nose = yaw - QUARTER
        to_the_right = math.atan2(gate[1] - y, gate[0] - x) - nose
        assert math.remainder(truth.start_heading + to_the_right, math.tau) == pytest.approx(0.0)
        told = math.degrees(truth.told_heading - truth.start_heading)
        assert told == pytest.approx(errors.bearing)

        way = truth.gate[0]
        assert (way.inverse() @ truth.start_frame).xyz[0] < 0
        other = render("A1" if course == "A2" else course, 4)[1].gate
        for (side, role), left in zip(truth.gate[1].items(), (0.7, -0.7), strict=True):
            at_the_other = 0.7 if other[1]["left"] == role else -0.7
            there = (other[0] @ at(0.0, at_the_other)).xyz
            assert (way @ at(0.0, left)).xyz == pytest.approx(there), side


def test_what_moves_as_a_whole_stays_one():
    errors = Errors(slalom_x=0.3, slalom_turn=20.0, octagon_y=-0.4, octagon_turn=-30, path_2_x=0.2)
    before, after = (render("M2", 2, errors=e)[1] for e in (EXACT, errors))
    old, new = before.named(GAME), after.named(GAME)
    unmoved = {name for name in old if (old[name].M == new[name].M).all()}
    for whole, first, y, turn in (
        (("slalom_",), "slalom_1", None, -20.0),
        (("octagon", "table", "image_", "basket_", "object_"), "octagon", 0.4, 30.0),
    ):
        assert not [name for name in unmoved if name.startswith(whole)]
        assert math.degrees(new[first].rpy[2] - old[first].rpy[2]) == pytest.approx(turn)
        if y is not None:
            assert np.subtract(new[first].xyz, old[first].xyz) == pytest.approx((0.0, y, 0.0))
        for name in (name for name in old if name.startswith(whole)):
            was, now = (places[first].inverse() @ places[name] for places in (old, new))
            assert now.M == pytest.approx(was.M, abs=0.06), name
    assert "path_1" in unmoved and "path_2" not in unmoved
    assert {"gate", "bin_SURVEY_1", "opening_SEARCH_large"} < unmoved


def test_a_random_pinger_moves_no_prop():
    drawn = {seed: render(seed=seed, pinger="random")[1] for seed in range(4)}
    assert {truth.pinger for truth in drawn.values()} == {"torpedo_board", "octagon"}
    for seed, truth in drawn.items():
        plain = render(seed=seed)[1]
        assert (truth.props, truth.random_pinger) == (plain.props, True)
        assert (plain.pinger, plain.random_pinger) == ("off", False)
    with pytest.raises(ValueError, match="pinger must be one of"):
        render(pinger="gate")


@pytest.mark.parametrize("course", ["semi_A", "M2"])
def test_what_the_vehicle_touches_has_a_name(course):
    truth = render(course)[1]
    names, seen, props = named_bodies(truth), Counter(), Counter()
    kinds = {"bin": "bins", "torpedo": "torpedo_board"}
    for prop in truth.props:
        if not prop.file or prop.kind == "object":
            continue
        props[prop.area, prop.kind] += 1
        name = kinds.get(prop.kind, prop.kind)
        if prop.kind in ("path", "slalom"):
            name += f"_{props[prop.area, prop.kind]}"
        if prop.area != truth.area:
            name = f"course {prop.area}'s {name}"
        for body in bodies(prop.file):
            number = seen[body.get("name")]
            assert names[f"{body.get('name')}{number or ''}"] == name
            seen[body.get("name")] += 1
    assert (names["woollett_bottom"], names["woollett_pole_separator_1"]) == ("floor", "lane line")


@pytest.mark.parametrize(
    "course, name, ahead, left, degrees",
    [
        ("M1", "torpedo_board", 18.35, 5.22, 10.2),
        ("M2", "slalom_2", 11.02, 1.03, 0.7),
    ],
)
def test_a_measured_course_is_where_it_was_measured(course, name, ahead, left, degrees):
    """From the start, by Ohio State at the event."""
    truth = nominal_truth(course)
    pose = truth.start_frame.inverse() @ truth.named(GAME)[name]
    assert pose.xyz[:2] == pytest.approx((ahead, left), abs=0.01)
    assert math.degrees(pose.rpy[2]) == pytest.approx(degrees, abs=0.01)


@pytest.mark.parametrize("course", ["A2", "M1", "practice_B1", "R3"])
def test_a_course_map_puts_the_props_where_the_course_has_them(
    course, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr("sys.argv", ["course_map", course])
    sub_sim.course_map.main()
    written = capsys.readouterr().out
    assert yaml.safe_load(written) == sub_sim.course_map.course_map(course)
    (tmp_path / "map.yaml").write_text(written)
    course_map = CourseMap.load(tmp_path / "map.yaml")

    truth = nominal_truth(course)
    props = truth.named(GAME)
    towards_the_gate = truth.start_frame.rpy[2] + truth.start_heading
    start = np.array([*truth.start_frame.xyz[:2], 0.0, towards_the_gate]), np.zeros((4, 4))
    placed, _ = course_map.place({}, start)
    assert placed["gate"][0][[0, 1, 3]] == pytest.approx(
        (*props["gate"].xyz[:2], props["gate"].rpy[2]), abs=0.011
    )
    known = {"gate": (np.array([*props["gate"].xyz, props["gate"].rpy[2]]), placed["gate"][1])}
    placed, _ = course_map.place(known)
    measured = ("path_", "slalom_", "bin_", "torpedo_board", "octagon", "table")
    assert set(placed) == {name for name in props if name.startswith(measured)}
    for name, (pose, _) in placed.items():
        assert pose[:3] == pytest.approx(props[name].xyz, abs=0.02), name
