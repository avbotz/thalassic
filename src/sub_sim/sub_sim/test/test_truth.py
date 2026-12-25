"""The ground truth against the scenario it describes, and what is made of it."""

import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import render

from sub_description.game import DEFAULT_GAME, load_game
from sub_sim.course_map import course_map
from sub_sim.randomize_locs import nominal_truth, truth_file
from sub_sim.truth import POOL, bodies
from sub_vision.course import CourseMap

PACKAGE = Path(__file__).parents[1]
GAME = load_game()
MEASURED = ["M1", "M2", "M3", "M4"]
FULL = ["A1", "semi_A", "C1", "D1", *MEASURED]
PARTIAL = ["practice_B1", "practice_B2"]
COURSES = [*FULL, *PARTIAL]  # those that start by their gate


@pytest.mark.parametrize("course", [*COURSES, "A2", "B1", "D2"])
def test_it_holds_every_prop_the_scenario_includes(course):
    scenario, truth = render(course, seed=4)
    included = [
        (i.get("file"), {a.get("name"): a.get("value") for a in i.iter("arg")})
        for i in ET.parse(scenario).getroot().iter("include")
        if i.get("file").startswith("tasks/")
    ]
    drawn = [p for p in truth.props if p.file]
    assert len(included) == len(drawn) > 30
    assert len({p.area for p in drawn}) == (5 if course in ("semi_A", *PARTIAL) else 3)
    for (file, args), prop in zip(included, drawn, strict=True):
        assert file == prop.file
        assert [float(args[k]) for k in ("x", "y", "z", "yaw")] == [
            prop.x,
            prop.y,
            prop.z,
            prop.yaw,
        ]
        assert {k: str(v) for k, v in prop.args.items()}.items() <= args.items()


@pytest.mark.parametrize("course", COURSES)
def test_the_run_has_every_prop_missions_name(course):
    _, truth = render(course, seed=2)
    props = truth.named(GAME)
    ours = ("gate", "path_", "slalom_", "bin_")  # all there is on a partial course
    assert set(props) == {n for n in GAME.prop_names() if course in FULL or n.startswith(ours)}
    length, width, depth = POOL
    for name, pose in props.items():
        x, y, z = pose.xyz
        assert abs(x) < length and abs(y) < width and -depth < z <= 0, name


@pytest.mark.parametrize("course", ["A2", "C2", "D2"])
def test_from_across_the_pool_the_gate_is_the_other_way_round(course):
    far, near = nominal_truth(course), nominal_truth(course[0] + "1")
    (far_pose, far_roles), (near_pose, near_roles) = far.gate, near.gate
    assert far_pose.xyz == pytest.approx(near_pose.xyz)
    turn = (near_pose.inverse() @ far_pose).rpy[2]
    assert abs(turn) == pytest.approx(math.pi)
    assert (far_roles["left"], far_roles["right"]) == (near_roles["right"], near_roles["left"])
    assert (far_pose.inverse() @ far.start_frame).xyz[0] < 0  # still on the way in


@pytest.mark.parametrize(
    "course, name, expected",
    [
        ("M1", "gate", (4.81, 0.53, -9.4)),
        ("M1", "slalom_1", (8.33, 3.30, 27.3)),
        ("M1", "torpedo_board", (18.35, 5.22, 10.2)),
        ("M2", "slalom_2", (11.02, 1.03, 0.7)),
        ("M3", "octagon", (19.48, 0.83, -0.4)),
        ("M4", "table", (19.13, -1.76, -90.2)),
    ],
)
def test_a_measured_course_is_where_it_was_measured(course, name, expected):
    truth = nominal_truth(course)
    pose = truth.start_frame.inverse() @ truth.named(GAME)[name]
    x, y, yaw = expected
    assert pose.xyz[:2] == pytest.approx((x, y), abs=0.01)
    assert math.degrees(pose.rpy[2]) == pytest.approx(yaw, abs=0.01)


def test_only_the_measured_courses_have_a_post_in_the_way():
    for course, posts in (("D1", 0), ("M2", 2)):
        _, truth = render(course)
        assert sum(p.kind == "pinger" and p.file != "" for p in truth.props) == posts
        pingers, props = truth.pinger_poses(), truth.named(GAME)
        for task, near in (("torpedo_board", "torpedo_board"), ("octagon", "table")):
            assert 0.4 < math.dist(pingers[task].xyz[:2], props[near].xyz[:2]) < 0.8
    assert render("practice_B1")[1].pinger_poses() == {}


@pytest.mark.parametrize("course", ["semi_A", "M2"])
def test_every_body_that_the_vehicle_may_touch_has_a_name(course):
    """The simulator's names: the first `slalom`, then `slalom1`, ... as the scenario includes them."""
    scenario, truth = render(course)
    names, seen = bodies(truth), Counter()
    for include in ET.parse(scenario).getroot().iter("include"):
        file = PACKAGE / "data" / include.get("file")
        for body in ET.parse(file).getroot().iter("static") if file.is_file() else ():
            name = body.get("name")
            assert name + (str(seen[name]) if seen[name] else "") in names
            seen[name] += 1
    first = next(p.area for p in truth.props if p.kind == "slalom")
    assert names["slalom_left1"].removeprefix(f"course {first}'s ") == "slalom_2"
    assert names["woollett_bottom"] == "floor"
    assert {"gate", "bins", "path_1", "torpedo_board", "wall", "lane line"} < set(names.values())
    assert any(name.endswith("'s slalom_1") for name in names.values())  # a neighbour's


def test_a_random_pinger_moves_no_prop():
    first = set()
    for seed in range(8):
        _, plain = render(seed=seed)
        _, drawn = render(seed=seed, pinger="random")
        assert drawn.props == plain.props
        assert (plain.pinger, plain.random_pinger) == ("off", False)
        assert drawn.random_pinger
        first.add(drawn.pinger)
        assert render(seed=seed, pinger="random")[1].pinger == drawn.pinger
    assert first == {"torpedo_board", "octagon"}
    with pytest.raises(ValueError, match="pinger must be one of"):
        render(pinger="gate")


@pytest.mark.parametrize(
    "turn, heading", [(0.0, 0.0), (math.pi / 2, math.pi / 2), (-math.pi / 2, -math.pi / 2)]
)
def test_start_heading_is_the_gates_bearing(turn, heading):
    """D's gate is straight ahead of its dock, give or take. Turned to the right, it is to the
    left."""
    _, truth = render("D1", start_turn=turn)
    assert truth.start_heading == pytest.approx(heading, abs=0.2)


def test_the_coin_flip_turns_the_vehicle_not_the_start_frame():
    _, straight = render(seed=1)
    _, turned = render(seed=1, start_turn=math.pi / 2, coin_flip="heads")
    assert turned.start["yaw"] - straight.start["yaw"] == pytest.approx(math.pi / 2)
    assert turned.start_frame.M == pytest.approx(straight.start_frame.M)
    assert turned.coin_flip == "heads"


def test_the_file_is_plain_json():
    scenario, _ = render(seed=5)
    data = json.loads(truth_file(scenario).read_text())
    assert (data["seed"], data["course"], data["area"]) == (5, "D1", "D")
    assert data["game"] == DEFAULT_GAME
    assert {"kind", "area", "file", "x", "y", "z", "yaw", "args"} == set(data["props"][0])


def test_the_example_of_a_course_map_is_the_simulators():
    file = PACKAGE.parents[1] / "sub_bringup" / "config" / "courses" / "sim_M1.yaml"
    assert yaml.safe_load(file.read_text()) == course_map("M1"), "make it again: course_map.py"


@pytest.mark.parametrize("course", [*COURSES, "A2"])
def test_course_map(course, tmp_path):
    """sub_vision puts the gate, and with the gate the props, where the template has them."""
    data = course_map(course)
    truth = nominal_truth(course)
    props = truth.named(GAME)
    assert {"slalom_1", "path_2", "bin_SEARCH_2"} <= set(data["props"]) <= set(GAME.prop_names())
    assert ("torpedo_board" in data["props"]) == (course in FULL or course == "A2")
    assert data["gate"]["y"] == 0.0  # straight ahead of whoever faces it

    towards = truth.start_frame.rpy[2] + truth.start_heading
    start = np.array([*truth.start_frame.xyz[:2], 0.0, towards]), np.zeros((4, 4))
    file = tmp_path / "map.yaml"
    file.write_text(yaml.safe_dump(data))
    maps = CourseMap.load(file)
    assert maps.to_dict() == data
    gate, covariance = maps.place({}, start)[0]["gate"]
    assert (*gate[:2], gate[3]) == pytest.approx(
        (*props["gate"].xyz[:2], props["gate"].rpy[2]), abs=0.011
    )
    placed, _ = maps.place({"gate": (np.array([*props["gate"].xyz, gate[3]]), covariance)})
    for name, (pose, _) in placed.items():
        assert pose[:3] == pytest.approx(props[name].xyz, abs=0.02), name
