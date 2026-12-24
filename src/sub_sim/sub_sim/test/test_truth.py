"""The ground truth against the scenario it describes, and what is made of it."""

import json
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import sub_sim.randomize_locs
from sub_description.game import DEFAULT_GAME, load_game
from sub_sim.course_map import course_map
from sub_sim.randomize_locs import nominal_truth, randomize_scenario_locations, truth_file
from sub_sim.truth import POOL, Truth, at
from sub_vision.course import CourseMap

PACKAGE = Path(__file__).parents[1]
GAME = load_game()
MEASURED = ["M1", "M2", "M3", "M4"]
FULL = ["A1", "semi_A", "C1", "D1", *MEASURED]
PARTIAL = ["practice_B1", "practice_B2"]
COURSES = [*FULL, *PARTIAL]  # those that start by their gate
FILES = PACKAGE.parents[1] / "sub_bringup" / "config" / "courses"


@pytest.fixture(autouse=True)
def in_the_source_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(sub_sim.randomize_locs, "get_package_share_directory", lambda _: PACKAGE)


def render(course="D1", seed=0, **options) -> tuple[Path, Truth]:
    scenario = randomize_scenario_locations(
        PACKAGE / "scenarios" / "woollett.scn.j2",
        DX=0.25,
        DY=0.25,
        DZ=0.10,
        DYAW=0.10,
        render_robot=lambda **_: "robot.scn",
        seed=seed,
        course=course,
        robot_name="marlin_v3",
        **options,
    )
    return scenario, Truth.load(truth_file(scenario))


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


@pytest.mark.parametrize("course", COURSES)
def test_the_gate_and_the_slalom_lead_away_from_the_start(course):
    truth = nominal_truth(course)
    props = truth.named(GAME)
    gate = truth.start_frame.inverse() @ props["gate"]
    assert 2.3 < gate.xyz[0] < 5.0 and abs(gate.xyz[1]) < 2.4 and abs(gate.rpy[2]) < 0.6
    before = 0.0
    for i in range(3):
        x = (props["gate"].inverse() @ props[f"slalom_{i + 1}"]).xyz[0]
        assert x > before + 1.0
        before = x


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


@pytest.mark.parametrize("course", COURSES)
def test_the_paths_point_at_the_next_task(course):
    """The first at a set of the slalom, the second at the bins. The handbook's map draws them
    freehand."""
    truth = nominal_truth(course)
    props = truth.named(GAME)
    [bins] = truth.of("bin")
    for path, targets in (
        ("path_1", [props["slalom_1"], props["slalom_2"]]),
        ("path_2", [bins.pose]),
    ):
        x, y, _ = props[path].xyz
        ahead = [math.atan2(t.xyz[1] - y, t.xyz[0] - x) - props[path].rpy[2] for t in targets]
        off = min(abs(math.remainder(angle, math.tau)) for angle in ahead)
        assert off < (0.03 if course in MEASURED else 0.6), path


def outline(prop) -> list[tuple[float, float]]:
    """Points around what a prop stands on or fills under water."""
    along = {
        "gate": [(0, -1.5), (0, 0), (0, 1.5)],
        "path": [(-0.6, 0), (0, 0), (0.6, 0)],
        "slalom": [(0, -1.52), (0, 0), (0, 1.52)],
        "bin": [(-0.6, 0.4), (0.6, 0.4), (-0.6, -0.4), (0.6, -0.4)],
        "torpedo": [(0, -0.33), (0, 0), (0, 0.33)],
        "table": [(-0.58, 0), (0, 0.33), (0, -0.33), (0.58, 0)],
        "pinger": [(0, 0)],
    }[prop.kind]
    return [(prop.pose @ at(x, y)).xyz[:2] for x, y in along]


@pytest.mark.parametrize("course", ["A1", "semi_A", *MEASURED])
def test_nothing_stands_in_something_else(course):
    placed = [p for p in nominal_truth(course).props if p.kind not in ("octagon", "object")]
    for i, prop in enumerate(placed):
        for other in placed[:i]:
            apart = min(math.dist(a, b) for a in outline(prop) for b in outline(other))
            assert apart > 0.34, (prop, other)


@pytest.mark.parametrize("course", ["A1", "semi_A"])
def test_every_area_keeps_between_its_dividers(course):
    dividers = {"C1": (0, 12.35), "D": (12.35, 25), "A/B1": (-25, 0)}
    dividers |= {"A": (-25, -12.35), "B1": (-12.35, 0), "B2": (-12.35, 0)}
    for prop in nominal_truth(course).props:
        low, high = dividers[prop.area]
        reach = 1.5 if prop.kind in ("gate", "slalom", "octagon") else 0.3
        assert low + reach < prop.x + 0.3 and prop.x - 0.3 < high - reach, prop


def test_only_the_measured_courses_have_a_post_in_the_way():
    for course, posts in (("D1", 0), ("M2", 2)):
        _, truth = render(course)
        assert sum(p.kind == "pinger" and p.file != "" for p in truth.props) == posts
        pingers, props = truth.pinger_poses(), truth.named(GAME)
        for task, near in (("torpedo_board", "torpedo_board"), ("octagon", "table")):
            assert 0.4 < math.dist(pingers[task].xyz[:2], props[near].xyz[:2]) < 0.8
    assert render("practice_B1")[1].pinger_poses() == {}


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


@pytest.mark.parametrize("course", [*COURSES, "A2"])
def test_course_map(course):
    """sub_vision puts the gate, and with the gate the props, where the template has them."""
    data = course_map(course)
    truth = nominal_truth(course)
    props = truth.named(GAME)
    assert {"slalom_1", "path_2", "bin_SEARCH_2"} <= set(data["props"]) <= set(GAME.prop_names())
    assert ("torpedo_board" in data["props"]) == (course in FULL or course == "A2")
    assert data["gate"]["y"] == 0.0  # straight ahead of whoever faces it

    x, y, _ = truth.start_frame.xyz
    start = np.array([x, y, truth.start_frame.rpy[2]])
    maps = CourseMap.load(FILES / f"sim_{course}.yaml")
    assert maps.to_dict() == data, f"make sim_{course}.yaml again: ros2 run sub_sim course_map"
    gate, covariance = maps.gate_at(start, truth.start_heading)
    assert (*gate[:2], gate[3]) == pytest.approx(
        (*props["gate"].xyz[:2], props["gate"].rpy[2]), abs=0.011
    )
    placed, _ = maps.place({"gate": (np.array([*props["gate"].xyz, gate[3]]), covariance)})
    for name, (pose, _) in placed.items():
        assert pose[:3] == pytest.approx(props[name].xyz, abs=0.02), name
