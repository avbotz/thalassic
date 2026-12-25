from dataclasses import replace

import numpy as np
import pytest
import yaml
from bench import GAME

from sub_vision.course import YAW_SIGMA, CourseMap
from sub_vision.pose import rot_z, spread, wrap

TEXT = """
gate: {x: 4.0, y: 0.5, yaw: 0.1}
left_role: SEARCH
sigma: 0.5
props:
  path_1: {x: 1.8, y: 0.2, z: -1.7, yaw: 0.1, sigma: 0.3}
  slalom_1: {x: 3.5, y: 0.4, z: -1.2, yaw: 0.0}
  torpedo_board: {x: 12.0, y: 4.0, z: -1.2, yaw: 0.3}
  octagon: {x: 14.5, y: -2.0, z: 0.0, yaw: 0.0}
"""


def load(tmp_path, text=TEXT) -> CourseMap:
    path = tmp_path / "course.yaml"
    path.write_text(text)
    return CourseMap.load(path)


def put(course: CourseMap, name: str, at, sigma=0.05, yaw_sigma=0.02):
    """Where a prop is when the gate is at ``at`` ``[x, y, yaw]`` and the map is right."""
    x, y, z, yaw = np.zeros(4) if name == "gate" else course.props[name]
    pose = np.array([*(rot_z(at[2])[:2, :2] @ (x, y) + at[:2]), z, wrap(yaw + at[2])])
    return pose, np.diag([sigma**2, sigma**2, sigma**2, yaw_sigma**2])


def test_a_map_survives_being_written(tmp_path):
    course = load(tmp_path)
    again = load(tmp_path, yaml.safe_dump(course.to_dict(), sort_keys=False))
    assert again.sigma == course.sigma and set(again.props) == set(course.props)
    assert again.left_role == "SEARCH" and again.sigmas == {"path_1": 0.3}
    np.testing.assert_allclose(again.gate, course.gate)
    for name, pose in course.props.items():
        np.testing.assert_allclose(again.props[name], pose)


@pytest.mark.parametrize(
    "text, message",
    [
        ("sigma: 0.5", "missing key 'props'"),
        ("props: {}", "missing key 'sigma'"),
        ("sigma: 0\nprops: {}", "sigma must be positive"),
        ("sigma: .nan\nprops: {}", "sigma must be positive"),
        ("- 1", "not a course map"),
        ("sigma: 1\nprops: {gate: {x: 1, y: 2}}", "gate has no z, yaw"),
        ("sigma: 1\nprops: {table: {x: 1, y: 2, z: a, yaw: 0}}", "could not convert"),
        ("sigma: 1\nprops: {table: {x: 1, y: 2, z: .inf, yaw: 0}}", "table is not finite"),
        ("sigma: 1\nprops: {table: {x: 1, y: 2, z: 0, yaw: 0, roll: 1}}", "unknown roll"),
        ("sigma: 1\nsigmas: 1\nprops: {}", "unknown sigmas"),
        ("sigma: 1\nprops: {table: {x: 1, y: 2, z: 0, yaw: 0, sigma: 0}}", "table's sigma must be"),
        ("sigma: [", "expected the node content"),
    ],
)
def test_a_mistake_in_a_map_is_named(tmp_path, text, message):
    with pytest.raises(ValueError, match=message) as raised:
        load(tmp_path, text)
    assert "course.yaml" in str(raised.value)


def test_a_missing_map_is_an_error(tmp_path):
    with pytest.raises(OSError):
        CourseMap.load(tmp_path / "none.yaml")


def test_the_gate_places_everything(tmp_path):
    course, at = load(tmp_path), (5.0, -1.0, 0.7)
    placed, off = course.place({"gate": put(course, "gate", at)})
    assert off == {}
    assert set(placed) == set(course.props)
    for name, (pose, covariance) in placed.items():
        np.testing.assert_allclose(pose, put(course, name, at)[0], atol=1e-9)
        assert covariance[0, 0] >= course.sigma_of(name) ** 2
    # The farther from the gate, the more its yaw matters
    assert np.trace(placed["octagon"][1]) > np.trace(placed["slalom_1"][1])


def test_the_others_turn_the_map_better_than_the_gates_yaw_does(tmp_path):
    course, at = load(tmp_path), (5.0, -1.0, 0.7)
    gate = put(course, "gate", at, yaw_sigma=0.1)
    gate[0][3] += 0.1
    seen = {
        "gate": gate,
        "slalom_1": put(course, "slalom_1", at, yaw_sigma=1.0),
        "torpedo_board": put(course, "torpedo_board", at, yaw_sigma=1.0),
    }
    truth = put(course, "octagon", at)[0]
    alone = course.place({"gate": gate})[0]["octagon"]
    placed = course.place(seen)[0]["octagon"]
    assert np.hypot(*(alone[0] - truth)[:2]) > 1.0 > 0.6 > np.hypot(*(placed[0] - truth)[:2])
    assert np.trace(placed[1]) < np.trace(alone[1])


def test_without_yaws_two_places_turn_it(tmp_path):
    course, at = load(tmp_path), (5.0, -1.0, 2.5)
    seen = {name: put(course, name, at, yaw_sigma=2.0) for name in ("gate", "torpedo_board")}
    np.testing.assert_allclose(
        course.place(seen)[0]["octagon"][0][:2], put(course, "octagon", at)[0][:2], atol=0.02
    )
    for too_little in ({"gate": seen["gate"]}, {}, {"pinger": seen["gate"]}):
        assert course.place(too_little) == ({}, {})


def test_a_wrong_prop_does_not_drag_the_map_along(tmp_path):
    course, at = load(tmp_path), (5.0, -1.0, 0.7)
    seen = {name: put(course, name, at) for name in ("gate", "slalom_1", "octagon")}
    wrong = put(course, "torpedo_board", at)
    wrong[0][:2] += (5.0, -4.0)
    placed, off = course.place(seen | {"torpedo_board": wrong})
    assert off["torpedo"] > 5.0 > 1.5 > max(off["slalom"], off["octagon"])
    assert np.hypot(*(placed["torpedo_board"][0] - put(course, "torpedo_board", at)[0])[:2]) < 0.6


@pytest.mark.parametrize("others", [(), ("path_1",), ("path_1", "slalom_1", "octagon")])
def test_crates_that_seem_to_be_the_other_way_round_do_not_turn_the_map(tmp_path, others):
    """From there they look much the same: where each is the map has the other one of its role."""
    course, at = load(tmp_path), np.array([4.0, 1.0, 0.4])
    crates = {"SURVEY_1": (0.0, 0.5), "SURVEY_2": (0.0, -0.5), "SEARCH_1": (-0.5, 0.0)}
    crates |= {"SEARCH_2": (0.5, 0.0)}
    bins = {f"bin_{n}": np.array([10.0 + x, y - 5.0, -1.4, 0.3]) for n, (x, y) in crates.items()}
    course = replace(course, props=course.props | bins)
    seen = {name: put(course, name, at) for name in ("gate", *others)}
    for name in bins:
        seen[name] = put(course, f"{name[:-1]}{3 - int(name[-1])}", at)
        seen[name][0][3] += np.pi
    placed, off = course.place(seen)
    for name in ("torpedo_board", "octagon", "bin_SURVEY_1"):
        there, _ = put(course, name, at)
        np.testing.assert_allclose(placed[name][0][:2], there[:2], atol=0.3)
    assert max(off.values()) < 2.5


def test_the_gate_is_expected_where_the_start_heading_says(tmp_path):
    course = load(tmp_path)
    pose, covariance = course.gate_at(np.array([1.0, 2.0, 0.0]), np.pi / 2)
    np.testing.assert_allclose(pose[[0, 1, 3]], [1.0 - 0.5, 2.0 + 4.0, np.pi / 2 + 0.1], atol=1e-12)
    # The vehicle was pointed by hand: so the gate may be much further to the side than on
    assert covariance[0, 0] == pytest.approx(course.sigma**2 + (4.0 * YAW_SIGMA) ** 2)
    assert covariance[1, 1] == pytest.approx(course.sigma**2 + (0.5 * YAW_SIGMA) ** 2)
    assert np.linalg.eigvalsh(covariance)[0] > 0.0


def said(placed, name="octagon") -> float:
    """How far off it says that a prop may be [m]."""
    return spread(placed[name][1])


def test_a_run_changes_no_more_of_a_map_than_it_saw(tmp_path):
    course, gate = load(tmp_path), (0.0, 0.0, 0.0)
    before = {name: (*pose, course.sigma_of(name)) for name, pose in course.props.items()}

    def after(seen):
        again = course.corrected(seen, 0.3)
        return {name: (*pose, again.sigma_of(name)) for name, pose in again.props.items()}

    # Nothing; or the board, with no more than a guess of where the gate is
    for seen in ({}, {"torpedo_board": put(course, "torpedo_board", gate, sigma=4.0)}):
        now = after(seen)
        assert now.keys() == before.keys()
        for name, numbers in now.items():
            np.testing.assert_allclose(numbers, before[name], atol=1e-6)

    # The slalom a metre to the side turns what is behind it, too, but the path before it is known
    slalom = put(course, "slalom_1", gate, sigma=0.1, yaw_sigma=1.0)
    slalom[0][1] += 1.0
    now = after({"slalom_1": slalom, "gate_2": put(course, "gate", gate)})
    np.testing.assert_allclose(now["slalom_1"], (*slalom[0], np.hypot(0.1, 0.3)), atol=1e-6)
    assert now["octagon"][1] - before["octagon"][1] > 0.5 and now["octagon"][4] > 0.55
    assert "gate_2" in now


def test_a_map_is_as_sure_of_the_others_as_it_fits_those_seen(tmp_path):
    course, at = load(tmp_path), (5.0, -1.0, 0.7)
    seen = {name: put(course, name, at) for name in ("gate", "path_1", "slalom_1")}
    right, off = course.place(seen)
    assert set(off) == {"path_1", "slalom"} and max(off.values()) < 0.01
    # Far away the map's turn counts for as much, and near the gate a prop's own sigma does
    assert course.sigma < said(right) < 2.5 * course.sigma
    assert 0.3 < said(right, "path_1") < 0.8 * course.sigma

    # Half a sigma is what the map allows for, four are not
    for miss, least, most in ((0.25, 0.9, 1.1), (2.0, 3.0, 8.0)):
        moved = {name: (pose.copy(), covariance) for name, (pose, covariance) in seen.items()}
        moved["slalom_1"][0][:2] += miss * np.array([0.6, 0.8])
        moved["path_1"][0][:2] += miss * np.array([-0.8, 0.6])
        assert least < said(course.place(moved)[0]) / said(right) < most
        # The one that was seen where the map has it does not make up for that
        assert said(course.place(moved | {"slalom_1": seen["slalom_1"]})[0]) >= 0.99 * said(right)


CRATES = """
sigma: 0.5
props:
  bin_SURVEY_1: {x: 10.0, y: 1.0, z: -1.5, yaw: 0.4}
  bin_SURVEY_2: {x: 10.4, y: 1.9, z: -1.2, yaw: 0.4}
  bin_SEARCH_1: {x: 9.5, y: 1.7, z: -1.3, yaw: 0.4}
"""


@pytest.mark.parametrize("seen", [("bin_SURVEY_1",), ("bin_SURVEY_1", "bin_SEARCH_1")])
def test_crates_nobody_saw_are_placed_by_those_seen(tmp_path, seen):
    """They hang on one frame: half a metre beside their places, and turned a little."""
    course, start = load(tmp_path, CRATES), np.array([2.0, 0.0, 0.3])
    truth = CourseMap(dict(course.props), 0.5)
    middle, turned = course.props["bin_SURVEY_1"][:2], 0.1
    for name, pose in truth.props.items():
        x, y = rot_z(turned)[:2, :2] @ (pose[:2] - middle) + middle + (0.4, -0.3)
        truth.props[name] = np.array([x, y, pose[2] + 0.1, pose[3] + turned])
    there = {name: put(truth, name, start) for name in ("gate", *truth.props)}
    blind, _ = course.place({"gate": there["gate"]})
    placed, _ = course.place({name: there[name] for name in ("gate", *seen)})
    for name in truth.props.keys() - set(seen):
        pose, covariance = placed[name]
        off = np.hypot(*(pose - there[name][0])[:2])
        assert off < 0.1 and off < 2.0 * spread(covariance) < 0.4
        assert np.hypot(*(blind[name][0] - there[name][0])[:2]) > 0.4
        assert abs(pose[2] - there[name][0][2]) < 0.05
        assert abs(wrap(pose[3] - there[name][0][3])) < 0.04


def test_a_crate_that_seems_to_be_turned_round_still_places_the_others(tmp_path):
    course, start = load(tmp_path, CRATES), np.array([2.0, 0.0, 0.3])
    seen = {name: put(course, name, start) for name in ("gate", "bin_SURVEY_1")}
    seen["bin_SURVEY_1"][0][3] += np.pi
    placed, _ = course.place(seen)
    for name in ("bin_SURVEY_2", "bin_SEARCH_1"):
        assert np.hypot(*(placed[name][0] - put(course, name, start)[0])[:2]) < 0.1


def test_two_crates_that_have_each_others_names_leave_the_others_a_yaw(tmp_path):
    """Until a third one tells, the first keeps the name that it got when it was alone."""
    course, start = load(tmp_path, CRATES), np.array([2.0, 0.0, 0.3])
    names = ("gate", "bin_SURVEY_1", "bin_SURVEY_2")
    gate, one, two = (put(course, name, start, sigma=0.03, yaw_sigma=2.0) for name in names)
    placed, _ = course.place({"gate": gate, "bin_SURVEY_1": two, "bin_SURVEY_2": one})
    assert all(np.linalg.eigvalsh(covariance).min() > 0.0 for _, covariance in placed.values())


def test_a_run_keeps_the_maps_yaw_of_what_it_did_not_see_turned(tmp_path):
    """A crate alone has the lane's, as nobody can tell it. The next run places them all by that."""
    course = load(tmp_path, CRATES)
    known, guessed = (put(course, "bin_SURVEY_1", (0, 0, 0), yaw_sigma=s) for s in (0.1, 2.0))
    for pose, _ in (known, guessed):
        pose[3] = 0.0
    assert course.corrected({"bin_SURVEY_1": known}, 0.3).props["bin_SURVEY_1"][3] == 0.0
    yaw = course.corrected({"bin_SURVEY_1": guessed}, 0.3).props["bin_SURVEY_1"][3]
    assert abs(wrap(yaw - 0.4)) < 0.05


def four_crates(said: float = 0.7) -> dict[str, np.ndarray]:
    """In their places and as high as drawn, standing at 0.7 rad, whatever yaw the map ``said``."""
    props = {}
    for role in GAME.roles:
        for n, crate in enumerate(c for c in GAME.crates if GAME.role_of[c.art] == role):
            x, y = rot_z(0.7)[:2, :2] @ crate.at + (9.0, 2.0)
            props[f"bin_{role}_{n + 1}"] = np.array([x, y, crate.rim - 2.1, said])
    return props


def exchange(props: dict[str, np.ndarray], one: str, other: str, numbers: int) -> None:
    """The first so many of their numbers."""
    a, b = props[one], props[other]
    a[:numbers], b[:numbers] = b[:numbers].copy(), a[:numbers].copy()


@pytest.mark.parametrize("wrong", [0.0, 0.3, 1.4, -1.4])
def test_crates_are_turned_as_they_stand(wrong):
    """Whatever yaw is written beside them, but for which end is which."""
    props = four_crates(0.7 + wrong) | {"octagon": np.array([12.0, 0.0, 0.0, 0.3])}
    course, doubt = CourseMap(dict(props), 0.5).with_crates_turned(GAME)
    assert not course.unturned and ("turned by 80 deg" in doubt) == (abs(wrong) > 1.0)
    for name, pose in course.props.items():
        yaw = 0.7 if name.startswith("bin_") else 0.3
        np.testing.assert_allclose(pose, [*props[name][:3], yaw], atol=1e-6)
    # Those that were all given one place, or that are alone, say nothing of it
    for name in four_crates():
        props[name][:2] = 9.0, 2.0
    for some in (props, {"bin_SURVEY_1": props["bin_SURVEY_1"]}):
        course, doubt = CourseMap(dict(some), 0.5).with_crates_turned(GAME)
        assert not doubt and not course.unturned
        assert course.props["bin_SURVEY_1"][3] == 0.7 + wrong


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("wrong", [1.7, -2.4, np.pi])
def test_a_yaw_that_has_the_crates_the_wrong_way_round_is_not_believed(wrong, flat):
    """Half of those that somebody copied are more than a quarter of a turn off."""
    props = four_crates(0.7 + wrong)
    for pose in props.values():
        pose[2] = -1.3 if flat else pose[2]
    course, doubt = CourseMap(props, 0.5).with_crates_turned(GAME)
    assert course.unturned == props.keys() and "cameras have to tell" in doubt


@pytest.mark.parametrize("measured", [True, False])
def test_crates_that_have_each_others_names(measured):
    """A run may call them so, and then their heights go with their places. A crew that copied the heights
    beside the names has either those wrong or the yaw."""
    props = four_crates()
    exchange(props, "bin_SURVEY_1", "bin_SURVEY_2", 3 if measured else 2)
    course, doubt = CourseMap(props, 0.5).with_crates_turned(GAME)
    assert bool(course.unturned) == bool(doubt) == (not measured)
    assert all(abs(wrap(pose[3] - 0.7)) < 0.02 for pose in course.props.values()) or not measured


def test_roles_that_contradict_each_other_leave_the_crates_as_they_are():
    """Their mean would be anything."""
    props = four_crates(1.0)
    exchange(props, "bin_SURVEY_2", "bin_SEARCH_1", 2)
    course, doubt = CourseMap(props, 0.5).with_crates_turned(GAME)
    assert "contradicts" in doubt and not course.unturned
    assert all(pose[3] == 1.0 for pose in course.props.values())


def test_what_nobody_saw_turned_has_no_yaw_in_a_map(tmp_path):
    """The next run took the guess for a fact: it dropped one marker of eight beside its crate."""
    seen = {
        name: (np.array([*at, -1.4, 0.0]), np.diag([0.01, 0.01, 0.01, 4.0]))
        for name, at in (("bin_SURVEY_1", (9.0, 2.0)), ("octagon", (14.0, -2.0)))
    }
    first = replace(CourseMap({}, 0.3).corrected(seen, 0.3), gate=np.array([4.0, 0.0, 0.0]))
    assert not any("yaw" in first.to_dict()["props"][name] for name in seen)
    course, doubt = load(tmp_path, yaml.safe_dump(first.to_dict())).with_crates_turned(GAME)
    assert course.unturned == seen.keys() and not doubt
    assert course.corrected({}, 0.3).unturned == seen.keys()
    # Seen again, and how they are turned as well, they do not turn the map by that
    start = np.array([0.0, 0.0, 0.0, 0.2]), np.diag([0.1, 0.1, 0.1, 0.03])
    again = {name: put(course, name, (3.92, 0.79, 0.2)) for name in seen}
    for pose, _ in again.values():
        pose[3] += 2.0
    placed, _ = course.place(again, start)
    assert abs(wrap(placed["gate"][0][3] - 0.2)) < 0.05
    assert all(placed[name][1][3, 3] > 1.0 for name in seen)
    # The next map has it
    told = course.corrected(
        {name: (pose, 0.01 * np.eye(4)) for name, (pose, _) in seen.items()}, 0.3
    )
    assert not told.unturned


def test_one_false_prop_does_not_make_a_map_doubtful(tmp_path):
    course, at = load(tmp_path), (5.0, -1.0, 0.7)
    seen = {name: put(course, name, at) for name in ("gate", "path_1", "slalom_1")}
    false = put(course, "torpedo_board", at)
    false[0][:2] += (4.0, -3.0)
    placed, off = course.place(seen | {"torpedo_board": false})
    assert off["torpedo"] > 5.0
    assert said(placed) < 1.3 * said(course.place(seen)[0])
