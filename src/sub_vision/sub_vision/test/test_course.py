import numpy as np
import pytest
import yaml

from sub_vision.course import CourseMap
from sub_vision.pose import rot_z, wrap

TEXT = """
gate: {x: 4.0, y: 0.5, yaw: 0.1}
sigma: 0.5
props:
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
    placed = course.place({"gate": put(course, "gate", at)})
    assert set(placed) == set(course.props)
    for name, (pose, covariance) in placed.items():
        np.testing.assert_allclose(pose, put(course, name, at)[0], atol=1e-9)
        assert covariance[0, 0] >= course.sigma**2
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
    alone = course.place({"gate": gate})["octagon"]
    placed = course.place(seen)["octagon"]
    assert np.hypot(*(alone[0] - truth)[:2]) > 1.0 > 0.6 > np.hypot(*(placed[0] - truth)[:2])
    assert np.trace(placed[1]) < np.trace(alone[1])


def test_without_yaws_two_places_turn_it(tmp_path):
    course, at = load(tmp_path), (5.0, -1.0, 2.5)
    seen = {name: put(course, name, at, yaw_sigma=2.0) for name in ("gate", "torpedo_board")}
    np.testing.assert_allclose(
        course.place(seen)["octagon"][0][:2], put(course, "octagon", at)[0][:2], atol=0.02
    )
    assert course.place({"gate": seen["gate"]}) == {}
    assert course.place({}) == {} and course.place({"pinger": seen["gate"]}) == {}


def test_a_wrong_prop_does_not_drag_the_map_along(tmp_path):
    course, at = load(tmp_path), (5.0, -1.0, 0.7)
    seen = {name: put(course, name, at) for name in ("gate", "slalom_1", "octagon")}
    wrong = put(course, "torpedo_board", at)
    wrong[0][:2] += (5.0, -4.0)
    placed = course.place(seen | {"torpedo_board": wrong})
    assert np.hypot(*(placed["torpedo_board"][0] - put(course, "torpedo_board", at)[0])[:2]) < 0.6


def test_the_gate_is_expected_where_the_start_heading_says(tmp_path):
    course = load(tmp_path)
    pose, covariance = course.gate_at(np.array([1.0, 2.0, 0.0]), np.pi / 2)
    np.testing.assert_allclose(pose[[0, 1, 3]], [1.0 - 0.5, 2.0 + 4.0, np.pi / 2 + 0.1], atol=1e-12)
    assert covariance[0, 0] > course.sigma**2
