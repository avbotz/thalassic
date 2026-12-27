"""The course maps that a run writes, and what becomes of a map that turns out to be another
course's."""

import math

import numpy as np
import pytest
import yaml
from pool import DOWN, FRONT, GAME, MAPPED, PLACES, Course
from swim import Odometry, Swim

from sub_vision.course import CourseMap
from sub_vision.drift import GYRO_DRIFT, GYRO_SCALE
from sub_vision.perception import Perception


def save(swim: Swim, tmp_path) -> CourseMap:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(swim.perception.course_map()))
    return CourseMap.load(path)


def test_the_next_run_finds_everything_where_the_last_one_saw_it(tmp_path):
    """Though odometry had drifted by metres when the gate was seen again on the way home, and the
    crew was wrong about where that is."""
    course = Course(left="SEARCH", seed=6)
    swim = Swim(course, odometry=Odometry(GYRO_SCALE, GYRO_DRIFT), seed=6)
    with pytest.raises(ValueError, match="no gate"):
        swim.perception.course_map()
    swim.swim(*course.way("gate", "slalom"), cameras=[FRONT])
    swim.perception.set_start_heading(math.pi)
    swim.away(400.0, 4.0)
    swim.report = lambda _, found: [d for d in found if d.label == "gate"]
    swim.swim(
        course.near("gate", 6.0, 0.5, math.pi),
        course.near("gate", 1.6, 0.5, math.pi),
        cameras=[FRONT],
    )
    assert swim.off("slalom_1") > 0.8
    saved = save(swim, tmp_path)
    assert saved.left_role == "SEARCH"

    again = Swim(course, known=saved, heading=course.bearing)
    again.swim((0.0, 0.0, -1.1, 0.0), (0.1, 0.0, -1.1, 0.0), cameras=[DOWN])
    assert {"gate", "path_1", "slalom_1", "slalom_3"} <= again.props.keys() and not again.seen()
    assert again.props["gate"].labels == {"left_role": "SEARCH"}
    assert all(again.off(name) < 0.3 for name in ("gate", "path_1", "slalom_1"))
    assert again.perception.course_map() == saved.to_dict()  # it saw nothing that it could add


def test_a_run_makes_a_map_neither_surer_nor_less_sure_of_what_nobody_saw(tmp_path):
    course, doubts = Course(seed=6), []
    known = course.measured(sigma=0.7)
    for _ in range(3):
        swim = Swim(course, known=known, heading=course.bearing, seed=6)
        swim.swim(*course.way("gate"), course.near("slalom_1", -1.0, 0.7), cameras=[FRONT])
        assert "octagon" not in swim.seen()
        doubts.append(math.sqrt(np.trace(swim.props["octagon"].covariance[:2, :2])))
        known = save(swim, tmp_path)
        assert known.props.keys() == MAPPED - {"gate"}
        assert known.sigma_of("slalom_1") < 0.45 < 0.7 <= known.sigma_of("octagon")
    assert np.ptp(doubts) < 0.2 and doubts[2] == pytest.approx(doubts[1], abs=0.03)


WRONG = {"path_1": (0.5, 1.8), "slalom": (0.8, -2.2), "bin": (-3.0, 9.0), "path_2": (2.0, 2.5)}
WRONG |= {"torpedo": (-6.0, -7.0), "octagon": (5.0, 7.0), "table": (5.0, 7.0)}


@pytest.mark.parametrize(
    "moved", [WRONG, {"path_2": (3.0, 3.0)}], ids=["everything", "one of them"]
)
def test_another_courses_map_is_found_out_and_a_right_one_is_not(moved):
    course = Course(seed=4)
    known, is_wrong = course.measured(), moved is WRONG
    for start, by in moved.items():
        for name in (name for name in known.props if name.startswith(start)):
            known.props[name][:2] += by
    swim = Swim(course, known=known, heading=course.bearing)
    swim.surest = None
    swim.swim(*course.way("gate", "slalom", "path_2", "torpedo_board"), cameras=[FRONT])
    assert swim.perception.map_refuted == is_wrong
    assert {"slalom_1", "torpedo_board"} <= swim.seen() and swim.off("torpedo_board") < 0.2
    assert ("octagon" in swim.props) != is_wrong or "octagon" in swim.seen()
    swim.perception.reset()  # the next run may be on that course
    assert not swim.perception.map_refuted


# --- The crates, which are four on a map and one on the drawing


@pytest.mark.parametrize(
    "said", [None, 0.3, math.pi], ids=["nothing", "a little off", "turned round"]
)
def test_crates_are_turned_as_they_stand_whatever_yaw_the_map_says(tmp_path, said):
    course = Course(seed=12)
    known = course.measured(off=0.0).to_dict()
    for name, place in known["props"].items():
        if name.startswith("bin_"):
            right = place.pop("yaw")
            place |= {} if said is None else {"yaw": right + said}
    path = tmp_path / "course.yaml"
    path.write_text(yaml.safe_dump(known))
    perception = Perception(GAME, CourseMap.load(path))
    perception.set_start_heading(course.bearing)
    placed = {p.name: p.pose for p in perception.props()}
    for name in (name for name in placed if name.startswith("bin_")):
        off = placed[name] - course.poses[name]
        assert np.abs([*off[:2], math.remainder(off[3], math.tau)]).max() < 0.02, name


def test_a_crate_whose_twin_is_not_on_the_map_keeps_its_name():
    course = Course({name: PLACES[name] for name in ("gate", "bins")}, seed=12)
    known = course.measured(off=0.0)
    for name in ("bin_SURVEY_2", "bin_SEARCH_1", "bin_SEARCH_2"):
        del known.props[name]
    swim = Swim(course, known=known, heading=course.bearing, seed=12)
    swim.surest = None
    crate = course.poses["bin_SURVEY_1"]
    swim.report = lambda view, found: [d for d in found if d.label == "fire"][:1]
    swim.swim((*crate[:2], -0.65, 0.0), (crate[0], crate[1] + 0.1, -0.65, 0.0, 6.0), cameras=[DOWN])
    assert swim.seen() == {"bin_SURVEY_1"}
