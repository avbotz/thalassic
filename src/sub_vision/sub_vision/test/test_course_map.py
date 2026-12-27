"""What a course map adds: props that nobody has seen, and which of those seen are ours. ``Swim``
checks what only the map tells as well: that is no farther off than it says, if the map is right."""

import math

import numpy as np
import pytest
import yaml
from pool import DOWN, FRONT, GAME, MAPPED, PLACES, Course, Errors, turned
from swim import Swim

from sub_vision.course import CourseMap
from sub_vision.perception import Perception


@pytest.mark.parametrize("seed", range(2))
def test_the_map_places_what_nobody_has_seen(seed):
    """From the release on, if somebody says where the gate is, and better the more was seen."""
    course = Course(turned_by=2.0 * seed, seed=seed)
    swim = Swim(course, known=course.measured(seed=seed), heading=course.bearing, seed=seed)
    assert Perception(GAME, course.measured()).props() == []
    placed = {p.name: p for p in swim.perception.props()}
    assert placed.keys() == MAPPED and not any(p.times_seen for p in placed.values())
    before = placed["octagon"].covariance
    swim.swim(*course.way("gate"), course.near("slalom_1", 0.5, 0.76), cameras=[FRONT])
    assert swim.props.keys() == MAPPED and {"gate", "slalom_1", "path_1"} <= swim.seen()
    unseen = {"torpedo_board", "octagon", "table"}
    assert not unseen & swim.seen() and all(swim.off(name) < 1.5 for name in unseen)
    assert np.trace(swim.props["octagon"].covariance[:2, :2]) < 0.5 * np.trace(before[:2, :2])


def test_a_map_from_the_courses_other_end():
    """The gate is beyond everything else and shows its blank side, and the way leads through it
    from there. What is which only the map knows."""
    places = {
        "gate": (15.0, 0.0, math.pi),
        "slalom_1": (11.0, 0.3, math.pi),
        "slalom_2": (9.0, -0.7, math.pi),
        "slalom_3": (7.0, 0.0, math.pi),
        "octagon": (4.0, 4.0, 0.3),
    }
    course = Course(places, seed=17)
    for name in places.keys() - {"octagon"}:
        course.poses[name][3] = 0.0  # both ways through look the same
    swim = Swim(course, known=course.measured(), heading=course.bearing, seed=17)
    way = [
        (0, 0, -1, 1.2),
        (1.5, 2.5, -1, 0.5),
        (4, 1, -1.1, 0),
        (6, 1, -1.1, 0),
        (12.5, 0.8, -1.1, 0),
    ]
    swim.swim(*way, (16.0, 0.7, -1.1, 0.0), cameras=[FRONT])
    assert {"gate", "octagon", "slalom_1", "slalom_2", "slalom_3"} <= swim.seen()
    assert "left_panel" not in swim.props["gate"].labels


def test_the_board_alone_puts_the_map_right():
    """The networks of 2026 do not recognize the gate, and the crew is wrong about where it is by
    nine degrees: that turns everything around the release until one thing far away is seen."""
    course = Course()
    swim = Swim(course, known=course.measured(), heading=course.bearing + math.radians(9.0))
    swim.surest = 15.0  # nobody told of the 9 degrees
    swim.report = lambda _, found: [d for d in found if d.label == "opening" or d.label == "fire"]
    others = ("gate", "slalom_1", "bin_SURVEY_1", "octagon")
    swim.swim(course.near("gate", -4.0, 0.0), course.near("gate", -3.8, 0.0), cameras=[FRONT])
    before = sum(swim.off(name) for name in others)
    near = course.near
    swim.swim(
        near("torpedo_board", -3.6, 0.3),
        near("torpedo_board", -2.0, 0.0),
        speed=0.3,
        cameras=[FRONT],
    )
    assert swim.seen() >= {"torpedo_board"} and swim.off("gate") < 0.5
    assert sum(swim.off(name) for name in others) < 0.5 * before


def test_of_two_boards_the_maps_is_ours_though_the_other_is_nearer():
    places = {"gate": PLACES["gate"], "torpedo_board": (12.0, 7.5, 0.6)}
    course, other = Course(places), Course({"torpedo_board": (10.0, 0.5, 0.0)}, seed=9)
    way = [*course.way("gate"), (7.5, 0.5, -1.2, 0.0), (8.0, 4.0, -1.2, 0.8), (9.5, 6.0, -1.2, 0.6)]
    swim = Swim(course, other, known=course.measured(), heading=course.bearing)
    swim.swim(*way, cameras=[FRONT])
    assert "torpedo_board" in swim.seen()
    # Without the map it is the one in our lane
    swim = Swim(course, other, heading=course.bearing)
    swim.surest = None
    swim.swim(*way, cameras=[FRONT])
    assert swim.off("torpedo_board") > 5.0


def test_what_the_map_has_there_is_believed_sooner_and_for_longer():
    """A row that a network finds in one picture of ten."""
    course, perfect = Course(), Errors(miss=0.0, false=0.0)
    way = [course.near("slalom_1", -4.5, 0.3), course.near("slalom_1", -3.2, 0.3)]
    seen = {}
    for known in (None, course.measured()):
        swim = Swim(course, known=known, heading=course.bearing, errors=perfect)
        swim.report = lambda view, found: found if round(view.stamp * 8) % 10 == 0 else []
        steps = swim.to(way[0], (*way[1], 14.0), rate=8.0, cameras=[FRONT])
        seen[known is not None] = [swim.time for props in steps if "slalom_1" in swim.seen()]
    assert len(seen[False]) < 0.2 * len(seen[True]) and seen[True][-1] > 13.0
    # And there, too, it is given up if it is not found any more
    swim.report = lambda *_: []
    swim.swim(way[1], (*way[1], 25.0), cameras=[FRONT])
    assert "slalom_1" not in swim.seen() and "slalom_1" in swim.props


# --- Which crate is which only the map can tell


@pytest.mark.parametrize("name", ["bin_SURVEY_1", "bin_SEARCH_2"])
def test_a_lone_crate_has_the_name_that_the_map_means_and_places_the_others(name):
    """By its height: the map is so far off that its twin seems to be nearer."""
    course = Course({"gate": PLACES["gate"], "bins": PLACES["bins"]}, seed=12)
    known, crate = course.measured(), course.poses[name]
    twin = f"{name[:-1]}{3 - int(name[-1])}"
    towards = turned(crate[:3] - course.poses[twin][:3], -course.poses["gate"][3])[:2]
    for pose in (pose for n, pose in known.props.items() if n.startswith("bin_")):
        pose[:2] += 0.55 * towards / np.hypot(*towards)
    swim = Swim(course, known=known, heading=course.bearing, errors=Errors(false=0.0), seed=12)
    swim.surest = None

    def right_below(view, found):
        """Of the role's two pictures only the one below the camera."""
        ours = [d for d in found if GAME.role_of[d.label] in name]
        middle = np.array(view.size) / 2
        return sorted(ours, key=lambda d: math.dist((d.box[:2] + d.box[2:]) / 2, middle))[:1]

    swim.report = right_below
    x, y = crate[:2]
    swim.swim(
        (x - 0.1, y, -0.65, 0),
        (x + 0.35, y, -0.65, 0),
        (x, y + 0.3, -0.65, 0),
        speed=0.3,
        cameras=[DOWN],
    )
    assert swim.seen() == {name} and swim.off(name) < 0.1
    others = [n for n in course.poses if n.startswith("bin_") and n != name]
    assert all(swim.off(n) < 0.25 for n in others)
    assert "which" not in swim.props[name].labels  # a guess all the same
    swim.report = lambda _, found: found
    swim.swim(*course.way("gate", "bins")[2:], cameras=[DOWN])
    assert all(
        swim.props[n].labels == {"which": "known"} and swim.off(n) < 0.05 for n in (name, *others)
    )


def test_two_crates_tell_where_all_four_are_if_a_map_says_how_they_are_turned():
    """Seen from one place, where nobody knows their heights."""
    course, known = Course({name: PLACES[name] for name in ("gate", "bins")}, seed=12), {}
    unseen = {"bin_SURVEY_2", "bin_SEARCH_2"}
    course.things = [thing for thing in course.things if thing.prop not in unseen]
    x, y = (course.poses["bin_SURVEY_1"] + course.poses["bin_SEARCH_1"])[:2] / 2
    above = (x + 0.23, y - 0.08, -0.65, 0.0)  # the camera is behind the vehicle's middle
    for mapped in (None, course.measured()):
        swim = Swim(course, known=mapped, errors=Errors(false=0.0), seed=12)
        swim.perception.set_start_heading(course.bearing)
        swim.swim(above, (*above, 6.0), cameras=[DOWN])
        crates = [name for name in swim.props if swim.props[name].labels.get("which") == "known"]
        known[mapped is not None] = len(crates)
        assert all(swim.off(name) < 0.1 for name in crates)
    assert known == {False: 0, True: 4}


# --- The file

WRONG_FILES = {
    "missing key 'props'": "sigma: 0.5",
    "sigma must be positive": "{sigma: .nan, props: {}}",
    "not a course map": "- 1",
    "gate has no z, yaw": "{sigma: 1, props: {gate: {x: 1, y: 2}}}",
    "could not convert": "{sigma: 1, props: {table: {x: 1, y: 2, z: a, yaw: 0}}}",
    "table is not finite": "{sigma: 1, props: {table: {x: 1, y: 2, z: .inf, yaw: 0}}}",
    "unknown roll": "{sigma: 1, props: {table: {x: 1, y: 2, z: 0, yaw: 0, roll: 1}}}",
    "unknown sigmas": "{sigma: 1, sigmas: 1, props: {}}",
    "table's sigma must be": "{sigma: 1, props: {table: {x: 1, y: 2, z: 0, yaw: 0, sigma: 0}}}",
    "expected the node content": "sigma: [",
    "slalom_9": "{sigma: 1, props: {slalom_9: {x: 1, y: 2, z: 0, yaw: 0}}}",
    "left_role": "{sigma: 1, left_role: LEFT, props: {}}",
}


@pytest.mark.parametrize("says", WRONG_FILES)
def test_a_mistake_in_a_map_is_named(tmp_path, says):
    path = tmp_path / "course.yaml"
    path.write_text(WRONG_FILES[says])
    with pytest.raises(ValueError, match=says):
        Perception(GAME, CourseMap.load(path))


def test_a_map_is_read_as_it_was_written(tmp_path):
    known = Course().measured()
    known.sigmas["path_1"] = 0.3
    path = tmp_path / "course.yaml"
    path.write_text(yaml.safe_dump(known.to_dict()))
    again = CourseMap.load(path)
    assert (again.sigma, again.sigmas, again.left_role) == (known.sigma, {"path_1": 0.3}, None)
    np.testing.assert_allclose(again.gate, known.gate, atol=1e-3)
    assert again.props.keys() == known.props.keys()
    for name, pose in known.props.items():
        np.testing.assert_allclose(again.props[name], pose, atol=1e-3)
