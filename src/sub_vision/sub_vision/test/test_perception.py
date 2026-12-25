"""What missions see: which props are published, when, and under what name."""

import math
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import yaml
from bench import (
    COURSE,
    GAME,
    MATRIX,
    NEIGHBOUR,
    REACH,
    SIZE,
    Bench,
    Course,
    Noise,
    Odometry,
    error,
    near,
    waypoints,
)

from sub_vision.course import CourseMap
from sub_vision.detection import LABELS, Detection, View
from sub_vision.perception import Perception
from sub_vision.pose import relative, rot_z, spread, wrap

LENS = MATRIX["front"], np.zeros(5), SIZE["front"]
AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # the front camera's axes
GATES = tuple(GAME.art["gate"])  # its pictures
START = (0.0, 0.0, -1.1, 0.0)
TO_THE_GATE = [START, near("gate", -2.6, 0.2, z=-1.1)]


def drive(perception, courses, way, noise=None, seed=0, until=None, **options):
    """Feeds the frames along ``way``; yields the props after each, by name, and the view."""
    bench = courses if isinstance(courses, Bench) else Bench(courses, noise, seed)
    options = {"rate": 8.0, "speed": 0.5} | options
    for view, detections, _ in bench.drive(way, **options):
        perception.process(view, detections)
        yield {p.name: p for p in perception.props()}, view
        if until is not None and until(perception):
            return


def last(steps):
    *_, (props, view) = steps
    return props, view


def elsewhere(perception, start: float, seconds: int, at=(20.0, 0.0, -1.0), turns=4.0) -> float:
    """The vehicle stands there meanwhile and turns, and no network looks. Returns when that ends."""
    for i in range(seconds):
        turned = rot_z(2.0 * np.pi * turns * i / seconds)
        view = View("front", start + i, turned @ AHEAD, np.array(at), *LENS)
        perception.process(view, [], None, frozenset())
    return start + seconds


def off(prop, course) -> float:
    """Metres sideways."""
    return float(np.hypot(*error(prop.pose, course.props[prop.name].pose)[:2]))


def test_the_whole_course_with_others_on_both_sides():
    """Every prop is found under its name, where it is, and none of the neighbours' is taken for
    ours."""
    course = Course(seed=1, layout="v2")
    courses = [course, Course(side=NEIGHBOUR, seed=50), Course(side=-NEIGHBOUR, seed=51)]
    route = [
        *TO_THE_GATE,
        near("gate", 1.0, 0.75),
        *waypoints("slalom_1", (-1.8, 0.76), (0.5, 0.76)),
        near("slalom_2", 0.5, 0.76),
        near("slalom_3", 0.6, 0.76),
        near("path_2", 0.3, 0.0, z=-0.65),
        *waypoints("bins", (-1.0, -0.2), (0.4, -0.2), (0.3, 0.4), (-0.2, 0.2), z=-0.65),
        *waypoints("torpedo_board", (-3.5, 0.3), (-1.6, 0.0)),
        near("octagon", -2.2, 0.2, z=-0.95),
        *waypoints("octagon", *((0.2, 0.0, yaw) for yaw in (0.0, 3.14, 6.28)), z=-0.6),
    ]
    perception, wrong = Perception(GAME), []
    options = {"rate": 5.0, "turn": 0.7, "cameras": ("front", "down")}
    for props, _ in drive(perception, courses, route, **options):
        props.pop("maybe_bin", None)
        wrong += [(p.name, off(p, course)) for p in props.values() if off(p, course) > 0.6]
    assert not wrong
    assert set(props) == set(GAME.prop_names())
    for name, prop in props.items():
        assert off(prop, course) < 0.12, name
        assert abs(error(prop.pose, course.props[name].pose)[2]) < 0.05, name
    turned = {
        n
        for n in props
        if n.startswith(("gate", "path", "slalom", "bin", "torpedo", "opening", "table", "image"))
    }
    for name in turned:
        assert abs(error(props[name].pose, course.props[name].pose)[3]) < 0.12, name
    assert (
        props["gate"].labels["left_panel"] == "SURVEY"
        and props["gate"].labels["right_panel"] == "SEARCH"
    )
    assert (
        props["torpedo_board"].labels["layout"] == "v2"
        and props["octagon"].labels["yaw"] == "known"
    )
    assert len({p.id for n, p in props.items() if n.startswith("bin_")}) == 4


@pytest.mark.parametrize("seconds", [0.5, 2.0])
def test_a_short_false_gate_is_never_published(seconds):
    course, perception = Course(), Perception(GAME)
    bench = Bench([course])
    bench.add_false("gate", (3.0, 1.0, -0.9), (2.4, 1.3), 1.0, 1.0 + seconds)
    gates = [props["gate"] for props, _ in drive(perception, bench, TO_THE_GATE) if "gate" in props]
    assert gates and all(off(g, course) < 0.3 for g in gates)


def look(perception, view, seconds, looked_for=None):
    """Nothing is found for so long. Returns the last view and the props."""
    for _ in range(int(seconds * 8)):
        view = replace(view, stamp=view.stamp + 0.125)
        perception.process(view, [], None, looked_for)
    return view, {p.name: p for p in perception.props()}


def test_what_is_not_where_it_should_be_is_dropped_after_a_second():
    course, perception = Course(), Perception(GAME)
    way = [near("torpedo_board", -3.6, 0.3), near("torpedo_board", -2.4, 0.0)]
    before, view = last(drive(perception, [course], way, speed=0.3))
    # Only what was looked for can be missing
    view, props = look(perception, view, 5.0, frozenset({"red_pole", "white_pole"}))
    assert "torpedo_board" in props
    view, props = look(perception, view, 0.75)
    assert "torpedo_board" in props
    view, props = look(perception, view, 0.5)
    assert "torpedo_board" not in props
    # It was there after all
    bench = Bench([course], Noise(miss=0.0, false=0.0))
    after, _ = last(drive(perception, bench, [way[1], (*way[1], 1.0)], start=view.stamp + 0.1))
    assert after["torpedo_board"].id == before["torpedo_board"].id


def test_what_is_not_there_is_dropped_however_long_ago_it_was_seen():
    """A lamp that was taken for one of the octagon's pictures: the mission goes there minutes later."""
    course, perception = Course({"gate": COURSE["gate"]}), Perception(GAME)
    bench = Bench([course], Noise(false=0.0))
    bench.add_false("sos", (13.0, 1.0, -0.2), (0.28, 0.28), until=20.0)
    way = [(9.0, 0.6, -0.6, 0.1), (10.0, 0.8, -0.6, 0.1)]
    props, view = last(drive(perception, bench, way, speed=0.1))
    assert "octagon" in props
    now = elsewhere(perception, view.stamp + 1.0, 400, at=(3.0, -6.0, -1.0))
    [octagon] = [p for p in perception.props() if p.name == "octagon"]
    assert spread(octagon.covariance) > 0.8
    props, _ = last(drive(perception, bench, [way[1], (*way[1], 3.0)], start=now))
    assert "octagon" not in props


def test_the_only_gate_stays_though_it_is_often_missed():
    course, perception = Course(), Perception(GAME)
    _, view = last(drive(perception, [course], [START, near("gate", -3.4, 0.1, z=-1.0)]))
    view, props = look(perception, view, 10.0)
    assert "gate" in props


def test_a_false_gate_gives_way_to_the_real_one():
    """It was seen first, and for long."""
    course, perception = Course({"gate": (6.5, -0.5, 0.0)}), Perception(GAME)
    bench = Bench([course], Noise(false=0.0))
    bench.add_false("gate", (4.0, 3.0, -0.9), (2.9, 1.5), 0.0, 6.0)
    way = [
        (0.0, 0.0, -1.1, 0.9),
        (0.0, 0.0, -1.1, 0.9, 4.0),
        (0.0, 0.0, -1.1, 0.2),
        (0.0, 0.3, -1.1, 0.2, 12.0),
    ]
    gates = [(view.stamp, props.get("gate")) for props, view in drive(perception, bench, way)]
    assert next(g for stamp, g in gates if stamp > 3.5).pose[1] > 2.0
    assert off(gates[-1][1], course) < 0.3
    assert sum(a[1].id != b[1].id for a, b in pairwise(g for g in gates if g[1] is not None)) == 1


@pytest.mark.parametrize("start", [14.0, 11.0])
@pytest.mark.parametrize("approach", ["A", "B"])
def test_the_released_models_own_detections(approach, start):
    """What gate_pose made of renders of the simulator's gate, every half metre on the way in.
    Beyond 10 m it is up to 4 m and 49 degrees off."""
    recorded = np.load(Path(__file__).parent / "gate_pose_approaches.npz")
    perception, rng = Perception(GAME, gate_within=20.0), np.random.default_rng(0)
    there, stamp, matrix = np.array([14.5, 0.0, -0.25]), 0.0, MATRIX["front"]
    ahead = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    published = []
    for name, gate, keypoints, score in zip(
        *(recorded[k] for k in ("approach", "gate", "keypoints", "score")), strict=True
    ):
        if name != approach or gate[0] > start:
            continue
        turn = rot_z(-gate[3])
        for _ in range(8):
            stamp += 0.125
            found = []
            if score > 0.0:
                points = keypoints.astype(float) + rng.normal(size=(12, 3)) * (1.0, 1.0, 0.0)
                box = np.array([*points[:, :2].min(axis=0), *points[:, :2].max(axis=0)])
                found = [Detection("gate", float(score), box, points)]
            perception.process(
                View(
                    "front",
                    stamp,
                    turn @ ahead,
                    there - turn @ gate[:3],
                    matrix,
                    np.zeros(5),
                    (1920, 1080),
                ),
                found,
            )
            published += [p for p in perception.props() if p.name == "gate"]
    truth = np.array([*there, 0.0])
    assert len({p.id for p in published}) == 1 and len(perception._gates.tracks) == 1
    for prop in published:
        sigma = np.sqrt(np.diag(prop.covariance))
        assert (np.abs(error(prop.pose, truth)) < 3.0 * sigma + 0.05).all() and sigma[0] < 0.7
    end = error(published[-1].pose, truth)
    assert np.hypot(*end[:2]) < 0.06 and abs(end[3]) < np.radians(2.0)


def test_from_far_away_the_released_model_leaves_no_ghost(monkeypatch):
    """Beyond 10 m it puts the gate up to 2 m too near and turns it by 30 degrees."""
    monkeypatch.setitem(REACH, "gate", 17.0)
    course = Course({"gate": (15.5, -0.4, 0.1)})
    perception = Perception(GAME, gate_within=20.0)
    for props, _ in drive(
        perception, [course], [START, (12.9, 0.2, -1.1, 0.1)], Noise(far=0.13), rate=6.0, speed=0.7
    ):
        assert len(perception._gates.tracks) <= 1
        if "gate" in props:
            sigma = np.sqrt(np.diag(props["gate"].covariance))
            assert (
                np.abs(error(props["gate"].pose, course.props["gate"].pose)) < 4.0 * sigma + 0.05
            ).all()
    assert off(props["gate"], course) < 0.15


def test_the_next_courses_gate_is_not_ours():
    """It is in view from the dock before ours is."""
    ours = {"gate": (0.5, -5.0, -1.57)}
    other = Course({"gate": (9.5, 1.0, 0.0)}, seed=3)
    perception = Perception(GAME)
    props, _ = last(
        drive(
            perception,
            [Course(ours), other],
            [START, (1.0, 0.0, -1.1, 0.05), (1.0, 0.0, -1.1, 0.1, 3.0)],
        )
    )
    assert perception._gates.tracks and "gate" not in props
    # With the coin flip known, neither is one that is near but in the wrong direction
    perception = Perception(GAME)
    perception.set_start_heading(-1.57)
    props, _ = last(
        drive(
            perception,
            [Course(ours), Course({"gate": (5.0, 0.5, 0.0)})],
            [START, (1.0, 0.0, -1.1, 0.0)],
            turn=0.7,
        )
    )
    assert perception._gates.tracks and "gate" not in props


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("wrong", [np.pi, np.pi / 2.0])
def test_a_gate_in_view_is_ours_whatever_was_typed_in(mapped, wrong):
    """Heads left for heads right, or the last run's coin: a turn on the spot finds it."""
    course = Course({"gate": (3.8, 0.4, 0.1), "octagon": (15.0, 3.0, 0.0)}, seed=4)
    perception = Perception(GAME, a_map(course) if mapped else None)
    perception.set_start_heading(wrong)
    # What the mission does: it dives and turns to where the gate should be, waits, and looks around
    turned = [(0.0, 0.0, -1.1, wrong + turn) for turn in (0.0, 2.1, 4.2, 6.3, 8.4)]
    way = [START, (*START[:3], wrong), (*START[:3], wrong, 4.0), *turned]
    props, _ = last(drive(perception, [course], way, turn=0.5))
    assert props["gate"].times_seen > 5 and off(props["gate"], course) < 0.2
    if mapped:  # and the map is laid by it
        assert off(props["octagon"], course) < 1.5


def test_a_gate_farther_away_than_the_maps_is_not_ours():
    """No network finds ours, but one sees a gate in the slalom."""
    course = Course({"gate": (3.0, 0.2, 0.0)}, seed=4)
    perception, bench = Perception(GAME, a_map(course)), Bench([course], Noise(false=0.0))
    perception.set_start_heading(0.0)
    bench.add_false("gate", (6.3, 0.3, -0.9), (2.9, 1.5))
    way = [START, (1.0, 0.0, -1.1, 0.0), (1.0, 0.0, -1.1, 0.0, 20.0)]
    for view, detections, _ in bench.drive(way, rate=8.0):
        found = [d for d in detections if d.label == "gate" and d.keypoints is None]
        perception.process(view, found)
        [gate] = [p for p in perception.props() if p.name == "gate"]
        assert gate.times_seen == 0
    assert any(t.confirmed for t in perception._gates.tracks)


@pytest.mark.parametrize("wrong", [12.0, -17.0])
def test_from_a_dock_across_the_pool_a_bearing_a_little_off_will_do(monkeypatch, wrong):
    """12 degrees are 3.7 m there."""
    monkeypatch.setitem(REACH, "gate", 12.0)
    course = Course({"gate": (17.7, 0.0, 0.0)}, seed=4)
    perception = Perception(GAME, a_map(course))
    perception.set_start_heading(np.radians(wrong))
    # It drives to where the gate should be
    place = rot_z(np.radians(wrong))[:2, :2] @ (14.5, 0.0)
    way = [START, (*place, -1.1, np.radians(wrong)), (*place, -1.1, 0.0)]
    props, _ = last(drive(perception, [course], way, speed=1.0, rate=5.0))
    assert props["gate"].times_seen > 5 and off(props["gate"], course) < 0.3


@pytest.mark.parametrize("mirrored", [True, False])
@pytest.mark.parametrize(
    "drifted, degrees", [((0.6, -0.5), 3.0), ((2.0, 1.5), 10.0), ((2.6, -2.0), 14.0)]
)
def test_the_way_home_after_odometry_drifted(mirrored, drifted, degrees):
    """The gate passed on the way out is found from behind, turned the way it was, and stays the
    gate though another is nearer. And again, if there was something left to do."""
    course, perception = Course(seed=3), Perception(GAME)
    bench = Bench([course], Noise(mirrored_gate=mirrored))
    way = [near("gate", -2.6, 0.7, z=-1.1), near("gate", 1.5, 0.75, z=-1.1)]
    props, view = last(drive(perception, bench, [START, *way]))
    before = props["gate"]
    gate = course.props["gate"]
    for trip in (1.0, 1.9):
        shift, turn = trip * np.array([*drifted, 0.0]), rot_z(np.radians(trip * degrees))
        # Meanwhile it is where it was, though the vehicle spends 7 minutes 15 m off, with four turns
        start = elsewhere(perception, view.stamp + 1.0, 400)
        assert {p.name for p in perception.props()} >= {"gate"}
        for view, detections, _ in bench.drive(
            [near("gate", 8.0, 0.3, np.pi, -1.1), near("gate", 2.4, 0.6, np.pi, -1.1)],
            rate=6.0,
            start=start,
        ):
            moved = replace(
                view,
                rotation=turn @ view.rotation,
                position=turn @ (view.position - gate.pose[:3]) + gate.pose[:3] + shift,
            )
            perception.process(moved, detections)
        after = {p.name: p for p in perception.props()}["gate"]
        assert after.id == before.id
        assert after.labels["left_panel"] == before.labels["left_panel"]
        truth = np.array([*(gate.pose[:3] + shift), gate.pose[3] + np.radians(trip * degrees)])
        away = error(after.pose, truth)
        assert np.hypot(*away[:2]) < 0.12 and abs(away[3]) < 0.08


THE_WAY = [
    *TO_THE_GATE,
    *((*TO_THE_GATE[1][:3], TO_THE_GATE[1][3] + turn) for turn in (6.6, 13.3, 12.57)),
    near("gate", 1.0, 0.75, 4.0 * np.pi),
    *waypoints("slalom_1", (-1.8, 0.76, 12.57), (0.5, 0.76, 12.57)),
    near("slalom_3", 0.6, 0.76, 12.57),
    near("path_2", 0.3, 0.0, 12.57, z=-0.65),
    *waypoints("bins", (-1.0, -0.2, 12.57), (0.4, -0.2, 12.57), (0.0, 0.2, 12.57), z=-0.65),
    *waypoints("torpedo_board", (-3.0, 0.3, 12.57), (-1.6, 0.0, 12.57), (-1.6, 0.0, 12.57, 60.0)),
    *waypoints("octagon", *((0.2, 0.0, 12.57 + yaw) for yaw in (0.0, 3.14, 6.28)), z=-0.6),
]


THE_WAY_HOME = [near("gate", 8.0, 0.3, np.pi, -1.1), near("gate", 1.6, 0.6, np.pi, -1.1)]


@pytest.mark.parametrize(("mapped", "ahead"), [(True, 3.0), (False, 3.0), (False, 17.7)])
def test_a_gate_is_ours_once_it_is_passed(mapped, ahead):
    """Whatever was typed in, before that does not count any more; and without a map however far it
    is, as from a dock across the pool."""
    course = Course({"gate": (ahead, 0.2, 0.0)}, seed=4)
    perception = Perception(GAME, a_map(course) if mapped else None)
    perception.set_start_heading(np.pi)
    way = [(ahead - 2.5, 0.2, -1.1, 0.0), (ahead + 1.0, 0.95, -1.1, 0.0)]
    for props, view in drive(perception, [course], way):
        ours = "gate" in props and props["gate"].times_seen > 0
        assert not ours or view.position[0] > ahead
    assert view.stamp < 9.0 and ours and off(props["gate"], course) < 0.2


def test_the_slalom_is_not_the_maps_gate_for_being_passed():
    """No network finds our gate, but one sees one in the first row. The vehicle goes through both."""
    course = Course(seed=3)
    perception, bench = Perception(GAME, a_map(course)), Bench([course], Noise(false=0.0))
    perception.set_start_heading(np.arctan2(-0.3, 5.0))
    bench.add_false("gate", course.props["slalom_1"].world((0.3, 0.7, 0.5))[0], (2.9, 1.5))
    rows = ("slalom_1", -1.0), ("slalom_2", -0.5), ("slalom_2", 0.8)
    way = [START, (4.0, 0.4, -1.1, 0.0), *(near(row, x, 0.76) for row, x in rows)]
    for view, detections, _ in bench.drive(way, rate=8.0, speed=0.5):
        poles = [d for d in detections if d.label.endswith("pole")]
        false = [d for d in detections if d.label == "gate" and d.keypoints is None]
        perception.process(view, poles + false)
        props = {p.name: p for p in perception.props()}
    assert any(track.confirmed for track in perception._gates.tracks)
    assert not props["gate"].times_seen and "octagon" in props  # the map is the right one
    for name in ("slalom_1", "slalom_2", "slalom_3"):
        assert props[name].times_seen and off(props[name], course) < 0.1


def test_what_looks_like_a_gate_behind_ours_is_not_the_way_home():
    """The released gate_pose sees gates in the slalom, which is as near as ours may drift to later."""
    course, perception = Course(seed=3), Perception(GAME)
    bench = Bench([course], Noise(false=0.0))
    at = course.props["gate"].world((4.5, 0.3, -0.7))[0]
    bench.add_false("gate", at, (2.9, 1.5), since=16.0)
    through = near("gate", 1.0, 0.75, z=-1.1)
    way = [*TO_THE_GATE, through, (*through, 10.0), near("gate", 1.4, 0.9, z=-1.1)]
    props, view = last(drive(perception, bench, way))
    assert len([t for t in perception._gates.tracks if t.confirmed]) == 2
    assert off(props["gate"], course) < 0.1
    # Nor is it once so much time has passed that ours could be there, seen again or not
    home = elsewhere(perception, view.stamp + 1.0, 600)
    [gate] = [p for p in perception.props() if p.name == "gate"]
    assert off(gate, course) < 0.1 and 3.0 * spread(gate.covariance) > 4.5
    for props, _ in drive(perception, bench, THE_WAY_HOME, start=home):
        assert off(props["gate"], course) < 0.2
    x, y, yaw = course.props["gate"].pose[[0, 1, 3]]
    written = [perception.course_map()["gate"][key] for key in ("x", "y", "yaw")]
    np.testing.assert_allclose(written, (np.hypot(x, y), 0.0, yaw - np.arctan2(y, x)), atol=0.1)


def test_a_false_gate_on_the_way_home_gives_way_to_ours(monkeypatch):
    """It is in view first, and as near as ours may have drifted to."""
    monkeypatch.setitem(REACH, "gate", 5.0)
    course, perception = Course(seed=3), Perception(GAME)
    bench = Bench([course], Noise(false=0.0))
    last(drive(perception, bench, [*TO_THE_GATE, near("gate", 1.0, 0.75, z=-1.1)]))
    home = elsewhere(perception, 30.0, 500)
    bench.add_false("gate", course.props["gate"].world((2.8, 0.2, -0.7))[0], (2.9, 1.5), since=home)
    gates = [props["gate"] for props, _ in drive(perception, bench, THE_WAY_HOME, start=home)]
    assert max(off(gate, course) for gate in gates) > 2.5
    assert off(gates[-1], course) < 0.2 and len({gate.id for gate in gates}) == 1


def test_nothing_is_surer_than_odometry_lets_it_be():
    """The gyro is off by all that its data sheet allows, one way or the other."""
    beyond, off_by, said = [], [], []
    for scale, drift in ((1, 1), (1, -1), (-1, -1)):
        course, perception = Course(seed=22), Perception(GAME)
        odometry = Odometry(0.003 * scale, np.radians(1.0) / 60.0 * drift)
        cameras = {"rate": 2.0, "speed": 0.4, "turn": 0.6, "cameras": ("front", "down")}
        for view, detections, truth in Bench([course]).drive(THE_WAY, **cameras):
            odometry.go(view.stamp, truth)
            perception.process(odometry.view(view), detections)
            named = [p for p in perception.props() if p.name != "maybe_bin"]
            for prop in named if view.camera == "front" else ():
                away = error(prop.pose, odometry.pose(course.props[prop.name].pose))
                sigma = spread(prop.covariance)
                off_by.append(np.hypot(*away[:2]))
                said.append(sigma)
                beyond.append(off_by[-1] > 3.0 * sigma)
    assert max(off_by) > 1.0 and np.mean(beyond) < 0.01
    # Nor is it so unsure that a mission would stop to go by it: on the whole a sigma is about what
    # they are off by, in two directions
    assert 0.7 < np.sqrt(np.mean(np.square(off_by)) / np.mean(np.square(said))) < 2.0


@pytest.mark.parametrize("mounted", [0.0, np.pi])
def test_both_cameras_count_one_turn(mounted):
    """Also if the down camera's picture has its top towards the tail."""
    perception, up = Perception(GAME), np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])
    axes = {
        "front": np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]]),
        "down": rot_z(mounted) @ up,
    }
    for i in range(400):
        camera, yaw = ("front", "down")[i % 2], 4.0 * np.pi * i / 399
        view = View(camera, 0.05 * i, rot_z(yaw) @ axes[camera], np.zeros(3), *LENS)
        perception.process(view, [])
    assert perception._moment.turned == pytest.approx(4.0 * np.pi, abs=0.05)


def test_a_reset_during_a_run_carries_everything_over():
    course, perception = Course(seed=2), Perception(GAME)
    way = [*TO_THE_GATE, near("gate", 1.0, 0.75), near("slalom_1", -2.0, 0.6)]
    _, view = last(drive(perception, [course], way))
    under = [near("octagon", -2.0, 0.0, z=-0.95), near("octagon", -1.0, 0.0, z=-0.95)]
    props, view = last(drive(perception, [course], under, start=view.stamp + 20.0))
    assert {"gate", "slalom_1", "octagon"} <= set(props)
    origin = np.array([3.0, -1.0, 0.0])
    perception.reset((3.0, -1.0, 0.7))
    moved = {p.name: p for p in perception.props()}
    assert set(moved) == set(props)
    turn = np.eye(4)
    turn[:3, :3] = rot_z(-0.7)
    for name, prop in props.items():
        there = np.array([*(turn[:3, :3] @ (prop.pose[:3] - origin)), prop.pose[3] - 0.7])
        # The octagon's is weighed on a grid, which is turned too
        np.testing.assert_allclose(error(moved[name].pose, there), 0.0, atol=0.01)
        assert moved[name].id == prop.id and moved[name].labels == prop.labels
        np.testing.assert_allclose(
            moved[name].covariance, turn @ prop.covariance @ turn.T, atol=2e-3
        )
    # It is still known which gate was passed, and which way the start was
    assert perception._passed is not None
    np.testing.assert_allclose(perception._start, [*(turn[:3, :3] @ -origin), -0.7])
    rotation, position = turn[:3, :3] @ view.rotation, turn[:3, :3] @ (view.position - origin)
    perception.process(
        replace(view, stamp=view.stamp + 0.1, rotation=rotation, position=position), []
    )
    assert {p.name: p.id for p in perception.props()} == {n: p.id for n, p in props.items()}
    perception.reset()
    assert perception.props() == []


# The course map


def a_map(course: Course, sigma=0.5, seed=0) -> CourseMap:
    """As a team measures it: 0.3 m off."""
    rng, gate = np.random.default_rng(seed), course.props["gate"].pose
    props = {}
    for name, prop in course.props.items():
        if name.startswith(("path_", "slalom_", "bin_", "torpedo_board", "octagon", "table")):
            x, y, _ = rot_z(-gate[3]) @ (prop.pose[:3] - gate[:3])
            props[name] = np.array(
                [
                    x + rng.normal(0, 0.3),
                    y + rng.normal(0, 0.3),
                    prop.pose[2],
                    prop.pose[3] - gate[3],
                ]
            )
    return CourseMap(props, sigma, np.array([*gate[:2], gate[3]]))


def test_a_map_places_what_nobody_has_seen():
    course = Course(seed=4)
    perception = Perception(GAME, a_map(course))
    assert perception.props() == []  # nobody knows where the gate is
    perception.set_start_heading(0.0)
    placed = {p.name: p for p in perception.props()}
    assert set(placed) == {"gate", *a_map(course).props}
    assert all(p.times_seen == 0 and p.id == 0 for p in placed.values())
    props, _ = last(
        drive(
            perception,
            [course],
            [*TO_THE_GATE, near("gate", 1.0, 0.75), near("slalom_1", 0.5, 0.76)],
            cameras=("front", "down"),
        )
    )
    assert props["gate"].times_seen > 0 and props["slalom_1"].times_seen > 0
    unseen = [p for p in props.values() if p.times_seen == 0]
    assert {"octagon", "table", "torpedo_board"} <= {p.name for p in unseen}
    for prop in unseen:
        away = error(prop.pose, course.props[prop.name].pose)[:2]
        assert np.hypot(*away) < 1.5
        assert (
            away @ np.linalg.solve(prop.covariance[:2, :2], away) < 9.2
        )  # 99% of 2 degrees of freedom
        assert np.sqrt(prop.covariance[0, 0]) > 0.4


def test_a_turned_start_turns_the_mapped_gate():
    perception = Perception(GAME, CourseMap({}, 0.5, np.array([4.0, 1.0, 0.1])))
    perception.set_start_heading(np.pi / 2)
    [gate] = perception.props()
    np.testing.assert_allclose(gate.pose, [-1.0, 4.0, gate.pose[2], np.pi / 2 + 0.1], atol=1e-9)
    perception.set_start_heading(float("nan"))
    perception.reset()
    assert perception.props() == []


def test_where_a_gate_should_be_is_less_sure_the_longer_nobody_sees_it():
    """Odometry drifts from the release on."""
    perception = Perception(GAME, CourseMap({}, 0.5, np.array([5.0, 0.0, 0.0])))
    perception.set_start_heading(0.0)
    ahead, doubts = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]]), []
    for i in range(300):
        at = np.array([min(12.0, 0.5 * i), 0.0, -1.0])
        perception.process(View("front", 100.0 + i, ahead, at, *LENS), [], None, frozenset())
        [gate] = perception.props()
        doubts.append(np.sqrt(gate.covariance[1, 1]))
    assert doubts[0] == pytest.approx(np.hypot(0.5, 0.75), abs=0.01)
    assert (np.diff(doubts) > 0.0).all() and doubts[-1] > doubts[0] + 0.05


def test_while_the_dvl_is_silent_what_nobody_sees_becomes_unsure():
    """Over a prop it is so for a second every few, which is nothing."""

    def doubt(*silent, frames=1) -> float:
        """A frame for each so many times that the DVL would measure."""
        perception = Perception(GAME, CourseMap({}, 0.5, np.array([5.0, 0.0, 0.0])))
        perception.set_start_heading(0.0)
        for i, stamp in enumerate(np.arange(0.0, 60.0, 0.2)):
            if silent and not any(start <= stamp < end for start, end in silent):
                perception.heard_dvl(stamp)
            if i % frames == 0:
                view = View("front", stamp, AHEAD, np.array([0.0, 0.0, -1.0]), *LENS)
                perception.process(view, [], None, frozenset())
        [gate] = perception.props()
        return np.sqrt(gate.covariance[1, 1])

    usual = doubt()  # nobody says when it measures
    assert doubt(*((start, start + 1.2) for start in range(3, 60, 3))) == pytest.approx(usual)
    assert doubt((20.0, 23.0)) == pytest.approx(np.hypot(usual, 0.25), abs=0.02)
    # Nor does it matter that it measures again by the next frame, as with networks on the CPU
    assert doubt((20.5, 23.5), frames=25) == pytest.approx(np.hypot(usual, 0.25), abs=0.02)
    assert doubt((20.0, 60.0)) == pytest.approx(np.hypot(usual, 1.24), abs=0.02)


def test_without_a_map_ours_are_the_bins_in_our_lane():
    """As in one course of 2026, where the next one's are nearer to our gate; and they are seen
    first."""
    theirs, ours = (10.5, -9.1), (19.2, -1.5)
    course = Course({"gate": COURSE["gate"], "bins": (*ours, 0.3)}, seed=4)
    courses = [course, Course({"bins": (*theirs, 0.6)}, seed=9)]
    way = [*TO_THE_GATE, *((*at, -0.65, yaw) for at in (theirs, ours) for yaw in (0.0, 6.0))]
    options = {"speed": 1.0, "turn": 0.7, "cameras": ("front", "down")}
    props, _ = last(drive(Perception(GAME), courses, way, **options))
    crates = [off(prop, course) for name, prop in props.items() if name.startswith("bin_")]
    assert len(crates) == 4 and max(crates) < 1.5  # which of a role's is the first is open


def test_with_a_map_the_nearer_of_two_boards_can_be_the_wrong_one():
    """The mapped place decides, not the distance from the gate."""
    places = {"gate": COURSE["gate"], "torpedo_board": (12.0, 7.5, 0.6)}
    course, other = Course(places), Course({"torpedo_board": (10.0, 0.5, 0.0)}, seed=9)
    way = [*TO_THE_GATE, (7.5, 0.5, -1.2, 0.0), (8.0, 4.0, -1.2, 0.8), (9.5, 6.0, -1.2, 0.6)]
    seen = {}
    for known in (None, a_map(course)):
        perception = Perception(GAME, known)
        perception.set_start_heading(0.0)
        props, _ = last(drive(perception, [course, other], way))
        assert props["torpedo_board"].times_seen > 0 and len(perception._boards.tracks) == 2
        seen[known is None] = off(props["torpedo_board"], course)
    assert seen[False] < 0.2 < 5.0 < seen[True]


@pytest.mark.parametrize("told", [0.0, None, np.pi], ids=["about right", "nothing", "wrong"])
def test_a_run_writes_the_map_that_the_next_one_reads(tmp_path, told):
    course, perception = Course(seed=6), Perception(GAME)
    with pytest.raises(ValueError, match="no gate"):
        perception.course_map()
    perception.set_start_heading(told)
    way = [
        *TO_THE_GATE,
        near("gate", 1.0, 0.75),
        near("slalom_1", -1.0, 0.76),
        near("slalom_2", -0.5, 0.76),
    ]
    props, _ = last(drive(perception, [course], way))
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(perception.course_map()))
    known = CourseMap.load(path)
    x, y, _, yaw = props["gate"].pose
    towards = np.arctan2(y, x)
    np.testing.assert_allclose(known.gate, (np.hypot(x, y), 0.0, yaw - towards), atol=2e-3)
    again = Perception(GAME, known)
    again.set_start_heading(towards)
    placed = {p.name: p for p in again.props()}
    assert {"gate", "slalom_1", "slalom_2"} <= set(placed)
    for name, prop in placed.items():
        np.testing.assert_allclose(error(prop.pose, props[name].pose)[[0, 1, 3]], 0.0, atol=0.01)


def test_a_map_is_right_though_odometry_drifted_before_the_way_home():
    """There the gate is seen last, metres from where it was when the slalom was seen."""
    course, perception = Course(seed=6), Perception(GAME)
    perception.set_start_heading(0.0)
    odometry, bench = Odometry(0.003, np.radians(1.0) / 60.0), Bench([course])
    slalom = waypoints("slalom_1", (-1.8, 0.76), (0.5, 0.76))
    x, y, z, yaw = near("octagon", -3.0, 0.0, z=-0.95)
    waits = [(x, y, z, yaw + turn, 100.0) for turn in (0.0, 6.0, 12.0)]
    home = [near("gate", x, 0.6, 5.0 * np.pi, -1.1) for x in (4.0, 2.4)]
    stamp = 0.0
    for way in ([*TO_THE_GATE, near("gate", 1.0, 0.75), *slalom], waits, home):
        for view, detections, truth in bench.drive(way, rate=4.0, speed=0.4, start=stamp):
            odometry.go(view.stamp, truth)
            found = [d for d in detections if way is not home or d.label == "gate"]
            perception.process(odometry.view(view), found)
            props = {p.name: p for p in perception.props()}
        stamp = view.stamp + 0.25

    gate = course.props["gate"].pose[[0, 1, 3]]
    truth = {name: relative(prop.pose, gate) for name, prop in course.props.items()}

    def off_by(name, x, y) -> float:
        return np.hypot(x - truth[name][0], y - truth[name][1])

    now = relative(props["slalom_1"].pose, props["gate"].pose[[0, 1, 3]])
    assert off_by("slalom_1", *now[:2]) > 0.8  # as the two are now
    written = perception.course_map()
    slalom, octagon = written["props"]["slalom_1"], written["props"]["octagon"]
    assert off_by("slalom_1", slalom["x"], slalom["y"]) < 0.2 and slalom["sigma"] < 0.5
    assert off_by("octagon", octagon["x"], octagon["y"]) < 2.0 * octagon["sigma"]
    x, y, yaw = gate
    from_start = [written["gate"][key] for key in ("x", "y", "yaw")]
    straight = np.hypot(x, y), 0.0, yaw - np.arctan2(y, x)
    np.testing.assert_allclose(from_start, straight, atol=0.12)


@pytest.mark.parametrize("sigma", [0.5, 1.0])
def test_a_run_makes_a_map_no_surer_of_what_nobody_saw_nor_less_sure(tmp_path, sigma):
    """The next run surfaces in the octagon by it, or does not."""
    course, perception = Course(seed=6), Perception(GAME, a_map(Course(seed=6), sigma))
    way = [*TO_THE_GATE, near("gate", 1.0, 0.75), near("slalom_1", -1.0, 0.76)]
    doubts, path = [], tmp_path / "run.yaml"
    for _ in range(3):
        perception.set_start_heading(0.0)
        octagon = last(drive(perception, [course], way))[0]["octagon"]
        assert octagon.times_seen == 0
        doubts.append(spread(octagon.covariance))
        path.write_text(yaml.safe_dump(perception.course_map()))
        saved = CourseMap.load(path)
        assert saved.sigma_of("slalom_1") < 0.4 < sigma <= saved.sigma_of("octagon")
        perception = Perception(GAME, saved)
    assert sigma < doubts[0] < 1.6 * sigma and np.ptp(doubts) < 0.03


def test_a_run_writes_which_roles_pictures_hang_on_the_left():
    course = Course(survey_left=False, seed=6)
    perception = Perception(GAME)
    perception.set_start_heading(0.0)
    list(drive(perception, [course], TO_THE_GATE))
    written = perception.course_map()
    assert written["left_role"] == "SEARCH"
    known = CourseMap({}, 0.5, np.array([5.0, 1.0, 0.0]), left_role="SEARCH")
    again = Perception(GAME, known)
    again.set_start_heading(0.0)
    [gate] = again.props()
    # It says so, but not that anybody read it. And a run that sees nothing writes what it was told
    assert gate.labels == {"left_role": "SEARCH"} and again.course_map() == known.to_dict()
    with pytest.raises(ValueError, match="left_role"):
        Perception(GAME, replace(known, left_role="LEFT"))


def test_a_map_is_as_good_a_witness_as_another_viewpoint():
    """What it has where something is seen from a hovering vehicle is that at once, and nothing else
    is."""
    course = Course({"gate": (5.0, 0.2, 0.1)})
    [(view, detections)] = [
        f[:2]
        for f in Bench([course], Noise(miss=0.0, false=0.0)).drive([START, (*START, 0.1)], rate=8.0)
    ]
    after = {}
    for name, at in (("alone", None), ("there", (5.3, 0.0, 0.1)), ("elsewhere", (5.0, 2.5, 0.1))):
        perception = Perception(GAME, None if at is None else CourseMap({}, 0.3, np.array(at)))
        perception.set_start_heading(0.0)
        for i in range(40):
            perception.process(replace(view, stamp=0.125 * i), detections)
            if any(p.name == "gate" and p.times_seen for p in perception.props()):
                after[name] = 0.125 * i
                break
    assert after["there"] < 1.0 < 3.0 <= after["alone"]
    assert "elsewhere" not in after or after["elsewhere"] >= 3.0


@pytest.mark.parametrize("mapped", [False, True])
def test_a_map_is_patient_with_a_network_that_hardly_recognizes_things(mapped):
    """Found in one picture of twelve a row is given up in between, unless the map has one there. And
    there too once it is not found any more."""
    course = Course()
    perception = Perception(GAME, a_map(course) if mapped else None)
    perception.set_start_heading(0.0)
    way = [near("slalom_1", -4.5, 0.3), near("slalom_1", -3.2, 0.3)]
    steps = Bench([course]).drive(way, rate=8.0, speed=0.1)
    for i, (view, detections, _) in enumerate(steps):
        perception.process(view, [] if i % 12 else detections)
        props = {p.name: p for p in perception.props()}

    def seen(props) -> bool:
        return "slalom_1" in props and props["slalom_1"].times_seen > 0

    assert seen(props) == mapped
    view, props = look(perception, view, 12.0)
    assert seen(props) == mapped
    view, props = look(perception, view, 15.0)
    assert not seen(props)
    assert ("slalom_1" in props) == mapped  # by the map's word again


@pytest.mark.parametrize("off", [-9.0, 9.0])
@pytest.mark.parametrize("seed", range(3))
def test_the_board_alone_puts_the_map_right(off, seed):
    """The networks of 2026 do not recognize the gate, and the crew is wrong about where it is by so
    many degrees: that turns everything around the start, until one thing far away is seen."""
    course = Course()
    perception = Perception(GAME, a_map(course, seed=seed))
    gate = course.props["gate"].pose
    perception.set_start_heading(np.arctan2(gate[1], gate[0]) + np.radians(off))

    def missed_by(name: str, props) -> float:
        return float(np.hypot(*(props[name].pose - course.props[name].pose)[:2]))

    way = [near("gate", -4.0, 0.0), near("gate", -3.8, 0.0)]
    view = next(iter(Bench([course]).drive(way, rate=8.0)))[0]
    _, before = look(perception, view, 1.0)
    way = [near("torpedo_board", -3.6, 0.3), near("torpedo_board", -2.4, 0.0)]
    for view, detections, _ in Bench([course]).drive(way, rate=8.0, speed=0.3):
        perception.process(view, [d for d in detections if not d.label.startswith("gate")])
    after = {p.name: p for p in perception.props()}
    assert after["gate"].times_seen == 0 and after["torpedo_board"].times_seen > 10
    assert missed_by("gate", before) > 0.4 > missed_by("gate", after)
    others = ("slalom_1", "bin_SURVEY_1", "bin_SEARCH_2", "octagon")
    assert sum(missed_by(n, after) for n in others) < sum(missed_by(n, before) for n in others)
    for name in others:
        assert missed_by(name, after) < 2.5 * np.sqrt(np.trace(after[name].covariance[:2, :2]))


@pytest.mark.parametrize("layout", GAME.layouts)
@pytest.mark.parametrize("mapped", [False, True])
def test_two_openings_tell_where_the_board_is(layout, mapped):
    """It stood nearer than the map had it: from close by, and from above, only its upper two are in
    the image. They are to each other as no other two are, but for a lamp's reflections it would take
    a third one, unless the map has a board there."""
    course = Course(layout=layout)
    perception = Perception(GAME, a_map(course) if mapped else None)
    perception.set_start_heading(0.0)
    way = [near("torpedo_board", -2.0, 0.4, 0.2, -0.9), near("torpedo_board", -1.8, 0.0, 0.1, -0.9)]
    most = 0
    for view, detections, _ in Bench([course], Noise(false=0.0)).drive(way, rate=8.0, speed=0.2):
        openings = [d for d in detections if d.label == "opening"]
        most = max(most, len(openings))
        perception.process(view, openings)
        props = {p.name: p for p in perception.props()}
    assert most == 2
    [track] = perception._boards.tracks
    off = error(track.mean, course.props["torpedo_board"].pose)
    assert np.hypot(*off[:2]) < 0.12 and abs(off[2]) < 0.05 and abs(off[3]) < 0.25
    seen = "torpedo_board" in props and props["torpedo_board"].times_seen > 0
    assert seen == track.confirmed == mapped


def test_two_openings_make_a_board_where_the_map_has_it_however_deep_the_pool_is():
    """Nobody has measured the depth yet, and it is not the game's."""
    course = Course(floor=-2.7)
    perception = Perception(GAME, a_map(course))
    perception.set_start_heading(0.0)
    way = [near("torpedo_board", -2.0, 0.4, 0.2, -1.5), near("torpedo_board", -1.8, 0.0, 0.1, -1.5)]
    for view, detections, _ in Bench([course], Noise(false=0.0)).drive(way, rate=8.0, speed=0.2):
        perception.process(view, [d for d in detections if d.label == "opening"][:2])
        props = {p.name: p for p in perception.props()}
    assert props["torpedo_board"].times_seen > 10 and off(props["torpedo_board"], course) < 0.15


def test_a_board_is_read_by_the_few_pictures_that_are_found():
    """Its openings are found in every frame, and one of its pictures every other second."""
    course, perception = Course(layout="v2"), Perception(GAME)
    there = near("torpedo_board", -2.0, 0.0)
    pictures, read = 0, []
    for view, detections, _ in Bench([course], Noise(miss=0.0, false=0.0)).drive(
        [there, (*there, 9.0)], rate=8.0
    ):
        found = [d for d in detections if d.label == "opening"]
        if view.stamp > 2.0 * (pictures + 1):
            found += [d for d in detections if d.label in GAME.pictures("v2")][:1]
            pictures += 1
        perception.process(view, found)
        [board] = [p for p in perception.props() if p.name == "torpedo_board"] or [None]
        if board is not None and "layout" in board.labels:
            read.append((pictures, board.labels["layout"]))
    assert 1 < read[0][0] < 4 and {layout for _, layout in read} == {"v2"}


@pytest.mark.parametrize("mapped", [False, True])
def test_what_was_seen_hundreds_of_times_is_there(mapped):
    """From close by, where the network finds it no more: between two torpedoes the board was given up,
    and the second one went where the map had it."""
    course = Course()
    perception = Perception(GAME, a_map(course) if mapped else None)
    perception.set_start_heading(0.0)
    way = [near("torpedo_board", -3.6, 0.3), near("torpedo_board", -2.4, 0.0)]
    before, view = last(drive(perception, [course], way, speed=0.1))
    assert before["torpedo_board"].times_seen > 80
    view, props = look(perception, view, 30.0)
    kept = "torpedo_board" in props and props["torpedo_board"].times_seen > 80
    assert kept == mapped
    if mapped:
        there, then = (p["torpedo_board"].pose[:2] for p in (props, before))
        assert np.allclose(there, then, atol=0.02)


def test_a_start_from_the_courses_other_end():
    """The gate is beyond everything else and shows its blank side; what is ours has its order from
    the map."""
    places = {
        "gate": (15.0, 0.0, np.pi),
        "slalom_1": (11.0, 0.3, np.pi),
        "slalom_2": (9.0, -0.7, np.pi),
        "slalom_3": (7.0, 0.0, np.pi),
        "octagon": (4.0, 4.0, 0.3),
    }
    course = Course(places, seed=17)
    props = {
        name: np.array([x - 15.0, y, -1.2, yaw])
        for name, (x, y, yaw) in places.items()
        if name.startswith("slalom")
    }
    known = CourseMap(
        props | {"octagon": np.array([-11.0, 4.0, 0.0, 0.3])}, 0.5, np.array([15.0, 0.0, 0.0])
    )
    perception = Perception(GAME, known)
    perception.set_start_heading(0.0)
    route = [
        (0.0, 0.0, -0.95, 1.2),
        (1.5, 2.5, -0.95, 0.5),
        (4.0, 1.0, -1.1, 0.0),
        (6.0, 1.0, -1.1, 0.0),
    ]
    route += [(12.5, 0.8, -1.1, 0.0), (16.0, 0.7, -1.1, 0.0)]
    seen, _ = last(drive(perception, [course], route, rate=5.0))
    assert perception._passed is not None and "left_panel" not in seen["gate"].labels
    np.testing.assert_allclose(error(seen["gate"].pose, [15.0, 0.0, -0.25, 0.0]), 0.0, atol=0.12)
    for name in ("slalom_1", "slalom_2", "slalom_3", "octagon"):
        assert seen[name].times_seen and off(seen[name], course) < 0.3, name


def test_a_map_is_not_hung_on_another_courses_prop():
    course = Course(seed=4)
    perception = Perception(GAME, a_map(course))
    other = [Course({"torpedo_board": (4.5, 0.0, 0.0)}, seed=9)]
    props, _ = last(drive(perception, other, [START, (2.5, 0.0, -1.1, 0.0)], speed=0.3))
    assert "torpedo_board" in props and all(p.times_seen for p in props.values())
    perception = Perception(GAME, a_map(course))
    perception.set_start_heading(0.0)
    props, _ = last(drive(perception, other, [START, (2.5, 0.0, -1.1, 0.0)], speed=0.3))
    assert perception._boards.tracks and props["torpedo_board"].times_seen == 0
    assert off(props["torpedo_board"], course) < 1.0


def another_course(course: Course, moved: dict[str, tuple[float, float]]) -> CourseMap:
    """A map that has these props so many metres from where they are."""
    known = a_map(course)
    for name, by in moved.items():
        for prop in known.props:
            if prop.startswith(name):
                known.props[prop][:2] += by
    return known


PAST_THE_SLALOM = [
    *TO_THE_GATE,
    near("gate", 1.0, 0.75),
    *waypoints("slalom_1", (-1.8, 0.76), (0.5, 0.76)),
    near("slalom_3", 0.6, 0.76),
    near("path_2", 0.3, 0.0, z=-0.65),
]


def test_another_courses_map_is_found_out():
    """What is seen is not where it has it. Then what nobody saw is not there either, and what is
    seen far from the map's place is no other course's."""
    course = Course(seed=4)
    moved = {"path_1": (0.5, 1.8), "slalom": (0.8, -2.2), "bin": (-3.0, 9.0), "path_2": (2.0, 2.5)}
    moved |= {"torpedo_board": (-6.0, -7.0), "octagon": (5.0, 7.0), "table": (5.0, 7.0)}
    perception = Perception(GAME, another_course(course, moved))
    perception.set_start_heading(0.0)
    cameras = {"cameras": ("front", "down"), "rate": 5.0}
    props, view = last(drive(perception, [course], PAST_THE_SLALOM, **cameras))
    assert perception.map_refuted and all(p.times_seen for p in props.values())
    way = [near("torpedo_board", -3.0, 0.3), near("torpedo_board", -2.0, 0.0)]
    props, _ = last(drive(perception, [course], way, start=view.stamp + 5.0))
    assert props["torpedo_board"].times_seen and off(props["torpedo_board"], course) < 0.2
    assert set(perception.course_map()["props"]) < set(a_map(course).props)
    # The next run begins with it again: it may be on that course
    perception.reset()
    assert not perception.map_refuted


@pytest.mark.parametrize("moved", [{}, {"path_2": (3.0, 3.0)}], ids=["nothing", "one of them"])
def test_a_right_map_is_not(moved):
    """Nor if one of what was seen is something else, or was moved."""
    course = Course(seed=4)
    perception = Perception(GAME, another_course(course, moved))
    perception.set_start_heading(0.0)
    cameras = {"cameras": ("front", "down"), "rate": 5.0}
    props, _ = last(drive(perception, [course], PAST_THE_SLALOM, **cameras))
    assert not perception.map_refuted and props["path_2"].times_seen
    assert off(props["octagon"], course) < 1.5 and props["octagon"].covariance[0, 0] < 1.5**2


def test_a_map_whose_slalom_is_elsewhere_is_not_to_be_bet_on():
    course = Course(seed=4)
    perception = Perception(GAME, another_course(course, {"slalom": (0.6, 1.9)}))
    perception.set_start_heading(0.0)
    props, _ = last(drive(perception, [course], PAST_THE_SLALOM[:5]))
    assert props["slalom_1"].times_seen and off(props["slalom_1"], course) < 0.2
    assert spread(props["octagon"].covariance) > 1.5


@pytest.mark.parametrize("seconds", [8.0, 3.5], ids=["for long", "for a moment"])
def test_a_row_that_is_lost_from_sight_leaves_a_gap(seconds):
    """The mission is about to pass it, and would turn to the next one. But a row that was there for
    a moment only was none."""
    course, perception, stamp = Course(seed=6), Perception(GAME), 0.0
    perception.set_start_heading(0.0)
    nearest = GAME.props["slalom"]["pole_height"] * MATRIX["front"][0, 0] / 3.2  # [px]

    def look(way, without) -> dict:
        nonlocal stamp
        for view, detections, _ in Bench([course]).drive(way, rate=8.0, start=stamp):
            perception.process(view, [d for d in detections if not without(d)])
            rows = {p.name: p for p in perception.props() if p.name.startswith("slalom_")}
        stamp = view.stamp + 0.125
        return rows

    def there(rows, name, row) -> bool:
        away = error(rows[name].pose, course.props[row].pose)
        return np.hypot(*away[:2]) < 0.4

    def a_pole(d) -> bool:
        return d.label.endswith("_pole")

    def of_the_first(d) -> bool:
        return a_pole(d) and np.ptp(d.box[1::2]) > nearest

    before = near("slalom_1", -2.4, 0.76)
    assert not look([*TO_THE_GATE, near("gate", 1.0, 0.75), before], a_pole)
    rows = look([before, (*before, seconds)], lambda _: False)
    assert there(rows, "slalom_1", "slalom_1") and there(rows, "slalom_2", "slalom_2")
    rows = look([before, (*before, 3.0)], of_the_first)
    assert "slalom_1" not in rows and there(rows, "slalom_2", "slalom_2")
    rows = look([before, (*before, 5.0)], of_the_first)
    assert there(rows, "slalom_2" if seconds > 5.0 else "slalom_1", "slalom_2")
    assert there(look([before, (*before, 3.0)], lambda _: False), "slalom_1", "slalom_1")


def test_one_marker_is_not_both_on_the_map():
    """They lie 5 m apart. The mission would take the first's direction for the second's."""
    places = {"gate": COURSE["gate"], "path_1": (6.6, 0.6, 0.6), "path_2": (11.6, 1.0, -1.5)}
    course = Course(places, seed=4)
    perception = Perception(GAME, a_map(course))
    perception.set_start_heading(0.0)
    way = [(3.0, 0.3, -1.1, 0.0), (6.0, 0.8, -1.1, 0.0)]
    props, _ = last(drive(perception, [course], way, cameras=("front", "down")))
    assert props["path_1"].times_seen and off(props["path_1"], course) < 0.2
    assert not props["path_2"].times_seen


def test_a_map_with_props_the_game_does_not_have_is_refused():
    with pytest.raises(ValueError, match="slalom_9"):
        Perception(GAME, CourseMap({"slalom_9": np.zeros(4)}, 0.5))


# The gate's pictures are the octagon's too


@pytest.mark.parametrize(
    "lost", [{"gate"}, {"gate", "compass"}, {"gate", "hammer_and_wrench", "buoy"}], ids="+".join
)
def test_the_gates_pictures_are_never_the_octagons(lost):
    """However few of them are found, from wherever, and though the gate is not."""
    course, perception = Course(seed=5), Perception(GAME)
    bench = Bench([course], Noise(miss=0.3))
    way = [
        START,
        near("gate", -2.0, 0.9, z=-0.5),
        near("gate", -1.6, -0.8, z=-1.1),
        near("gate", -3.5, -2.9, 0.1),
        near("gate", -1.5, -2.2, 0.1),
    ]
    for view, detections, _ in bench.drive(way, rate=8.0, speed=0.5):
        perception.process(view, [d for d in detections if d.label not in lost])
        assert not any(p.name.startswith(("image_", "octagon")) for p in perception.props())


def test_the_octagons_pictures_are_never_a_gate():
    course, perception = Course(seed=7), Perception(GAME)
    list(drive(perception, [course], [*TO_THE_GATE, near("gate", 0.8, 0.75)]))
    way = [
        near("octagon", -3.5, 0.3, z=-0.95),
        near("octagon", -1.5, 0.0, z=-0.95),
        *(near("octagon", 0.0, 0.0, yaw, z=-0.5) for yaw in (0.0, 3.1, 6.2)),
    ]
    props, _ = last(drive(perception, [course], way, start=100.0, turn=0.7))
    assert len(perception._gates.tracks) == 1
    for name in ("image_SURVEY_1", "image_SURVEY_2", "image_SEARCH_1", "image_SEARCH_2", "octagon"):
        assert off(props[name], course) < 0.15, name


def test_one_picture_tells_roughly_where_the_octagon_is():
    course, perception = Course(seed=8), Perception(GAME)
    list(drive(perception, [course], TO_THE_GATE))
    way = [near("octagon", -3.0, 0.1, z=-0.95), near("octagon", -2.2, 0.1, z=-0.95)]
    bench = Bench([course])
    for view, detections, _ in bench.drive(way, rate=8.0, start=50.0):
        perception.process(view, [d for d in detections if d.label in ("sos",)])
    props = {p.name: p for p in perception.props()}
    assert "yaw" not in props["octagon"].labels and props["octagon"].covariance[3, 3] > 1.0
    away, sigma = (
        off(props["octagon"], course),
        np.sqrt(np.trace(props["octagon"].covariance[:2, :2])),
    )
    assert away < 0.8 and sigma > 0.3


@pytest.mark.parametrize("aside", [-1.0, 0.0, 1.0])
def test_where_the_octagon_is_by_one_picture_of_it(aside):
    """It hangs across the way that it is looked at only if it looks as wide as high. Surfacing in
    the wrong place ends the run: that must show, and be found out from another place."""
    course, perception = Course(seed=8), Perception(GAME)
    list(drive(perception, [course], TO_THE_GATE))
    picture = course.props["image_SEARCH_2"].pose

    def before_it(ahead: float, turn: float, z: float = -0.7) -> tuple[float, ...]:
        """``ahead`` [m] of the picture and ``turn`` [rad] aside, looking at it."""
        yaw = picture[3] + turn
        return (*(picture[:2] - ahead * np.array([np.cos(yaw), np.sin(yaw)])), z, yaw)

    bench, start = Bench([course], Noise(false=0.0)), 50.0
    for way, within in (
        ([before_it(4.0, aside), before_it(3.2, aside)], 1.4),
        ([before_it(3.2, aside), before_it(2.0, 0.0), before_it(1.8, -0.5 * aside or 0.4)], 0.35),
    ):
        for view, detections, _ in bench.drive(way, rate=8.0, start=start):
            perception.process(view, [d for d in detections if d.label == "sos"])
            for p in perception.props():
                if p.name == "octagon":
                    assert off(p, course) < 2.7 * np.sqrt(np.trace(p.covariance[:2, :2]))
        [octagon] = [p for p in perception.props() if p.name == "octagon"]
        assert off(octagon, course) < within
        start = view.stamp + 0.1


def test_a_picture_is_not_missed_from_behind():
    course, perception = Course(seed=8), Perception(GAME)
    list(drive(perception, [course], TO_THE_GATE))
    inside = [near("octagon", 0.0, 0.0, yaw, z=-0.5) for yaw in (-0.8, 2.3, 5.4, 7.0)]
    _, view = last(drive(perception, [course], inside, start=100.0))
    images = {f"image_{role}_{i}" for role in GAME.roles for i in (1, 2)}
    outside = [near("octagon", x, 0.0, np.pi, z=-0.6) for x in (4.0, 3.0)]  # behind the first
    for now, _, _ in Bench([course]).drive(outside, rate=8.0, start=view.stamp + 10.0):
        perception.process(now, [])
    assert images <= {p.name for p in perception.props()}


def test_the_next_courses_octagon_is_not_ours_for_having_been_seen_first():
    """Its table is in view from our bins. Later the vehicle is under ours and sees all of that: no
    octagon is put together from parts of both."""
    course, other = Course(seed=8), Course({"octagon": (16.5, 8.5, 2.0)}, seed=9)
    perception, bench = Perception(GAME), Bench([course, other], Noise(false=0.0))
    list(drive(perception, bench, TO_THE_GATE))
    way = [(14.0, 4.5, -0.65, 1.0), (14.0, 4.0, -0.65, 1.0)]
    props, _ = last(drive(perception, bench, way, start=60.0, speed=0.05))
    assert off(props["octagon"], other) < 0.3 and off(props["table"], other) < 0.3
    under = [near("octagon", 0.0, 0.0, yaw, z=-0.6) for yaw in (0.0, 3.1, 6.2, 9.3)]
    cameras = {"cameras": ("front", "down"), "turn": 0.7}
    for props, _ in drive(perception, bench, under, start=120.0, **cameras):
        assert min(off(props["octagon"], one) for one in (course, other)) < 0.3
    names = {name for name in props if name.startswith(("octagon", "image", "table", "basket"))}
    assert len(names) == 8 and all(off(props[name], course) < 0.15 for name in names)


@pytest.mark.parametrize("since", ["the table alone", "nothing"])
def test_the_octagon_is_no_surer_for_all_its_pictures_having_drifted_together(since):
    """Three of them, seen before the DVL was silent, and by then all off by the same."""
    course, perception, stamp = Course(seed=8), Perception(GAME), 0.0
    shift = np.array([0.8, -0.8, 0.0, 0.0])
    cameras = {"rate": 5.0, "cameras": ("front", "down")}

    def fly(way, moved, found=lambda _: True, **options):
        nonlocal stamp
        bench = Bench([course], Noise(false=0.0))
        for view, detections, _ in bench.drive(way, start=stamp, **cameras, **options):
            perception.heard_dvl(view.stamp)
            there = replace(view, position=view.position + moved[:3])
            perception.process(there, [d for d in detections if found(d)])
        stamp = view.stamp + 0.2
        return {p.name: p for p in perception.props()}

    fly(TO_THE_GATE, 0.0 * shift, speed=0.6)
    under = [near("octagon", 0.0, 0.0, yaw, z=-0.55) for yaw in (0.0, 3.1, 6.2)]
    props = fly(under, 0.0 * shift, turn=0.7)
    assert off(props["octagon"], course) < 0.1
    stamp += 6.0  # of silence
    table = {"table", "warning", "helmet"} if since == "the table alone" else set()
    props = fly([under[2], (*under[2], 5.0)], shift, lambda d: d.label in table)
    away = np.hypot(*error(props["octagon"].pose, course.props["octagon"].pose + shift)[:2])
    sigma = spread(props["octagon"].covariance)
    assert away < 3.0 * sigma
    # The table tells more than nothing does
    assert away < 0.8 and sigma < 0.3 if table else away > 1.0 and sigma < 0.5


@pytest.mark.parametrize("unseen", GAME.props["octagon"]["pictures"])
@pytest.mark.parametrize("swapped", [False, True])
def test_the_last_picture_hangs_where_the_others_do_not(unseen, swapped):
    """In whatever order: the handbook leaves that open. The mission turned around for the one that
    it could have faced."""
    course, perception = Course(seed=8), Perception(GAME)
    list(drive(perception, [course], TO_THE_GATE))
    other = {"compass": "sos", "sos": "compass"} if swapped else {}
    inside = [near("octagon", 0.0, 0.0, yaw, z=-0.5) for yaw in (-0.8, 2.3, 5.4, 7.0)]
    for view, detections, _ in Bench([course]).drive(inside, rate=8.0, start=100.0, turn=0.7):
        found = [replace(d, label=other.get(d.label, d.label)) for d in detections]
        perception.process(view, [d for d in found if d.label != unseen])
    props = {p.name: p for p in perception.props()}

    def named(art):
        role = GAME.role_of[art]
        return f"image_{role}_{GAME.roles[role].images.index(art) + 1}"

    last_one, there = props[named(unseen)], course.props[named(other.get(unseen, unseen))].pose
    away = error(last_one.pose, there)
    assert np.hypot(*away[:2]) < 0.15 and abs(away[2]) < 0.05 and abs(away[3]) < np.radians(6.0)
    assert last_one.times_seen >= 5
    sigma = np.sqrt(np.diag(last_one.covariance))
    assert (np.abs(away) < 3.0 * sigma).all() and sigma[0] < 0.2


def test_a_lost_picture_does_not_take_the_octagons_others_with_it():
    course, perception = Course(seed=8), Perception(GAME)
    list(drive(perception, [course], TO_THE_GATE))
    inside = [near("octagon", 0.0, 0.0, yaw, z=-0.5) for yaw in (-0.8, 2.3, 5.4, 7.0)]
    _, view = last(drive(perception, [course], inside, start=100.0))
    for lost in range(5):
        images = [p.name for p in perception.props() if p.name.startswith("image_")]
        assert len(images) == (4, 4, 2, 1, 0)[lost]  # by three of them it is known where one hangs
        facing = near("octagon", 0.0, 0.0, lost * np.pi / 2.0, z=-0.5)
        still = Bench([course]).drive([facing, (*facing, 1.6)], rate=8.0, start=view.stamp + 0.1)
        for view, _, _ in still:
            perception.process(view, [])
            perception.props()


# Rows, bins, objects


@pytest.mark.parametrize("known_from", [12.0, 5.0])
def test_the_gates_divider_and_legs_are_no_slalom(monkeypatch, known_from):
    """The released models call them red poles, from farther away than there is a gate for them to
    be of."""
    monkeypatch.setitem(REACH, "gate", known_from)
    monkeypatch.setitem(REACH, "red_pole", 9.0)
    course, perception = Course({"gate": (8.0, 0.0, 0.1)}), Perception(GAME, gate_within=10.0)
    known = False
    for props, _ in drive(
        perception, [course], [START, (6.5, 0.4, -1.0, 0.1), near("gate", 0.5, 0.7)]
    ):
        known = known or bool(perception._gates.tracks)
        assert not known or not any(name.startswith("slalom") for name in props)
    assert "gate" in props and not perception._poles.tracks


@pytest.mark.parametrize("typed", [0.0, 10.0])
@pytest.mark.parametrize("aside", [0.0, -9.0])
def test_a_leg_of_the_mapped_gate_is_no_slalom(monkeypatch, aside, typed):
    """From a dock across the pool a leg is recognized before the gate is, as a red pole that would
    be much nearer. The map was turned around the start, and shifted, until it had a row there."""
    monkeypatch.setitem(REACH, "gate", 4.0)
    monkeypatch.setitem(REACH, "red_pole", 9.0)
    *gate, yaw = COURSE["gate"]
    x, y = gate + rot_z(yaw)[:2, :2] @ (-7.0, aside)
    dock = x, y, np.arctan2(gate[1] - y, gate[0] - x)
    places = {
        name: relative(np.array([*at[:2], 0.0, at[2]]), dock)[[0, 1, 3]]
        for name, at in COURSE.items()
    }
    course = Course(places)
    perception = Perception(GAME, a_map(course))
    perception.set_start_heading(np.radians(typed))
    way = [START, (places["gate"][0] - 4.6, 0.0, -1.1, 0.0)]
    sightings = 0
    for props, _ in drive(perception, [course], way, rate=4.0):
        assert off(props["gate"], course) < 0.3 + np.hypot(7.0, aside) * np.radians(typed)
        if not props["gate"].times_seen:
            sightings = max([sightings, *(t.times_seen for t in perception._poles.tracks)])
    assert sightings > 10


def test_a_row_in_front_of_the_gate_is_no_leg():
    """The vehicle passed the gate blind and looks back. A leg that looked as long as the red pole
    would be where one of ours is."""
    course = Course({"gate": (5.0, 0.0, 0.0), "slalom_1": (8.5, 0.0, 0.0)}, seed=4)
    perception = Perception(GAME, a_map(course))
    perception.set_start_heading(0.0)
    back = (13.1, -1.9, -1.1, np.arctan2(1.9, -4.6))
    for way, start in (([START, (*START, 1.0)], 0.0), ([back, (*back, 3.0)], 30.0)):
        for view, detections, _ in Bench([course]).drive(way, rate=8.0, start=start):
            perception.process(view, [d for d in detections if d.label not in ("gate", *GATES)])
            props = {p.name: p for p in perception.props()}
    assert props["slalom_1"].times_seen > 10 and off(props["slalom_1"], course) < 0.2


@pytest.mark.parametrize("mapped", [False, True])
def test_a_slalom_is_known_though_the_gate_never_was(mapped):
    """No network finds it, or its pictures, only its posts, and the vehicle passed it blind."""
    course = Course(seed=16)
    perception = Perception(GAME, a_map(course) if mapped else None)
    perception.set_start_heading(0.0)
    route = [START, near("gate", 1.0, 0.75), *waypoints("slalom_1", (-1.8, 0.76), (0.5, 0.76))]
    route += [near("slalom_2", 0.5, 0.76), near("slalom_3", 0.6, 0.76), near("path_2", -0.8, 0.1)]
    for view, detections, _ in Bench([course]).drive(route, rate=8.0, speed=0.5):
        perception.process(view, [d for d in detections if d.label not in ("gate", *GATES)])
        props = {p.name: p for p in perception.props()}
        if view.position[0] > course.props["gate"].pose[0]:
            wrong = {n for n, p in props.items() if p.times_seen and off(p, course) > 0.6}
            assert not wrong
    for name in ("path_1", "slalom_1", "slalom_2", "slalom_3", "path_2"):
        assert abs(error(props[name].pose, course.props[name].pose)[3]) < 0.2, name


def test_a_row_is_seen_through_the_gate(monkeypatch):
    """Its red pole is nearly in line with the divider all the way."""
    monkeypatch.setitem(REACH, "red_pole", 9.0)
    course, perception = (
        Course({"gate": (7.0, 0.0, 0.0), "slalom_1": (9.0, 0.1, 0.0)}),
        Perception(GAME),
    )
    before = []
    for props, view in drive(
        perception, [course], [START, (6.0, 0.7, -1.1, 0.0), (7.5, 0.75, -1.1, 0.0)]
    ):
        rows = [p for name, p in props.items() if name.startswith("slalom")]
        assert all(p.name == "slalom_1" and off(p, course) < 0.6 for p in rows)
        before += [off(p, course) for p in rows if view.position[0] < 5.5]
    assert len(before) > 40 and before[-1] < 0.1
    assert off(props["slalom_1"], course) < 0.05


def test_a_red_pole_is_still_one_after_a_reset():
    """It wavers between red and white, but was a row before odom was re-zeroed."""
    course, perception = Course(seed=10), Perception(GAME)
    list(drive(perception, [course], TO_THE_GATE))
    way = [near("slalom_1", -2.8, 0.3), near("slalom_1", -1.5, 0.3)]
    for view, detections, _ in Bench([course]).drive(way, rate=8.0, speed=0.4, start=30.0):
        perception.process(view, [d for d in detections if d.label != "white_pole"])
        before = {p.name: p.id for p in perception.props()}
    [red] = [t for t in perception._poles.tracks if t.id == before["slalom_1"]]
    red.votes["white_pole"] = red.votes["red_pole"] - 3.0
    perception.reset((1.0, 0.5, 0.3))
    assert {p.name: p.id for p in perception.props()}["slalom_1"] == before["slalom_1"]


def test_a_row_found_late_takes_its_place_in_the_order():
    """The first row was missed: the second is the first known, until the first turns up."""
    course, perception = Course(seed=9), Perception(GAME)
    list(drive(perception, [course], TO_THE_GATE))
    second = course.props["slalom_2"]
    bench = Bench([Course({"slalom_2": COURSE["slalom_2"]}, seed=9)])
    props, _ = last(
        drive(
            perception,
            bench,
            [near("slalom_2", -3.0, 0.5), near("slalom_2", -1.4, 0.5)],
            start=40.0,
        )
    )
    first = props["slalom_1"]
    assert np.hypot(*error(first.pose, second.pose)[:2]) < 0.1 and "slalom_2" not in props
    props, _ = last(
        drive(
            perception,
            [course],
            [near("slalom_1", -3.0, 0.5), near("slalom_1", -1.6, 0.5)],
            start=80.0,
        )
    )
    assert props["slalom_2"].id == first.id != props["slalom_1"].id
    assert off(props["slalom_1"], course) < 0.1


@pytest.mark.parametrize("seen", ["all three", "that one and the red one", "that one"])
def test_a_white_pole_that_is_called_red_for_a_while_places_no_row(seen):
    """Lined up on that the vehicle ran into a pole."""
    course, perception = Course({"slalom_1": (8.5, 0.0, 0.0)}, seed=21), Perception(GAME)
    left = course.props["slalom_1"].world((0.0, GAME.props["slalom"]["spacing"], 0.0))[0]
    published = 0
    way = [(3.0, 1.2, -1.1, 0.0), (6.0, 0.9, -1.1, 0.0)]
    for view, detections, _ in Bench([course], Noise(false=0.0)).drive(way, rate=8.0, speed=0.5):
        found = []
        for d in detections:
            x = (
                view.matrix[0, 2]
                + view.matrix[0, 0] * -(left - view.position)[1] / ((left - view.position)[0])
            )
            is_left = abs(d.box[[0, 2]].mean() - x) < 60.0
            if is_left and view.stamp < 2.0:
                d = replace(d, label="red_pole")
            if seen == "all three" or is_left or (seen != "that one" and d.label == "red_pole"):
                found.append(d)
        perception.process(view, found)
        for prop in perception.props():
            published += 1
            assert off(prop, course) < 0.4, f"{prop.name} after {view.stamp:.1f} s"
    assert bool(published) == (seen != "that one")


def test_a_lone_red_pole_is_a_row_square_to_the_way():
    course, perception = Course(seed=10), Perception(GAME)
    bench = Bench([course])
    for view, detections, _ in bench.drive(
        [*TO_THE_GATE, near("gate", 1.0, 0.7), near("slalom_1", -1.5, 0.3)], rate=8.0, speed=0.5
    ):
        perception.process(view, [d for d in detections if d.label != "white_pole"])
    props = {p.name: p for p in perception.props()}
    assert off(props["slalom_1"], course) < 0.1
    assert (
        abs(error(props["slalom_1"].pose, props["gate"].pose)[3]) < 0.02
        and props["slalom_1"].covariance[3, 3] > 0.4**2
    )


def test_a_bin_keeps_its_role_when_the_picture_is_misread_from_close_up():
    course, perception = Course(seed=11), Perception(GAME)
    bench = Bench([course])
    over = [
        near("bins", -1.0, -0.2, z=-0.65),
        near("bins", 0.4, -0.2, z=-0.65),
        near("bins", 0.3, 0.4, z=-0.65),
        near("bins", -0.3, 0.2, z=-0.65),
    ]
    props, _ = last(drive(perception, bench, over, cameras=("down",), rate=5.0, speed=0.3))
    ids = {name: p.id for name, p in props.items() if name.startswith("bin_")}
    assert len(ids) == 4
    flip = {"fire": "blood", "blood": "fire"}
    stay = [
        near("bins", 0.2, 0.0, z=-0.6),
        near("bins", 0.45, 0.2, z=-0.6, yaw=0.1),
        near("bins", 0.2, 0.0, z=-0.6),
    ]
    for view, detections, _ in bench.drive(
        [*stay, *stay, *stay], cameras=("down",), rate=5.0, speed=0.3, start=60.0
    ):
        perception.process(
            view, [Detection(flip.get(d.label, d.label), d.score, d.box) for d in detections]
        )
        now = {p.name: p for p in perception.props()}
        assert {name: p.id for name, p in now.items() if name.startswith("bin_")} == ids
    for name in ids:  # a role's two bins are numbered as they are found
        places = [course.props[f"{name[:-1]}{i}"].pose for i in (1, 2)]
        assert min(np.hypot(*error(now[name].pose, place)[:2]) for place in places) < 0.06


def test_a_bin_stays_though_a_picture_is_lost():
    """Whichever it is: a marker may lie on it, and the others tell where all of them are."""
    course, perception = Course(seed=11), Perception(GAME)
    bench = Bench([course], Noise(false=0.0, miss=0.0))
    way = [near("bins", x, y, z=-0.65) for x, y in ((-1.0, -0.2), (0.4, -0.2), (0.3, 0.4), (0, 0))]
    options = {"cameras": ("down",), "rate": 5.0, "speed": 0.3}
    props, view = last(drive(perception, bench, way, **options))
    names, start = {name for name in props if name.startswith("bin_")}, view.stamp + 0.2
    assert len(names) == 4
    for picture in (t for t in bench.things if t.down_only and t.prop.name == "bins"):
        picture.normal *= -1.0  # it is not seen any more
        still = [way[-1], (*way[-1], 2.0)]
        for props, _ in drive(perception, bench, still, start=start, **options):
            assert names <= set(props)
        picture.normal *= -1.0
        start += 2.2


def test_a_false_picture_beside_the_bins_does_not_hide_them():
    """It was there first, and only what was near it was looked at."""
    course, perception = Course(seed=11), Perception(GAME)
    bench = Bench([course], Noise(false=0.0))
    ghost = course.props["bins"].world((-1.5, -0.9, 0.3))
    square = 0.12 * np.array(
        [(1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, -1.0, 0.0), (-1.0, 1.0, 0.0)]
    )
    bench.false.append(("blood", ghost + square, 0.0, np.inf, False))
    over = ((-1.6, -0.9), (-1.4, -0.8), (0.2, -0.2), (0.3, 0.3), (-0.2, 0.1))
    way = [near("bins", *at, z=-0.65) for at in over]
    options = {"cameras": ("down",), "rate": 5.0, "speed": 0.3}
    list(drive(perception, bench, [way[0], (*way[0], 3.5)], **options))
    [false] = [t for t in perception._crates.tracks if t.confirmed]
    props, _ = last(drive(perception, bench, way, start=3.5, **options))
    assert false in perception._crates.tracks and not false.lost
    found = {name: prop for name, prop in props.items() if name.startswith("bin_")}
    assert len(found) == 4
    for name, prop in found.items():
        assert prop.stamp > false.stamp and prop.times_seen < false.times_seen
        places = [course.props[f"{name[:-1]}{i}"].pose for i in (1, 2)]
        assert min(np.hypot(*error(prop.pose, place)[:2]) for place in places) < 0.08


def test_a_third_picture_corrects_a_wrong_guess_from_two():
    """The first two seemed to be in crates at other heights than they are."""
    course, perception = Course(seed=15), Perception(GAME)
    bench = Bench([course], Noise(false=0.0, miss=0.0))
    over = [
        near("bins", -0.9, -0.3, z=-0.65),
        near("bins", 0.4, -0.2, z=-0.65),
        near("bins", 0.3, 0.4, z=-0.65),
    ]
    list(drive(perception, bench, over, cameras=("down",), rate=5.0, speed=0.3))
    bins = perception._bins
    assert len(bins._of) >= 3
    # As if they had been placed the other way round
    bins._of = {track: (crate + 2) % 4 for track, crate in bins._of.items()}
    names, _ = last(
        drive(
            perception,
            bench,
            [*over[::-1], over[0]],
            cameras=("down",),
            rate=5.0,
            speed=0.3,
            start=60.0,
        )
    )
    for role in GAME.roles:
        for i in (1, 2):
            places = [course.props[f"bin_{role}_{k}"].pose for k in (1, 2)]
            assert (
                min(np.abs(error(names[f"bin_{role}_{i}"].pose, p)[:3]).max() for p in places)
                < 0.06
            )


def test_the_boards_pictures_are_no_bins():
    """From afar one may as well lie on the floor."""
    course, perception = Course(), Perception(GAME)
    way = [near("torpedo_board", -5.0, 0.3, z=-0.8), near("torpedo_board", -3.0, 0.3, z=-0.8)]
    for view, detections, _ in Bench([course]).drive(way, rate=8.0, speed=0.4):
        perception.process(view, [d for d in detections if d.label == "blood"])
        assert not any(p.name.startswith("bin_") for p in perception.props())


def test_two_pictures_name_their_bins_before_the_others_are_known():
    course, perception = Course(seed=12), Perception(GAME)
    bench = Bench([course], Noise(false=0.0))
    crate = course.props["bin_SURVEY_1"].pose
    way = [
        (*(crate[:2] - (0.1, 0.0)), -0.65, 0.0),
        (*(crate[:2] + np.array([0.35, 0.05])), -0.65, 0.0),
    ]
    for view, detections, _ in bench.drive([*way, *way], cameras=("down",), rate=5.0, speed=0.3):
        perception.process(view, [d for d in detections if d.label == "fire"])
    props = {p.name: p for p in perception.props()}
    assert set(props) == {"bin_SURVEY_1"}
    assert off(props["bin_SURVEY_1"], course) < 0.05
    assert (
        props["bin_SURVEY_1"].covariance[3, 3] > 1.0
        and abs(props["bin_SURVEY_1"].pose[2] - crate[2]) < 0.1
    )


def camera_over(place) -> tuple[float, float, float, float]:
    """Where the vehicle is then: the down camera is behind its middle."""
    return place[0] + 0.228, place[1] - 0.079, -0.65, 0.0


def test_what_was_seen_once_may_be_a_crate():
    """The mission stays over it: until it was seen often enough to be one, or it was nothing."""
    course = Course(seed=12)
    perception, bench = Perception(GAME, a_map(course)), Bench([course], Noise(miss=0.0, false=0.0))
    perception.set_start_heading(0.0)
    crate, start = course.props["bin_SURVEY_1"].pose, 0.0

    def over_it(seconds: float, until: float) -> list[dict]:
        """A network that finds one picture every second and a half, until then."""
        nonlocal start
        above = [(*crate[:2], -0.65, 0.0), (*crate[:2], -0.65, 0.0, seconds)]
        after, sightings = [], 0
        for view, found, _ in bench.drive(above, cameras=("down",), rate=5.0, start=start):
            found = [d for d in found if d.label == "fire"]
            if found and start + 1.5 * sightings <= view.stamp < start + until:
                sightings += 1
            else:
                found = []
            perception.process(view, found[:1])
            after.append({p.name: p for p in perception.props()})
        start = view.stamp + 60.0
        return after

    seen = over_it(14.0, 1.0)  # once
    maybe = [props["maybe_bin"] for props in seen if "maybe_bin" in props]
    assert len(maybe) > 6.0 * 5.0 and "maybe_bin" not in seen[-1]
    assert all(p.times_seen == 1 and p.id for p in maybe)
    assert all(np.hypot(*error(p.pose, crate)[:2]) < 0.15 for p in maybe)
    seen = over_it(9.0, 9.0)
    assert {p["maybe_bin"].times_seen for p in seen if "maybe_bin" in p} == {1, 2, 3, 4}
    assert seen[-1]["bin_SURVEY_1"].times_seen >= 5 and "maybe_bin" not in seen[-1]


def test_a_crate_keeps_its_name_though_odometry_slides():
    """Only one of the role's two is in view, and while the DVL is silent odometry goes to where the
    map has the other one. The mission would drop its second marker into the crate with the first."""
    course = Course(seed=12)
    perception, bench = Perception(GAME, a_map(course)), Bench([course], Noise(false=0.0))
    list(drive(perception, bench, TO_THE_GATE))
    one, two = (perception._placed[f"bin_SURVEY_{n}"][0][:3] for n in (1, 2))
    start, slide = course.props["bin_SURVEY_1"].pose[:3], 1.2 * (two - one) * (1, 1, 0)
    above = [(*start[:2], -0.65, 0.0), (*start[:2], -0.65, 0.0, 12.0)]
    named = []
    for view, detections, _ in bench.drive(above, cameras=("down",), rate=8.0, start=60.0):
        slid = slide * np.clip((view.stamp - 63.0) / 6.0, 0.0, 1.0)
        found = [d for d in detections if d.label == "fire"]
        perception.process(replace(view, position=view.position + slid), found)
        named += [p for p in perception.props() if p.name[:4] == "bin_" and p.times_seen]
    assert {(p.name, p.id) for p in named} == {("bin_SURVEY_1", named[0].id)}
    assert np.linalg.norm(named[-1].pose[:3] - start - slide) < 0.1


def test_a_lone_crate_is_told_from_its_twin_by_its_height_and_places_the_others():
    """The map is so far off that the other one with the same picture seems to be nearer."""
    course = Course(seed=12)
    mapped, crate = a_map(course), course.props["bin_SURVEY_1"].pose
    towards = crate[:2] - course.props["bin_SURVEY_2"].pose[:2]
    towards = rot_z(-course.props["gate"].pose[3])[:2, :2] @ towards / np.hypot(*towards)
    for name in [name for name in mapped.props if name.startswith("bin_")]:
        x, y, _ = rot_z(-course.props["gate"].pose[3]) @ (
            course.props[name].pose[:3] - course.props["gate"].pose[:3]
        )
        mapped.props[name][:2] = (x, y) + 0.6 * towards
    perception = Perception(GAME, mapped)
    perception.set_start_heading(0.0)
    bench = Bench([course], Noise(false=0.0))
    way = [(*(crate[:2] + aside), -0.65, 0.0) for aside in ((-0.1, 0.0), (0.35, 0.05), (0.0, 0.3))]
    for view, detections, _ in bench.drive(way, cameras=("down",), rate=5.0, speed=0.3):
        found = [d for d in detections if d.label == "fire"]
        middles = [abs((d.box[0] + d.box[2]) / 2 - 640) for d in found]
        perception.process(view, [found[int(np.argmin(middles))]] if found else [])
        props = {p.name: p for p in perception.props()}
    assert props["bin_SURVEY_1"].times_seen and not props["bin_SURVEY_2"].times_seen
    assert off(props["bin_SURVEY_1"], course) < 0.1
    for name in ("bin_SURVEY_2", "bin_SEARCH_1", "bin_SEARCH_2"):
        assert off(props[name], course) < 0.2, name
        assert spread(props[name].covariance) < 0.25
    # A guess all the same, until it is clear how the four lie
    assert "which" not in props["bin_SURVEY_1"].labels
    over = camera_over(course.props["bins"].pose)
    props, _ = last(
        drive(perception, bench, [over, (*over, 3.0)], start=view.stamp + 1.0, cameras=("down",))
    )
    assert all(p.labels["which"] == "known" for n, p in props.items() if n.startswith("bin_"))


def test_a_crate_that_was_taken_for_its_twin_puts_the_map_right_once_there_is_a_second_one():
    """The map is off by as much as the two are apart. The mission may have put a marker into the first
    by then, so it keeps its name."""
    course = Course(seed=12)
    mapped, gate = a_map(course), course.props["gate"].pose
    one, two = (course.props[f"bin_SURVEY_{n}"].pose for n in (1, 2))
    for name, place in mapped.props.items():
        place[:2] = (rot_z(-gate[3]) @ (course.props[name].pose[:3] - gate[:3]))[:2]
    mapped.gate[:2] += (one - two)[:2]
    perception, bench = Perception(GAME, mapped), Bench([course], Noise(false=0.0))
    perception.set_start_heading(0.0)

    def over(place, start: float):
        at = camera_over(place)
        props, view = last(
            drive(perception, bench, [at, (*at, 3.0)], start=start, cameras=("down",))
        )
        return props, view.stamp + 1.0

    alone, now = over(one, 0.0)
    assert alone["bin_SURVEY_2"].times_seen and "which" not in alone["bin_SURVEY_2"].labels
    assert np.hypot(*error(alone["bin_SURVEY_2"].pose, one)[:2]) < 0.1
    assert off(alone["octagon"], course) > 0.8
    both, _ = over(course.props["bins"].pose, now)
    assert both["bin_SURVEY_2"].labels["which"] == "known"
    for name, there in (("bin_SURVEY_2", one), ("bin_SURVEY_1", two)):
        assert np.hypot(*error(both[name].pose, there)[:2]) < 0.15, name
    assert off(both["octagon"], course) < 0.6


def a_map_with_crates(course: Course, guessed: float) -> CourseMap:
    """Their places are right, and their yaw is so far off."""
    mapped, gate = a_map(course), course.props["gate"].pose
    for name in [name for name in mapped.props if name.startswith("bin_")]:
        x, y, z = course.props[name].pose[:3] - gate[:3]
        yaw = wrap(course.props[name].pose[3] - gate[3] + guessed)
        mapped.props[name][:] = (*(rot_z(-gate[3])[:2, :2] @ (x, y)), z + gate[2], yaw)
    return mapped


@pytest.mark.parametrize("guessed", [0.0, 1.4, -1.4])
def test_where_a_map_has_the_crates_says_how_they_are_turned(guessed):
    """Their yaw may be from the file that somebody copied. The four stand nearly in a square: a quarter
    of a turn on, each would be the other role's."""
    course = Course(seed=12)
    perception = Perception(GAME, a_map_with_crates(course, guessed))
    bench = Bench([course], Noise(false=0.0))
    perception.set_start_heading(0.0)
    over = camera_over(course.props["bins"].pose)
    way = [over, (*over, 2.0)]
    props, _ = last(drive(perception, bench, way, rate=4.0, cameras=("down",)))
    for name in ("bin_SURVEY_1", "bin_SURVEY_2", "bin_SEARCH_1", "bin_SEARCH_2"):
        assert props[name].times_seen and props[name].labels["which"] == "known"
        assert np.hypot(*error(props[name].pose, course.props[name].pose)[:2]) < 0.15, name
    # They are all that is seen so far, and their yaw does not turn the rest of the map
    assert off(props["octagon"], course) < 1.0 and off(props["gate"], course) < 1.0
    assert ("crates" in perception.map_doubt) == (guessed != 0.0)


@pytest.mark.parametrize("guessed", [1.7, np.pi])
def test_a_map_that_has_the_crates_the_wrong_way_round_places_nothing_wrong(guessed):
    """From the other side the four look much the same: only their heights tell, from close by."""
    course = Course(seed=12)
    perception = Perception(GAME, a_map_with_crates(course, guessed))
    perception.set_start_heading(0.0)
    bench, names = Bench([course], Noise(false=0.0)), ("bin_SURVEY_1", "bin_SURVEY_2")
    over = [camera_over(course.props[name].pose) for name in ("bins", *names)]
    way = [stop for place in over for stop in (place, (*place, 3.0))]
    for props, _ in drive(perception, bench, way, rate=4.0, cameras=("down",)):
        for prop in (props[name] for name in names if "which" in props[name].labels):
            # Whichever of the two it calls so
            at = [error(prop.pose, course.props[name].pose) for name in names]
            assert min(np.hypot(*e[:2]) for e in at) < 0.2
    assert all(props[name].labels["which"] == "known" for name in names)
    assert off(props["octagon"], course) < 1.0 and off(props["gate"], course) < 1.0
    assert "cameras have to tell" in perception.map_doubt


@pytest.mark.parametrize("name", [f"bin_{role}_{n}" for role in GAME.roles for n in (1, 2)])
@pytest.mark.parametrize(("twin", "off"), [(False, 0.0), (False, 0.75), (True, 0.0)])
def test_a_crate_that_is_alone_on_the_map_keeps_its_name(name, twin, off):
    """The next run took it for its twin, as the map says nothing of that one, or as odometry was off by
    more than half of how far these are apart, and wrote it down under both names. The third then
    dropped both markers into it. If it is the twin that the map has, this is the other one."""
    course = Course(seed=12)
    mapped, crate = a_map_with_crates(course, 0.0), course.props[name].pose
    only = f"{name[:-1]}{3 - int(name[-1])}" if twin else name
    mapped.props[only][0] += off
    props = {k: v for k, v in mapped.props.items() if k == only or not k.startswith("bin_")}
    perception = Perception(GAME, replace(mapped, props=props, unturned=frozenset({only})))
    perception.set_start_heading(0.0)
    x, y, *still = camera_over(crate)
    way = [(x - 0.1, y, *still), (x + 0.1, y, *still, 2.0), (x, y + 0.1, *still, 2.0)]
    bench = Bench([course], Noise(miss=0.0, false=0.0))
    for view, detections, _ in bench.drive(way, rate=8.0, cameras=("down",)):
        # Nothing but the picture right below
        x, y, z = (crate[:3] - (0.0, 0.0, 0.25) - view.position) @ view.rotation
        at = view.matrix[:2, :2] @ (x / z, y / z) + view.matrix[:2, 2]
        boxes = [(d, (np.array(d.box[:2]) + d.box[2:]) / 2.0) for d in detections]
        perception.process(view, [d for d, middle in boxes if math.dist(at, middle) < 120.0])
    seen = [p.name for p in perception.props() if p.name.startswith("bin_") and p.times_seen]
    assert seen == [name]


def test_in_a_deeper_pool_things_stand_deeper():
    """Its depth is measured, not the game's."""
    course, perception = Course(seed=18, floor=-3.9), Perception(GAME)
    perception.floor = -3.95
    above = waypoints("bins", (-0.9, -0.3), (0.4, -0.2), (0.3, 0.4), z=-2.45)
    way = [*waypoints("torpedo_board", (-3.0, 0.4), (-1.8, 0.1), z=-3.0), *above]
    props, _ = last(
        drive(perception, [course], way, cameras=("front", "down"), rate=5.0, speed=0.3)
    )
    for name in ("torpedo_board", "bin_SURVEY_1", "bin_SURVEY_2", "bin_SEARCH_1", "bin_SEARCH_2"):
        places = [course.props[name].pose]
        if name.startswith("bin_"):  # numbered as they are found
            places = [course.props[f"{name[:-1]}{i}"].pose for i in (1, 2)]
        assert min(np.linalg.norm(error(props[name].pose, p)[:3]) for p in places) < 0.1, name


def test_an_object_picked_up_is_gone_from_the_table():
    course, perception = Course(seed=13), Perception(GAME)
    bench = Bench([course], Noise(false=0.0))
    hover = [
        near("octagon", 0.0, 0.0, z=-0.6),
        near("octagon", 0.4, 0.1, z=-0.6),
        near("octagon", 0.2, -0.1, z=-0.6),
    ]
    props, view = last(drive(perception, bench, hover, cameras=("down",), rate=5.0, speed=0.2))
    objects = {f"object_{role}_{i}" for role in GAME.roles for i in (1, 2)}
    assert objects <= set(props) and all(off(props[name], course) < 0.04 for name in objects)
    # In the jaws it is seen large, next to the camera
    [plug] = [t for t in bench.things if t.label == "plug"]
    plug.outline += np.array([0.0, 0.0, 0.55])
    bench.outlines = np.concatenate([t.outline for t in bench.things])
    props, _ = last(
        drive(
            perception,
            bench,
            [hover[2], hover[0], hover[2], hover[1]],
            cameras=("down",),
            rate=5.0,
            speed=0.2,
            start=view.stamp + 0.2,
        )
    )
    assert "object_SURVEY_2" not in props and objects - {"object_SURVEY_2"} <= set(props)


@pytest.mark.parametrize("silent", [1.2, 3.0])
def test_objects_are_where_they_are_seen_now(silent):
    """The DVL was silent, and odometry moved by half of what they are apart. Each that is seen again
    before anybody takes that for possible is a new track at first, but the old one, which could still
    be anywhere there, is not what the mission goes by."""
    course, perception, stamp = Course(seed=13), Perception(GAME), 0.0
    hover = waypoints("octagon", (0.1, 0.0), (0.0, 0.1), (0.1, -0.1), z=-0.6)
    bench, shift = Bench([course], Noise(false=0.0)), np.array([0.12, -0.1, 0.0, 0.0])

    def look(seconds, moved, measured=0.0):
        """The DVL is back when it has gone on for so long."""
        nonlocal stamp
        way = [*hover, (*hover[-1], seconds)]
        for view, detections, _ in bench.drive(way, cameras=("down",), rate=5.0, start=stamp):
            if view.stamp >= stamp + measured:
                perception.heard_dvl(view.stamp)
            perception.process(replace(view, position=view.position + moved[:3]), detections)
            props = {p.name: p for p in perception.props()}
        stamp = view.stamp + silent  # out of sight, as it surfaces and comes back
        return {name: prop for name, prop in props.items() if name.startswith("object_")}

    before, after = look(4.0, 0.0 * shift), look(4.0, shift, 3.0 - silent)
    assert len(before) == len(after) == 4
    for name, prop in after.items():
        away = error(prop.pose, course.props[name].pose + shift)
        assert np.hypot(*away[:2]) < 0.04 and prop.id == before[name].id


def test_an_object_that_is_misread_for_a_while_is_not_the_other():
    """A plug that is called a bandage for two seconds, with the bandage in view."""
    course, perception = Course(seed=13), Perception(GAME)
    hover = waypoints("octagon", (0.1, 0.0), (0.0, 0.1), (0.1, -0.1), z=-0.6) * 2
    for view, detections, _ in Bench([course], Noise(false=0.0)).drive(
        hover, cameras=("down",), rate=5.0, speed=0.1
    ):
        if view.stamp < 2.0:
            detections = [
                replace(d, label="bandage") if d.label == "plug" else d for d in detections
            ]
        perception.process(view, detections)
        props = {p.name: p for p in perception.props()}
        assert all(off(p, course) < 0.06 for p in props.values() if p.name.startswith("object_"))
    assert {"object_SURVEY_2", "object_SEARCH_2"} <= set(props)


@pytest.mark.parametrize("wrong", [(0.0, 2.0), (6.0, 8.0)], ids=["at first", "later"])
def test_an_object_is_never_dropped_into_the_wrong_basket(wrong):
    """A model takes both baskets' pictures for each other's for two seconds: until it is clear how
    the table is turned there is no basket."""
    course, perception = Course(seed=19), Perception(GAME)
    other = {"warning": "helmet", "helmet": "warning"}
    hover = waypoints("octagon", (0.1, 0.0), (-0.1, 0.1), (0.1, -0.1), z=-0.5) * 3
    seen = {}
    for view, detections, _ in Bench([course], Noise(false=0.0)).drive(
        hover, cameras=("down",), rate=5.0, speed=0.1
    ):
        if wrong[0] <= view.stamp < wrong[1]:
            detections = [replace(d, label=other.get(d.label, d.label)) for d in detections]
        perception.process(view, detections)
        props = {p.name: p for p in perception.props()}
        if "basket_SURVEY" in props:
            seen[view.stamp] = off(props["basket_SURVEY"], course)
    assert max(seen.values()) < 0.1 and min(seen) < 6.0


def test_a_board_taken_to_be_turned_the_other_way_comes_round():
    """From afar and aside it looks much the same, and once that is believed each sighting is bent
    to it."""
    course, perception = Course(seed=20), Perception(GAME)
    aside = waypoints("torpedo_board", (-2.6, 2.0, -0.65), (-2.4, 1.8, -0.65), (-2.0, 1.6, -0.65))
    bench = Bench([course])
    props, view = last(drive(perception, bench, aside[:2], speed=0.2))
    [track] = perception._boards.tracks
    best = track.estimates[0]
    x, y = best.mean[:2] - view.position[:2]
    best.mean[3] = 2.0 * np.arctan2(y, x) - best.mean[3]
    turned = error(best.mean, course.props["torpedo_board"].pose)[3]
    assert abs(turned) > 1.0
    after, _ = last(drive(perception, bench, aside[1:], speed=0.1, start=view.stamp + 0.1))
    assert after["torpedo_board"].id == props["torpedo_board"].id
    now = error(after["torpedo_board"].pose, course.props["torpedo_board"].pose)
    assert abs(now[3]) < 0.15 and after["torpedo_board"].labels["layout"] == course.layout


def test_what_looks_like_a_sheet_is_no_board():
    """Last season's networks take pool walls for one, but find no openings on them."""
    perception, bench = Perception(GAME), Bench([Course({"gate": COURSE["gate"]})])
    bench.add_false("torpedo_board", (4.5, 1.6, -1.2), (0.6, 0.6))
    way = [(0.5, 0.0, -1.1, 0.2), (2.5, 0.3, -1.1, 0.3)]
    assert not any("torpedo_board" in props for props, _ in drive(perception, bench, way))
    assert perception._boards.tracks


def where_the_map_has_a_board(false: list[tuple]) -> bool:
    """Goes there. There is none, but only what is taken for parts of one: a label, how far behind,
    to the left of and above the board's place it is, and its size. Whether that is a board."""
    mapped, bench = Course(seed=1), Bench([Course({"gate": COURSE["gate"]})], Noise(false=0.0))
    x, y, z, _ = mapped.props["torpedo_board"].pose
    for label, behind, left, up, size, corners in false:
        bench.add_false(label, (x + behind, y + left, z + up), (size, size), corners=corners)
    perception = Perception(GAME, a_map(mapped))
    perception.set_start_heading(0.0)
    way = [near("torpedo_board", -4.0, 0.0, 0.0), near("torpedo_board", -2.0, 0.0, 0.0)]
    found = [props["torpedo_board"].times_seen for props, _ in drive(perception, bench, way)]
    assert perception._boards.tracks or len(false) > 1
    return any(found)


@pytest.mark.parametrize("corners", [False, True])
@pytest.mark.parametrize("left", [-1.5, 2.0])
def test_a_sheet_is_one_thing_of_a_board(left, corners):
    """Near where the map has a board two are enough, but not two of a sheet's corners."""
    assert not where_the_map_has_a_board([("torpedo_board", 0.0, left, 0.0, 0.6, corners)])


@pytest.mark.parametrize(
    ("size", "apart", "turn", "up"),
    [(0.15, 0.4, 135, 0.0), (0.25, 0.4, 0, 0.0), (0.15, 0.7, 90, 0.4), (0.25, 1.0, 45, 0.4)],
)
def test_two_lamps_are_no_board(size, apart, turn, up):
    """Some two of its openings are always more like them than the others are, but these are farther
    apart, or higher up, than any."""
    left, above = rot_z(np.radians(turn))[:2, 0] * apart / 2.0
    lamps = [("opening", 1.5, k * left, up + k * above, size, False) for k in (-1, 1)]
    assert not where_the_map_has_a_board(lamps)


@pytest.mark.parametrize("wheels", [2, 3, 4])
def test_the_wheels_printed_on_a_board_do_not_move_it(wheels):
    """Networks take those of the fire engine and of the ambulance for openings, from close by, where
    of the real ones there are few in the image. Two of them are to each other as two openings are
    that stand 1.4 m behind the board."""
    course = Course(layout="v1")
    perception = Perception(GAME, a_map(course))
    perception.set_start_heading(0.0)
    way = [near("torpedo_board", -2.5, 0.0, 0.0), near("torpedo_board", -1.1, 0.0, 0.0)]
    before, view = last(drive(perception, [course], way, Noise(false=0.0)))
    board, there = course.props["torpedo_board"], before["torpedo_board"]
    assert there.times_seen > 5 and off(there, course) < 0.05
    printed = Bench([Course({"gate": COURSE["gate"]})], Noise(false=0.0))
    for at in ((-0.131, 0.124), (-0.2385, 0.124), (0.234, -0.256), (0.1215, -0.257))[:wheels]:
        printed.add_false("opening", board.world((0.0, *at)), (0.05, 0.05))
    still = [way[1], (*way[1], 3.0)]
    for props, _ in drive(perception, printed, still, start=view.stamp + 0.1):
        assert np.linalg.norm(props["torpedo_board"].pose[:3] - there.pose[:3]) < 0.05


def test_a_network_misses_only_what_it_finds():
    """The openings' was the only one that found the board. That the pictures' does not is no
    news."""
    course, perception = Course(), Perception(GAME)
    way = [near("torpedo_board", -3.2, 0.3), near("torpedo_board", -2.4, 0.0)]
    for view, detections, _ in Bench([course], Noise(false=0.0)).drive(way, rate=8.0, speed=0.3):
        perception.process(view, [d for d in detections if d.label == "opening"])
    view, props = look(perception, view, 4.0, frozenset({"fire", "blood"}))
    assert "torpedo_board" in props
    view, props = look(perception, view, 1.5, frozenset({"opening"}))
    assert "torpedo_board" not in props


def test_openings_wait_for_the_layout():
    course, perception = Course(seed=14, layout="v2"), Perception(GAME)
    bench = Bench([course])
    pictures = set(GAME.pictures("v1"))
    way = [near("torpedo_board", -3.0, 0.4), near("torpedo_board", -2.2, 0.2)]
    for view, detections, _ in bench.drive(way, rate=8.0, speed=0.3):
        perception.process(view, [d for d in detections if d.label not in pictures])
    props = {p.name: p for p in perception.props()}
    assert set(props) == {"torpedo_board"} and "layout" not in props["torpedo_board"].labels
    props, _ = last(
        drive(
            perception,
            bench,
            [near("torpedo_board", -2.2, 0.2), near("torpedo_board", -1.5, 0.0)],
            start=30.0,
            speed=0.3,
        )
    )
    for name in ("opening_SURVEY_large", "opening_SEARCH_small"):
        assert off(props[name], course) < 0.03 and props[name].id == props["torpedo_board"].id


# What missions ask


def test_recent_sightings_are_counted():
    course, perception = Course(), Perception(GAME)
    props, view = last(drive(perception, [course], TO_THE_GATE, Noise(miss=0.0)))
    assert props["gate"].labels["recent"] in {"23", "24", "25"}
    assert perception.fresh("gate", view.stamp - 1.01) in {8, 9}
    assert perception.fresh("torpedo_board", 0.0) == 0
    [later] = [p for p in perception.props(view.stamp + 10.0) if p.name == "gate"]
    assert later.labels["recent"] == "0"
    assert later.covariance[0, 0] > props["gate"].covariance[0, 0]


def test_nothing_raises_on_garbage():
    rng = np.random.default_rng(0)
    course, perception = Course(), Perception(GAME)
    good = [
        (view, detections)
        for view, detections, _ in Bench([course]).drive(
            [*TO_THE_GATE, near("gate", 1.0, 0.0), near("torpedo_board", -2.0, 0.0)],
            rate=2.0,
            cameras=("front", "down"),
        )
    ]
    odd = [0.0, np.nan, np.inf, -np.inf, 1e300, -5.0, 1e-300]
    for view, detections in good:
        rotation, position, matrix, stamp = (
            view.rotation.copy(),
            view.position.copy(),
            view.matrix.copy(),
            view.stamp,
        )
        kind = rng.integers(8)
        if kind == 0:
            rotation[rng.integers(3), rng.integers(3)] = rng.choice(odd)
        elif kind == 1:
            position[rng.integers(3)] = rng.choice(odd)
        elif kind == 2:
            matrix[0, 0] = rng.choice(odd)
        elif kind == 3:
            stamp = rng.choice([np.nan, np.inf, -1.0])
        broken = list(detections)
        for _ in range(3):
            label = str(rng.choice([*LABELS, "nonsense"]))
            box = rng.uniform(-100, 2000, 4)
            box[rng.integers(4)] = rng.choice([*odd, box[0]])
            keypoints = rng.uniform(-10, 2000, (int(rng.integers(0, 14)), 3))
            shaped = [None, None, keypoints, keypoints, keypoints.ravel(), keypoints[None]]
            score = float(rng.choice([0.5, np.nan]))
            broken.append(Detection(label, score, box, shaped[rng.integers(len(shaped))]))
        measured = perception.process(
            View(view.camera, stamp, rotation, position, matrix, view.distortion, view.size), broken
        )
        for m in measured:
            assert (
                np.isfinite(m.pose).all()
                and np.isfinite(m.covariance).all()
                and max(m.detections) < len(broken)
            )
        for prop in perception.props():
            assert (
                np.isfinite(prop.pose).all() and (np.linalg.eigvalsh(prop.covariance) > -1e-9).all()
            )
    assert perception.skipped["view"] and perception.skipped["detection"]
    assert perception.process(View("rear", 1e6, np.eye(3), np.zeros(3), *LENS), []) == []


def test_a_model_gone_wild_does_not_drown_the_others():
    """Its best are taken in, and what the others find."""
    course, perception, rng = Course(), Perception(GAME), np.random.default_rng(0)
    for view, detections, _ in Bench([course]).drive(TO_THE_GATE, rate=4.0, speed=0.6):
        corners = rng.uniform((0, 0), (1700, 900), (300, 2))
        wild = [Detection("opening", rng.uniform(0.3, 0.4), np.r_[c, c + 60.0]) for c in corners]
        measured = perception.process(view, [*wild, *detections])
        assert sum(len(m.detections) for m in measured) <= 60
    assert perception.skipped["detection"] > 1000
    props = {p.name: p for p in perception.props()}
    assert off(props["gate"], course) < 0.1


def test_memory_is_bounded():
    """Ten minutes of nothing but false detections."""
    rng, perception = np.random.default_rng(0), Perception(GAME)
    ahead = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])
    for i in range(400):
        corners = rng.uniform((0, 0), (1700, 900), (6, 2))
        found = [
            Detection(str(rng.choice(LABELS)), 0.6, np.array([*c, *(c + rng.uniform(20, 300, 2))]))
            for c in corners
        ]
        at = np.array([10.0 * np.sin(i / 90), 8.0 * np.cos(i / 70), -1.0])
        perception.process(View("front", 1.5 * i, rot_z(i / 25) @ ahead, at, *LENS), found)
        perception.props()
    tracks = [t for tracker in perception._trackers() for t in tracker.tracks]
    assert len(tracks) <= sum(tracker.most for tracker in perception._trackers())
    assert max(len(t.sightings) for t in tracks) <= 250 if tracks else True
    assert len(perception._before) <= perception._gates.most
