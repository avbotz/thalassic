"""What missions are told of the props as the vehicle swims along a course. After every step
``Swim`` checks the laws, and that nothing is farther off than Perception says that it may be."""

import itertools
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pytest
from pool import CAMERAS, DOWN, FRONT, GAME, NEIGHBOUR, PLACES, Course, Errors, box_of, turned
from swim import Odometry, Swim

from sub_vision.detection import Detection

# What a gyro and a DVL are off by at most, by their data sheets
SCALE, DRIFT, SHARE = 0.003, math.radians(1.0) / 60.0, 0.01
# The optical axes of a level camera: right, down, ahead
LOOKING_AHEAD = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def swim_everywhere(turned_by=0.0, frames_move=(), **options) -> Swim:
    """Along the whole course, with another one on either side."""
    course = Course(layout="v2", seed=1, turned_by=turned_by)
    others = [Course(aside=side, seed=50, turned_by=turned_by) for side in (NEIGHBOUR, -NEIGHBOUR)]
    swim, frames_move = Swim(course, *others, seed=1, **options), list(frames_move)
    swim.perception.set_start_heading(turned_by)
    for _ in swim.to(*course.way(), turn=0.7):
        if frames_move and swim.time > frames_move[0]:
            swim.begin_at(3.0, -1.0, 0.1 * frames_move.pop(0))
    return swim


@pytest.fixture(scope="module")
def tour() -> Swim:
    return swim_everywhere()


def test_every_prop_is_found_where_it_is(tour):
    assert tour.seen() == set(tour.props) == set(GAME.prop_names())
    for name in tour.props:
        x, y, z, yaw = np.abs(tour.error(name))
        assert math.hypot(x, y) < 0.12 and z < 0.06, name
        assert yaw < 0.1 or name.startswith("object"), name  # which way those lie nobody asks
    crates = [f"bin_{role}_{i}" for role in GAME.roles for i in (1, 2)]
    assert {name: prop.labels for name, prop in tour.props.items() if prop.labels} == {
        "gate": {"left_panel": "SURVEY", "right_panel": "SEARCH"},
        "torpedo_board": {"layout": "v2"},
        "octagon": {"yaw": "known"},
        **{name: {"which": "known"} for name in crates},
    }
    assert len({tour.props[name].id for name in crates}) == 4


def test_no_direction_no_order_and_no_origin_is_special(tour):
    """The same course again, but it lies another way from the release, the detections of every
    picture come in another order, and odom's origin is moved four times on the way."""
    twin = swim_everywhere(turned_by=2.2, frames_move=(4.0, 15.0, 30.0, 60.0), order=1)
    assert twin.props.keys() == tour.props.keys()
    turn = np.eye(4)
    turn[:3, :3] = turned(np.eye(3), 2.2 + twin.odometry.yaw).T  # from the first odom to this one
    for name, prop in twin.props.items():
        first = tour.props[name]
        assert (prop.times_seen, prop.labels) == (first.times_seen, first.labels)
        np.testing.assert_allclose(twin.error(name), turn @ tour.error(name), atol=3e-3)
        expected = turn @ first.covariance @ turn.T
        np.testing.assert_allclose(prop.covariance, expected, atol=0.02 * first.covariance.max())


# --- How well


@dataclass(frozen=True)
class Approach:
    """Waypoints in the prop's frame, and what to expect at their end: half of the runs come within
    ``near`` [m] and ``turn`` [deg], and all of them within three times that."""

    name: str
    prop: str
    way: tuple
    near: float
    turn: float
    z: float = -1.1
    camera: str = FRONT
    only: tuple[str, ...] = ()  # the labels that are found, if not all
    course: dict = field(default_factory=dict)


FROM_AHEAD = ((-4.8, 0.2), (-2.5, 0.1))
BOARD = {"prop": "torpedo_board", "z": -1.2}
APPROACHES = (
    Approach("gate by its pictures", "gate", FROM_AHEAD, 0.07, 3.5, only=tuple(GAME.art["gate"])),
    # In 2026 its panels hung 0.78 m to either side, not where the drawing has them
    Approach("gate", "gate", FROM_AHEAD, 0.05, 2.5, course={"hung": (0.062, 0.09)}),
    Approach("gate from aside", "gate", ((-3.7, -2.0), (-2.3, -1.8)), 0.08, 3.0),
    Approach("row", "slalom_1", ((-3.5, 0.6), (-1.2, 0.7)), 0.035, 1.5),
    Approach("marker below", "path_1", ((-0.5, -0.1), (0.7, 0.1)), 0.02, 0.7, -0.6, DOWN),
    Approach("marker ahead", "path_1", ((-3.2, -0.1), (-1.8, 0.1)), 0.07, 1.5),
    Approach("bins", "bins", ((-0.9, -0.3), (0.4, -0.2), (0.3, 0.4)), 0.025, 0.7, -0.65, DOWN),
    Approach("board", way=((-4.8, 0.5), (-1.8, 0.05)), near=0.02, turn=3.0, **BOARD),
    Approach(
        "board from aside", way=((-2.8, 2.3, -0.7), (-1.7, 1.4, -0.7)), near=0.04, turn=3.0,
        **BOARD,
    ),
    # What last season's network finds of it, from one place: watching for longer makes it no surer
    Approach(
        "board, still", way=((-2.4, 0.0), (-2.4, 0.0, 0.0, 12.0)), near=0.04, turn=5.0,
        only=("fire", "blood", "opening"), **BOARD,
    ),
)  # fmt: skip


@pytest.mark.parametrize("approach", APPROACHES, ids=lambda approach: approach.name)
def test_an_approach_ends_as_near_as_missions_need_and_as_sure_as_it_may(approach):
    """With errors that are the same all the way in, or for some seconds."""
    off, surprises = [], []
    for seed in range(6):
        left, layout = ("SURVEY", "SEARCH")[seed % 2], ("v1", "v2")[seed % 2]
        places = {name: PLACES[name] for name in ("gate", approach.prop)}
        course = Course(places, left, layout, seed=seed, **approach.course)
        errors = Errors(fade=(math.inf, 5.0)[seed % 2], mounted=0.4, false=0.0)
        swim = Swim(course, errors=errors, seed=seed, gate_within=30.0)
        swim.surest = 9.0
        if approach.only:
            swim.report = lambda _, found: [d for d in found if d.label in approach.only]
        way = [(*course.near(approach.prop, *at[:3], z=approach.z), *at[3:]) for at in approach.way]
        swim.swim(*way, speed=0.4, cameras=[approach.camera])

        names = [name for name in course.poses if name.startswith(approach.prop.rstrip("s"))]
        names = [name for name in names if name != "bins"]
        assert set(names) <= swim.seen()
        off += [swim.error(name) for name in names]
        surprises += swim.surprises[-len(names) :]
        shown = {k: v for name in names for k, v in swim.props[name].labels.items()}
        assert shown.get("left_panel", left) == left and shown.get("layout", layout) == layout
    x, y, z, yaw = np.abs(off).T
    for wrong, limit in ((np.hypot(x, y), approach.near), (np.degrees(yaw), approach.turn)):
        assert np.median(wrong) < limit and wrong.max() < 3.0 * limit
    assert z.max() < 0.06
    assert 0.05 < np.mean(surprises) < 2.0


def test_what_the_released_network_made_of_a_gate_places_it():
    """gate_pose on renders of the simulator's gate, every half metre on the way in. Beyond 10 m it
    is up to 4 m and 49 degrees off."""
    recorded = np.load(Path(__file__).parent / "gate_pose_approaches.npz")
    names = ("approach", "gate", "keypoints", "score")
    for approach, first in (("A", 14.0), ("B", 11.0)):  # [m] from the gate
        swim = Swim(Course({"gate": (14.5, 0.0, 0.0)}), gate_within=20.0)
        swim.course.poses["gate"][2] = -0.25
        camera, noise = swim.cameras["front"], np.random.default_rng(0)
        for name, gate, keypoints, score in zip(*(recorded[n] for n in names), strict=True):
            if name != approach or gate[0] > first:
                continue
            for _ in range(8):  # pictures from each place
                swim.time += 0.125
                points = keypoints + noise.normal(size=(12, 3)) * (1.0, 1.0, 0.0)
                box = box_of(points[:, :2])
                found = [Detection("gate", float(score), box, points)] if score > 0.0 else []
                at = swim.course.poses["gate"][:3] - turned(gate[:3], -gate[3])
                view = replace(camera.view(np.zeros(4), swim.time), position=at)
                view = replace(view, rotation=turned(LOOKING_AHEAD, -gate[3]).T)
                swim.take_in(view, found)
                swim.check()
        assert swim.off("gate") < 0.06 and abs(swim.error("gate")[3]) < math.radians(2.0)


# --- What is lost for a while


@dataclass(frozen=True)
class Loss:
    """Nothing is found of a prop, right in front of it, for so many ``seconds``."""

    name: str
    seconds: float
    gone: bool  # by the end of that
    prop: str = "torpedo_board"
    camera: str = FRONT  # whose pictures come meanwhile
    finds: tuple[str, ...] = ()  # the only labels that were found of it, if not all
    looks_for: frozenset[str] | None = None  # what the networks look for meanwhile, None: all


OPENINGS, PICTURES = frozenset({"opening"}), frozenset({"fire", "blood"})
LOSSES = (
    Loss("a moment", 0.75, False),
    Loss("for longer", 1.5, True),
    Loss("the camera", 9.0, False, camera=DOWN),
    Loss("its networks have no turn", 9.0, False, looks_for=frozenset({"red_pole"})),
    Loss("a network that never found it", 9.0, False, finds=("opening",), looks_for=PICTURES),
    Loss("the network that found it", 1.5, True, finds=("opening",), looks_for=OPENINGS),
    # Its networks miss it often, and nothing is better than the only one
    Loss("the gate", 9.0, False, prop="gate"),
)


@pytest.mark.parametrize("loss", LOSSES, ids=lambda loss: loss.name)
def test_what_is_not_seen_where_it_should_be_is_given_up_and_found_again(loss):
    course, prop = Course(), loss.prop
    there = course.near(prop, -2.4, 0.0)
    swim = Swim(course, errors=Errors(miss=0.0, false=0.0))

    def finds(_, found):
        return [d for d in found if not loss.finds or d.label in loss.finds]

    swim.report = finds
    before = swim.swim(course.near(prop, -3.6, 0.3), there, rate=8.0, cameras=[FRONT])[prop]
    swim.report, swim.looks_for = lambda *_: [], loss.looks_for
    swim.swim(there, (*there, loss.seconds), rate=8.0, cameras=[loss.camera])
    assert (prop in swim.props) != loss.gone
    swim.report, swim.looks_for = finds, None
    after = swim.swim(there, (*there, 1.0), rate=8.0, cameras=[FRONT])[prop]
    assert after.id == before.id and after.times_seen > before.times_seen


# Whichever way both errors add up, and by more than a gate is thought to be off
@pytest.mark.parametrize(("seconds", "turns", "drift"), [(300, 4, DRIFT), (600, -8, -DRIFT)])
def test_odometry_drifts_and_the_way_home_is_found_all_the_same(seconds, turns, drift):
    """For as long as nobody sees them props become as unsure as they are off, and the gate that is
    seen from behind then is the one that was passed on the way out."""
    course = Course(seed=3)
    swim = Swim(course, seed=3, odometry=Odometry(SCALE, drift, SHARE))
    before = swim.swim(*course.way("gate", "slalom"), cameras=[FRONT])["gate"]
    swim.surprises.clear()
    swim.away(seconds, turns)
    assert swim.off("gate") > 1.2 and 0.5 < np.mean(swim.surprises) < 2.0
    swim.surest = None  # by now one row of the slalom may be where another was
    home = [course.near("gate", x, 0.5, math.pi) for x in (6.0, 1.6)]
    swim.swim(*home, cameras=[FRONT])
    after = swim.props["gate"]
    assert after.id == before.id and after.times_seen > before.times_seen
    assert after.labels == before.labels
    assert swim.off("gate") < 0.15 and abs(swim.error("gate")[3]) < 0.05


@pytest.mark.parametrize("prop", ["torpedo_board", "slalom_1"])
def test_what_odometry_drifted_from_is_the_same_prop_when_it_is_seen_again(prop):
    course = Course({name: PLACES[name] for name in ("gate", prop)}, seed=3)
    swim = Swim(course, seed=3, odometry=Odometry(SCALE, DRIFT, SHARE))
    towards = [course.near(prop, -3.1, 0.4), course.near(prop, -1.9, 0.3)]
    before = swim.swim(*towards, cameras=[FRONT])[prop]
    swim.away(300, 4)
    assert swim.off(prop) > 1.0
    after = swim.swim(*towards, cameras=[FRONT])[prop]
    assert after.id == before.id and after.times_seen > before.times_seen
    assert swim.off(prop) < 0.1


# --- Anything at any time


@pytest.mark.parametrize("seed", range(4))
def test_whatever_happens_on_the_way_what_it_says_is_right(seed):
    """The story is printed if it is not."""
    random = np.random.default_rng(seed)
    left, layout = str(random.choice(list(GAME.roles))), str(random.choice(GAME.layouts))
    direction, floor = random.uniform(-3.0, 3.0), random.uniform(-3.5, -2.0)
    course = Course(left=left, layout=layout, floor=floor, turned_by=direction, seed=seed)
    known = course.measured(seed=seed) if seed % 2 else None
    swim = Swim(course, known=known, seed=seed, errors=Errors(miss=0.3, false=0.1))
    swim.perception.floor = floor
    swim.perception.set_start_heading(direction + random.normal(0.0, 0.1))
    places = ["gate", *sorted(random.choice(["slalom", "bins", "torpedo_board"], 2, replace=False))]
    no_number = Detection("gate", 0.9, np.full(4, np.nan))
    print(f"{direction=:.2f} {floor=:.2f} {left} {layout} map: {seed % 2} by way of {places}")

    dark = dict.fromkeys(CAMERAS, 0.0)  # until when [s]
    way = course.way(*places)
    for a, b in itertools.pairwise(way):
        event = random.choice(["a camera is dark", "odom moves", "nothing is found", "no numbers"])
        print(f"{swim.time:5.1f} s: {event}")
        swim.report = lambda _, found: found
        if event == "no numbers":
            swim.report = lambda _, found: [no_number, *found]
            lost = replace(
                swim.cameras["front"].view(np.zeros(4), swim.time), position=np.full(3, np.nan)
            )
            assert swim.perception.process(lost, []) == []
        if event == "a camera is dark":
            dark[str(random.choice(CAMERAS))] = swim.time + random.uniform(0.5, 4.0)
        elif event == "odom moves":
            swim.begin_at(*random.uniform(-3.0, 3.0, 3))
        elif event == "nothing is found":
            until = swim.time + random.uniform(0.3, 3.0)
            swim.report = lambda view, found, until=until: found if view.stamp > until else []
        cameras = tuple(camera for camera in CAMERAS if swim.time >= dark[camera])
        swim.swim(a, b, cameras=cameras or [FRONT])
    # Once all is well it finds what there is
    swim.report = lambda _, found: found
    swim.swim(way[-1], *way[-3:])
    last = {"slalom": "slalom_3", "bins": "bin_SURVEY_1"}.get(places[-1], places[-1])
    assert {"gate", last} <= swim.seen()
