"""Which of the things that look alike is the prop, and which is ours. ``Swim`` checks that whatever
is published is really there, under that name and on our course; here is where that is hard."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pytest
from pool import DOWN, FRONT, GAME, PLACES, Course, Decoy, Errors, on
from swim import Swim

RELEASE = (0.0, 0.0, -1.1, 0.0)


def only(*labels: str) -> Callable:
    return lambda _, found: [d for d in found if d.label in labels]


def without(*labels: str) -> Callable:
    return lambda _, found: [d for d in found if d.label not in labels]


def decoys_only(_, found):
    return [d for d in found if d.score == 0.6]


def boxes_only(_, found):
    return [replace(d, keypoints=None) for d in found if d.label == "gate"]


def left_is_red(view, found):
    """The leftmost pole in the picture is, at first."""
    poles = sorted((d for d in found if d.label.endswith("pole")), key=lambda d: d.box[0])
    if view.stamp < 2.0 and poles:
        return [*poles[1:], replace(poles[0], label="red_pole")]
    return found


# --- The gate

IN_LANE = [RELEASE, (1.0, 0.0, -1.1, 0.0), (1.0, 0.0, -1.1, 0.0, 14.0)]
SPIN = [RELEASE, (0.0, 0.0, -1.1, 1.3 * math.tau)]
STILL = [(1.0, 0.0, -1.1, 0.0), (1.0, 0.0, -1.1, 0.0, 5.0)]
BESIDE = Decoy("gate", (3.0, 2.0, -0.9), (2.4, 1.3), since=1.0, until=3.0)
IN_THE_SLALOM = Decoy("gate", (6.3, 0.3, -0.9), (2.9, 1.5))
FAR_AWAY = tuple(
    Decoy("gate", (x, y, -0.9), (2.9, 1.5)) for x in (10, 13) for y in (-5, -2.5, 0, 2.5, 5)
)


@dataclass(frozen=True)
class Gate:
    """Our gate's place, what the crew said of it, and what else there is."""

    name: str
    way: list
    ours: bool  # whether it is seen in the end; else none is
    place: tuple = (3.8, 0.4, 0.1)
    heading: float | None = None
    mapped: bool = False
    other: tuple | None = None  # the next course's
    decoys: tuple[Decoy, ...] = ()
    report: Callable = lambda _, found: found


GATES = (
    Gate("a false one beside it", IN_LANE, True, decoys=(BESIDE,)),
    Gate("ten beyond it", [RELEASE, (1, 0, -1.1, 0, 4)], True, decoys=FAR_AWAY),
    # Such a box may be of a gate that is turned one way or the other
    Gate("only a box, and aside", [(0, 0, -1.1, -0.9), (0, 0, -1.1, -0.9, 9)], True, (4, -3, 0),
         report=boxes_only),
    # From the dock the next course's is in view before ours is
    Gate("the next course's", STILL, False, (0.5, -5, -1.57), other=(9.5, 1, 0)),
    Gate("one in another direction", STILL, False, (0.5, -5, -1.57), -1.57, other=(5, 0.5, 0)),
    # Heads left for heads right: a turn on the spot finds it
    Gate("the crew was wrong", SPIN, True, heading=math.pi),
    Gate("the crew was wrong, with a map", SPIN, True, heading=math.pi / 2, mapped=True),
    Gate("one farther than the map's", IN_LANE, False, (3, 0.2, 0), 0.0, True,
         decoys=(IN_THE_SLALOM,), report=decoys_only),
    Gate("passed, wherever it is", [(15.2, 0.2, -1.1, 0), (18.7, 0.95, -1.1, 0)], True,
         (17.7, 0.2, 0), math.pi),
)  # fmt: skip


@pytest.mark.parametrize("gate", GATES, ids=lambda gate: gate.name)
def test_only_our_gate_is_the_gate(gate):
    course = Course({"gate": gate.place, "octagon": (15.0, 9.0, 0.0)}, seed=4)
    other = Course({"gate": gate.other} if gate.other else {})
    known = course.measured() if gate.mapped else None
    swim = Swim(course, other, known=known, heading=gate.heading, errors=Errors(false=0.0))
    swim.map_is_right, swim.report = gate.heading == 0.0, gate.report
    swim.networks.decoys += gate.decoys
    way = swim.to(*gate.way, rate=8.0, cameras=[FRONT])
    numbers = {props["gate"].id for props in way if "gate" in swim.seen()}
    assert len(numbers) == gate.ours and ("gate" in swim.seen()) == gate.ours


def test_a_false_gate_that_was_there_first_gives_way_to_ours():
    swim = Swim(Course({"gate": (6.5, -0.5, 0.0)}), errors=Errors(false=0.0))
    swim.surest = None  # until ours is known the other one is as good
    swim.networks.decoys.append(Decoy("gate", (4.5, 1.8, -0.9), (2.9, 1.5), until=6.0))
    there = (0.0, 0.0, -1.1, 0.5)
    assert swim.swim(there, (*there, 4.0), rate=8.0, cameras=[FRONT])["gate"].pose[1] > 1.0
    swim.swim(there, (0.0, 0.3, -1.1, 0.0, 14.0), cameras=[FRONT])
    assert swim.off("gate") < 0.3


def test_what_looks_like_a_gate_behind_ours_is_not_the_way_home():
    """It is as near as ours may drift to in ten minutes."""
    course = Course(seed=3)
    swim, near = Swim(course, errors=Errors(false=0.0)), course.near
    behind = tuple(on(course.poses["gate"], (4.5, 0.3, -0.7)))
    swim.networks.decoys.append(Decoy("gate", behind, (2.9, 1.5), since=12.0))
    through = course.way("gate")
    swim.swim(*through, (*through[-1], 8.0), near("gate", 1.4, 0.9), cameras=[FRONT])
    swim.away(600.0)
    swim.swim(near("gate", 8.0, 0.3, math.pi), near("gate", 1.6, 0.6, math.pi), cameras=[FRONT])
    assert swim.off("gate") < 0.2


# --- Everything else


@dataclass(frozen=True)
class Scene:
    """What there is, what of it is found on the way, and what then has to be published as seen, and
    what never may be."""

    name: str
    places: dict
    way: Callable[[Course], list]
    report: Callable = lambda _, found: found
    sees: tuple = ()
    never: tuple = ()  # how the names start
    mapped: bool = False
    lamps: tuple = ()  # how far beside the board's middle [m]
    miss: float = 0.1  # of what is in view


def at(*places: str) -> dict:
    return {name: PLACES[name] for name in places}


def before(prop: str, *points, z=-1.1) -> Callable[[Course], list]:
    """Waypoints in the prop's frame."""
    return lambda course: [course.near(prop, *point, z=z) for point in points]


BOARD, WITH_A_MAP = at("torpedo_board"), at("gate", "torpedo_board")
AROUND_THE_GATE = (-4, 0), (-2, 0.9), (-1.6, -0.8), (-3.5, -2.9, 0.1), (-1.5, -2.2, 0.1)
# From close by there are only two openings in the image, as there may be two of anything
CLOSE = before("torpedo_board", (-2, 0.4, 0.2), (-1.8, 0, 0.1), (-2, 0.4, 0.2), z=-0.9)

SCENES = (
    # Networks take the divider and the legs for red poles, from farther away than the gate is known
    Scene("the gate's posts are no slalom", {"gate": (8, 0, 0.1)},
          lambda c: [RELEASE, (6.5, 0.4, -1, 0.1), c.near("gate", 0.5, 0.7)],
          sees=("gate",), never=("slalom",)),
    Scene("nor are those of a gate that nobody recognizes", PLACES,
          lambda c: c.way("gate", "slalom"), without("gate", *GAME.art["gate"]),
          sees=("slalom_1", "slalom_2", "slalom_3")),
    Scene("a row through the gate", {"gate": (7, 0, 0), "slalom_1": (9, 0.1, 0)},
          lambda _: [RELEASE, (6, 0.7, -1.1, 0), (7.5, 0.75, -1.1, 0)],
          sees=("gate", "slalom_1"), never=("slalom_2",)),
    Scene("the gate's pictures are not the octagon's", at("gate"),
          before("gate", *AROUND_THE_GATE), without("gate", "compass"),
          never=("octagon", "image")),
    # From a dock across the pool it is as far away, and by one panel nobody knows the gate
    Scene("nor are those of one panel", {"gate": (15, 0, 0)},
          before("gate", (-4, 0.7), (-2, 0.7)), only("compass", "hammer_and_wrench"),
          never=("octagon", "image"), miss=0.0),
    Scene("the board's pictures are no bins", BOARD,
          before("torpedo_board", (-5, 0.3), (-3, 0.3), z=-0.8), only("blood"), never=("bin",)),
    Scene("two openings are no board", BOARD, CLOSE, only("opening"),
          never=("torpedo", "opening")),
    Scene("unless the map has one there", WITH_A_MAP, CLOSE, only("opening"),
          sees=("torpedo_board",), mapped=True),
    Scene("two lamps are no board where the map has one", WITH_A_MAP,
          before("torpedo_board", (-4, 0), (-2, 0)), decoys_only, mapped=True, lamps=(-0.2, 0.2)),
    # Lined up on a white pole the vehicle would run into it
    Scene("a white pole that is called red for two seconds", {"slalom_1": (8.5, 0, 0)},
          lambda _: [(3, 1.2, -1.1, 0), (6, 0.9, -1.1, 0)], left_is_red, sees=("slalom_1",)),
    Scene("one picture of the octagon", at("octagon"),
          before("octagon", (-3, -2, 0.4), (-1.5, 1.2, -0.4), (-2, -0.9, 0.3)), only("sos"),
          sees=("octagon", "image_SEARCH_2")),
)  # fmt: skip


@pytest.mark.parametrize("scene", SCENES, ids=lambda scene: scene.name)
def test_nothing_is_taken_for_something_else(scene):
    course, known, heading = Course(scene.places, seed=5), None, None
    if scene.mapped:
        known, heading = course.measured(), course.bearing
    errors = Errors(miss=scene.miss, false=0.0)
    swim = Swim(course, known=known, heading=heading, errors=errors, seed=5)
    swim.report = scene.report
    for aside in scene.lamps:
        lamp = on(course.poses["torpedo_board"], (1.5, aside, 0.0))
        swim.networks.decoys.append(Decoy("opening", tuple(lamp), (0.25, 0.25)))
    for props in swim.to(*scene.way(course), rate=6.0, cameras=[FRONT]):
        assert not [name for name in props if name.startswith(scene.never or ("-",))]
    assert set(scene.sees) <= swim.seen()
    if not scene.sees:
        assert not swim.seen() - {"gate"}


INSIDE = before("octagon", *((0, 0, yaw) for yaw in (-0.8, 2.3, 5.4, 7.0)), z=-0.5)


@pytest.mark.parametrize("unseen", ["compass", "buoy"])
def test_the_last_picture_of_the_octagon_hangs_where_the_others_do_not(unseen):
    """In whatever order: the handbook leaves that open, and here two have changed places."""
    course = Course(at("gate", "octagon"), seed=8)
    swapped = {"compass": "sos", "sos": "compass"}
    swim = Swim(course, seed=8)
    swim.surest = None  # as the course has them the other way round

    def report(_, found):
        named = [replace(d, label=swapped.get(d.label, d.label)) for d in found]
        return [d for d in named if d.label != unseen]

    swim.report = report
    swim.swim(*INSIDE(course), turn=0.4, cameras=[FRONT])

    def image(art: str) -> str:
        role = GAME.role_of[art]
        return f"image_{role}_{GAME.roles[role].images.index(art) + 1}"

    truth = course.poses[image(swapped.get(unseen, unseen))]
    off = swim.props[image(unseen)].pose - truth
    assert np.linalg.norm(off[:3]) < 0.15 and abs(math.remainder(off[3], math.tau)) < 0.1
    # From behind none of them is missed, and one that is given up does not take the others along
    swim.report = lambda *_: []
    behind = before("octagon", (4.0, 0.0, math.pi), (3.0, 0.0, math.pi), z=-0.6)(course)
    swim.swim(*behind, cameras=[FRONT])
    assert sum(name.startswith("image") for name in swim.props) == 4
    for quarter in range(2):
        facing = course.near("octagon", 0.0, 0.0, quarter * math.pi / 2, -0.5)
        for swim.report in (report, lambda *_: []):
            swim.swim(facing, (*facing, 1.5), cameras=[FRONT])
            assert "octagon" in swim.props and swim.off("octagon") < 0.3
    assert sum(name.startswith("image") for name in swim.props) < 4


def test_the_next_courses_octagon_is_not_ours_for_having_been_seen_first():
    """Nor is one put together from parts of both."""
    course, other = Course(seed=8), Course({"octagon": (16.5, 8.5, 2.0)}, seed=9)
    swim = Swim(course, other, errors=Errors(false=0.0), seed=8)
    swim.swim(*course.way("gate"), cameras=[FRONT])
    swim.surest = None
    first = swim.swim((14.0, 4.5, -0.65, 1.0), (14.0, 4.0, -0.65, 1.0, 6.0))["octagon"]
    assert math.dist(first.pose[:2], other.poses["octagon"][:2]) < 0.4
    for props in swim.to(
        *before("octagon", *((0, 0, yaw) for yaw in (0, 3.1, 6.2, 9.3)), z=-0.6)(course), turn=0.7
    ):
        places = (c.poses["octagon"][:2] for c in (course, other))
        assert min(math.dist(props["octagon"].pose[:2], place) for place in places) < 0.4
    names = [n for n in swim.seen() if n.startswith(("octagon", "image", "table", "basket"))]
    assert len(names) == 8 and all(swim.off(name) < 0.15 for name in names)


def test_a_row_that_is_found_late_takes_its_place_in_the_order():
    course = Course(at("gate", "slalom_1", "slalom_2"), seed=9)
    swim, first = Swim(course, errors=Errors(false=0.0), seed=9), course.poses["slalom_1"][0]
    swim.surest = None  # the second is the first until that turns up
    swim.report = lambda view, found: [d for d in found if not d.label.endswith("pole")]
    swim.swim(*course.way("gate"), cameras=[FRONT])
    swim.report = lambda _, found: found
    beyond = [course.near("slalom_2", -1.6, 0.6), course.near("slalom_2", -0.9, 0.6)]
    second = swim.swim(*beyond, rate=8.0, speed=0.2, cameras=[FRONT])["slalom_1"]
    assert second.pose[0] > first + 1.0
    swim.swim(*before("slalom_1", (-3.0, 0.5), (-1.6, 0.5))(course), cameras=[FRONT])
    assert swim.props["slalom_2"].id == second.id != swim.props["slalom_1"].id
    assert swim.off("slalom_1") < 0.1 and swim.off("slalom_2") < 0.1


# --- The bins, seen from above


def test_what_was_seen_once_may_be_a_crate():
    """The mission stays over it until it was seen often enough, or it was nothing."""
    course = Course(at("gate", "bins"), seed=12)
    crate = course.poses["bin_SURVEY_1"]
    above = (*crate[:2], -0.65, 0.0)
    swim = Swim(course, known=course.measured(), errors=Errors(miss=0.0, false=0.0), seed=12)
    swim.perception.set_start_heading(0.0)
    allowed = 1

    def report(_, found):
        nonlocal allowed
        found = [d for d in found if d.label == "fire"][:allowed]
        allowed -= len(found)
        return found

    swim.report = report
    maybe = swim.swim(above, (*above, 4.0), cameras=[DOWN])["maybe_bin"]
    assert maybe.times_seen == 1 and math.dist(maybe.pose[:2], crate[:2]) < 0.15
    assert "maybe_bin" not in swim.swim(above, (*above, 9.0), cameras=[DOWN])
    allowed = 30
    swim.swim(above, (*above, 7.0), cameras=[DOWN])
    assert swim.seen() == {"bin_SURVEY_1"} and "maybe_bin" not in swim.props


@pytest.mark.parametrize("moved", ["all of them a little", "one of them far"])
def test_crates_that_do_not_stand_as_drawn_are_where_their_pictures_are(moved):
    """A marker has to go where a crate is, not where it should be."""
    course = Course(at("gate", "bins"), seed=12)
    crates = [thing for thing in course.things if thing.prop.startswith("bin_")]
    for thing in crates:
        out = course.poses[thing.prop][:3] - course.poses["bins"][:3]
        by = 0.07 * out / np.hypot(out[0], out[1])
        if moved == "one of them far":
            by = np.array([-0.2, 0.15, 0.0]) * (thing.prop == "bin_SEARCH_1")
        thing.outline = thing.outline + by * (1, 1, 0)
        course.poses[thing.prop][:2] += by[:2]
    swim = Swim(course, seed=12)
    swim.surest = None  # until its own picture is known one is where the others say
    swim.swim(*course.way("gate", "bins"), rate=8.0, cameras=[DOWN])
    for name in (thing.prop for thing in crates):
        assert swim.props[name].labels == {"which": "known"} and swim.off(name) < 0.06, name


# --- The table: no network finds its pictures yet, nor has the vehicle a gripper


def test_baskets_and_objects_are_not_mixed_up_for_being_misread():
    """For the first two seconds a network takes the baskets for each other, and the plug for the
    bandage. Then the plug is taken away."""
    course, gone = Course(at("octagon"), seed=13), []
    other = {"warning": "helmet", "helmet": "warning", "plug": "bandage"}
    swim = Swim(course, errors=Errors(false=0.0), seed=13)
    swim.surest = None  # how the table is turned the baskets tell
    swim.report = lambda view, found: [
        replace(d, label=other.get(d.label, d.label)) if view.stamp < 2.0 else d
        for d in found
        if d.label not in gone
    ]
    above = before("octagon", (0.1, 0.0), (-0.1, 0.1), (0.1, -0.1), z=-0.6)(course)
    names = {name for name in GAME.prop_names() if name.startswith(("basket", "object"))}
    for props in swim.to(*above, *above, speed=0.1, cameras=[DOWN]):
        assert all(swim.off(name) < 0.1 for name in names & props.keys())
    assert names <= swim.seen()
    gone.append("plug")
    swim.swim(*above, speed=0.1, cameras=[DOWN])
    assert names - swim.seen() == {"object_SURVEY_2"}
