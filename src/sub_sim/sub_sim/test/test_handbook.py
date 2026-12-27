"""The referee against the handbook: what each deed is worth, how little of it is not enough, and that
a whole run is worth the best of its deeds, however it was seen."""

import math
import random
import re
from dataclasses import replace
from functools import lru_cache

import pytest
from course import render
from deeds import (
    CONTROLLED,
    DEEDS,
    DEPTH,
    LARGE,
    MARKERS,
    OUR_CRATE,
    OUR_ROW,
    ROLL,
    ROW,
    SURFACING,
    THE_GATE,
    TORPEDOES,
    WRONG_CRATE,
    YAW,
    Deed,
    P,
    gate,
    marker,
    row,
    shot,
    style,
    worth,
)
from pilot import GAME, VEHICLE, Pilot

from sub_sim.randomize_locs import nominal_truth
from sub_sim.referee import Referee
from sub_sim.truth import Truth, at

COURSES = ("A1", "C2", "D1", "D2", "semi_A", "M1", "M4")

as_drawn = lru_cache(nominal_truth)


def pilot(truth: Truth | None = None, side=1, gate_passed=False, **seen) -> Pilot:
    """In front of a referee of its own, released at the dock."""
    truth = truth or as_drawn("D1")
    pilot = Pilot(None, truth, side, **seen)
    pilot.judge = Referee(truth, GAME, VEHICLE, pilot.role, gate_passed)
    pilot.wait(0.2)
    pilot.release()
    return pilot


def tasks(pilot: Pilot) -> dict[str, float]:
    return pilot.judge.report()["tasks"]


def log(pilot: Pilot) -> str:
    return "\n".join(event.text for event in pilot.judge.events)


EXPLAINED = [deed for deed in (*DEEDS, *MARKERS, *TORPEDOES) if deed.says]


@pytest.mark.parametrize("deed", EXPLAINED, ids=lambda deed: deed.what)
def test_the_log_explains_what_a_deed_is_worth(deed):
    side = 1 if EXPLAINED.index(deed) % 2 else -1
    p = pilot(side=side, gate_passed=True)
    deed.fly(p)
    assert tasks(p) == worth([deed]), log(p)
    outside = "left" if side > 0 else "right"
    assert re.search(deed.says.replace("OUTSIDE", outside), log(p)), log(p)


INSIDE = P["octagon_surface"]
HIT = P["torpedo_any"]
# By what: how it is flown, just enough and what that earns, and a bit too little and what it earns
LIMITS = {
    # The hull is 36 cm wide to each side of base_link, and 38 cm high above it
    "clear of the gate's leg": (gate, (1.05, CONTROLLED), (1.09, P["gate"])),
    "inside of the gate": (gate, (1.42, P["gate"]), (1.44, 0)),
    "below the gate's bar": (lambda z: gate(0.7, z), (-0.41, CONTROLLED), (-0.37, P["gate"])),
    "inside of a row": (lambda y: row(1, y), (1.51, ROW + DEPTH), (1.54, 0)),
    "below a row's top": (lambda z: row(1, 0.7, z), (0.64, ROW + DEPTH), (0.68, ROW)),
    "above a row's lower end": (lambda z: row(1, 0.7, z), (-0.81, ROW + DEPTH), (-0.85, ROW)),
    "in a crate": (lambda x: marker(x=x), (0.158, P["bin_correct"]), (0.178, 0)),
    # A torpedo is 8 mm thick to each side; its fins stand out further, and may brush the rim
    "through the large opening": (
        lambda y: shot("large", y=y, nose=0.2),
        (0.0525, HIT),
        (0.0565, HIT / 2),
    ),
    "through the small opening": (
        lambda y: shot("small", y=y, nose=0.2),
        (0.0395, HIT),
        (0.0435, HIT / 2),
    ),
    "from far away": (
        lambda nose: shot(nose=nose),
        (0.31, HIT + P["torpedo_far"]),
        (0.29, HIT),
    ),
    "from farther away": (
        lambda nose: shot(nose=nose),
        (0.47, HIT + P["torpedo_farther"]),
        (0.45, HIT + P["torpedo_far"]),
    ),
    # A side is 1.386 m from its middle, the hull's front 0.49 m from base_link
    "wholly in the octagon": (
        lambda x: lambda p: p.surface(0, x, seconds=1.4),
        (0.886, INSIDE),
        (0.906, INSIDE / 2),
    ),
    "in front of a picture": (
        lambda degrees: lambda p: p.surface(degrees),
        (20, INSIDE + P["octagon_image_role"]),
        (25, INSIDE),
    ),
    "a quarter turn": (lambda degrees: style(yaw=degrees), (82, YAW), (78, 0)),
    "a turn by the gate": (lambda away: style(away, roll=90), (2.95, ROLL), (3.05, 0)),
}


@pytest.mark.parametrize("what", LIMITS)
def test_how_little_is_not_enough(what):
    fly, *cases = LIMITS[what]
    for much, points in cases:
        p = pilot(side=-1, gate_passed="the gate's" not in what and "of the gate" not in what)
        fly(much)(p)
        assert sum(tasks(p).values()) == points, f"{much}: {log(p)}"


# The gate


def half_way_and_back(p: Pilot) -> None:
    p.jump(p.props["gate"] @ at(-1.0, 0.7, -1.0))
    p.go(p.props["gate"] @ at(0.3, 0.7, -1.0), p.props["gate"] @ at(-1.0, 0.7, -1.0))


def turn_to_it_after_the_coin(p: Pilot) -> None:
    p.jump(p.props["gate"] @ at(-2.0, 0.7, -1.0, math.pi))
    p.spin(yaw=180)


def turn_before_it(p: Pilot) -> None:
    p.jump(p.props["gate"] @ at(-2.0, 0.7, -1.0))
    p.spin(yaw=360)


def other_tasks(p: Pilot) -> None:
    for deed in (OUR_ROW, OUR_CRATE, LARGE):
        deed.fly(p)


@pytest.mark.parametrize(
    "before, extra, says",
    [
        (gate(2.2), 0.0, "went 77 cm left of the gate"),
        (gate(-2.2), 0.0, "went 77 cm right of the gate"),
        (lambda p: p.through("gate", 0.7, -1.0, back=True), 0.0, "through the gate the wrong way"),
        (half_way_and_back, 0.0, ""),
        (turn_to_it_after_the_coin, 0.0, ""),
        (turn_before_it, 4 * YAW, ""),  # which counts once the vehicle is through
        (other_tasks, 0.0, ""),
    ],
)
def test_nothing_scores_before_the_gate(before, extra, says):
    name, side = ("D1", 1) if says else ("D2", -1)
    p = pilot(replace(as_drawn(name), coin_flip="heads"), side)
    before(p)
    assert tasks(p) == {}, log(p)
    p.pass_gate()
    p.wait(2.0)
    assert tasks(p) == {"gate": CONTROLLED + P["coin_flip"] + extra}
    assert p.judge.report()["role"] == p.role
    assert says in log(p)
    p.go(p.props["gate"] @ at(-1.0, 0.7 * side, -1.0))  # straight back, without having been away
    assert "home" not in tasks(p)


# Whole runs


def finish(p: Pilot) -> None:
    p.judge.mission_over(p.time)
    p.wait(5.2)


def run_out_of_time(p: Pilot) -> None:
    p.time = p.released + GAME.limits["run_time"]
    p.wait(0.5)


ENDS = {
    "mission finished": finish,
    "killed": lambda p: p.judge.kill_switch(p.time, True),
    "surfaced outside the octagon": lambda p: p.surface(0.0, x=2.0, seconds=0.5),
    "out of time": run_out_of_time,
}


PAIRS_OF_RUNS = 8


def dealt(deeds: list[Deed], copies: int, seed: int) -> list[list[Deed]]:
    """The two hands of a pair of runs, of a pack that goes round all of them: each deed is done."""
    pack = deeds * copies
    random.Random(1).shuffle(pack)
    return [pack[2 * seed + n :: 2 * PAIRS_OF_RUNS] for n in range(2)]


@pytest.mark.parametrize("seed", range(PAIRS_OF_RUNS))
def test_a_run_is_worth_the_best_of_its_deeds(seed):
    """In any order, on any course, for either role, however often and late the samples come, and
    whatever was done in the run before. After its end nothing is earned."""
    chance = random.Random(seed)
    pinger = chance.choice(("random", "random", "off", "octagon"))
    _, truth = render(chance.choice(COURSES), seed, "pool", pinger=pinger)
    samples = {"dt": chance.choice((0.02, 0.03, 0.04)), "late": chance.choice((0, 1))}
    samples |= {"lost": chance.choice((0.0, 0.05)), "swing": 0.08}
    p = pilot(truth, chance.choice((1, -1)), **samples)
    story = [f"{truth.course}, seed {seed}, {p.role} on side {p.side}, {samples}"]
    # What the simulator cannot reload: some of it is used in the first run, and the rest in the second
    cargo = [hand[0] for hand in (*dealt(MARKERS, 4, seed), *dealt(TORPEDOES, 2, seed))]
    chance.shuffle(cargo)
    used = chance.randint(0, 4)
    for number, hand in enumerate(dealt(DEEDS, 3, seed), start=2):  # 1 began at the dock
        deeds = [*hand, *(cargo[:used] if number == 2 else cargo[used:])]
        chance.shuffle(deeds)
        p.judge.kill_switch(p.time, True)
        p.release()
        for deed in (THE_GATE, *deeds):
            story.append(deed.what)
            deed.fly(p)
        earned = worth([THE_GATE, *deeds]) | pinger_points(deeds, truth)
        assert tasks(p) == earned, "\n".join([*story, log(p)])

        ended = chance.choice([*ENDS])
        ENDS[ended](p)
        at_the_end = p.judge.report()
        story.append(ended)
        if ended != "killed":
            p.judge.kill_switch(p.time, False)  # said again, which releases nothing
        for deed in chance.sample(DEEDS, 2):
            story.append(f"too late: {deed.what}")
            deed.fly(p)
        assert p.judge.report() == at_the_end, "\n".join([*story, log(p)])
        assert (at_the_end["run"], at_the_end["ended"]) == (number, ended), "\n".join(story)
        assert {**at_the_end["tasks"], "time": 0.0} == {**earned, "time": 0.0}, "\n".join(story)


def pinger_points(deeds: list[Deed], truth: Truth) -> dict[str, float]:
    """For the random one: only if the task that it was on at first is the first of the two to score."""
    names = {"torpedoes": "torpedo_board", "octagon": "octagon"}
    scored = [names.get(what.split()[0]) for deed in deeds for what in deed.earns]
    order = list(dict.fromkeys(filter(None, scored)))
    if not truth.random_pinger or order[:1] != [truth.pinger]:
        return {}
    second = P["random_pinger_second"] if len(order) > 1 else 0.0
    return {"pinger": P["random_pinger_first"] + second}


def test_the_time_left_counts_once_the_three_tasks_have_scored():
    three = {"slalom": OUR_ROW, "bins": WRONG_CRATE, "octagon": SURFACING}
    for missing in (None, *three):
        p = pilot()
        THE_GATE.fly(p)
        for task, deed in three.items():
            if task != missing:
                deed.fly(p)
        minutes = (GAME.limits["run_time"] - (p.time - p.released)) / 60
        finish(p)
        expected = 0.0 if missing else P["minute_left"] * minutes
        assert tasks(p).get("time", 0.0) == pytest.approx(expected, abs=0.1), missing


# How a run begins and ends


BLOWN_UP = "the simulation blew up"


def bob(p: Pilot, seconds: float) -> None:
    """Afloat, its top up to 5 cm under and out again."""
    x, y, _ = p.pose.xyz
    for i in range(round(seconds / p.dt)):
        z = -0.345 + 0.085 * math.cos(math.tau * i * p.dt / 5.5)
        p.tick(at(x, y, z, p.pose.rpy[2]))


def drift_away(p: Pilot, metres: float) -> None:
    p.go(p.pose @ at(metres, 0.0), speed=0.5)
    p.wait(0.5)


def dive_and_rise(p: Pilot) -> None:
    p.go(p.pose @ at(0.0, 0.0, -0.8), p.pose)
    p.wait(0.5)


def rise_after_a_release_under_water(p: Pilot) -> None:
    """Killed on the way it floats up, with no diver to take it back to the dock."""
    p.go(p.pose @ at(1.0, 0.0, -0.9))
    p.judge.kill_switch(p.time, True)
    p.release()
    p.go(p.pose @ at(0.2, 0.0, 0.9), speed=0.3)
    p.wait(1.0)


@pytest.mark.parametrize(
    "what, happens, ended",
    [
        ("it bobs until the mission dives", lambda p: bob(p, 20.0), ""),
        ("it drifts a little", lambda p: drift_away(p, 1.5), ""),
        ("it leaves the start afloat", lambda p: drift_away(p, 2.5), "left the start afloat"),
        ("it comes up again", dive_and_rise, "surfaced outside the octagon"),
        ("it is released under water", rise_after_a_release_under_water, ""),
        # A pole between the hull and a torpedo once threw the vehicle out of the water
        ("it is thrown", lambda p: p.go(p.pose @ at(0.5, 0.0), speed=3.0), BLOWN_UP),
        ("it is whirled", lambda p: [p.tick(p.pose @ at(0, 0, yaw=0.08)) for _ in "ab"], BLOWN_UP),
        (
            "it is killed once the mission is over",
            lambda p: [p.judge.mission_over(p.time), p.wait(1.0), ENDS["killed"](p)],
            "mission finished",
        ),
    ],
)
def test_a_run_ends_when(what, happens, ended):
    p = pilot()
    happens(p)
    assert p.judge.report()["ended"] == ended
    THE_GATE.fly(p)
    assert tasks(p) == ({} if ended else {"gate": CONTROLLED})


def test_a_marker_that_falls_while_the_mission_ends_counts():
    p = pilot(gate_passed=True)
    p.judge.mission_over(p.time)
    OUR_CRATE.fly(p)
    p.wait(2.0)
    assert p.judge.report()["ended"] == "mission finished"
    assert tasks(p) == {"bins": P["bin_correct"]}
