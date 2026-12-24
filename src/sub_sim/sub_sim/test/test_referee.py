"""Each rule of the game against a vehicle flown along a script, the ones that give nothing too."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import sub_sim.contacts
import sub_sim.randomize_locs
from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.contacts import Contacts
from sub_sim.randomize_locs import nominal_truth
from sub_sim.referee import BLEW_UP, FullTurns, QuarterTurns, Referee
from sub_sim.truth import Errors, at

GAME = load_game()
VEHICLE = load_vehicle("marlin_v3")
TUBES = [VEHICLE.pose(f"torpedo_{i}_link") for i in range(2)]
DROPPERS = [VEHICLE.pose(f"dropper_{i}_link") for i in range(2)]
GRASP = VEHICLE.pose("grasp_link").xyz
DEEP = -1.2


@pytest.fixture(autouse=True)
def in_the_source_tree(monkeypatch):
    package = Path(__file__).parents[1]
    monkeypatch.setattr(sub_sim.randomize_locs, "get_package_share_directory", lambda _: package)


class Pilot:
    """Moves the vehicle, and what it carries, and gives the referee the samples the simulator
    would: 50 Hz of the vehicle and the markers, 100 Hz of the torpedoes, 10 Hz of the objects."""

    def __init__(self, course="D1", role="SURVEY", random_role=False, gate_passed=False, **truth):
        self.truth = replace(nominal_truth(course), **truth)
        self.props = self.truth.named(GAME)
        self.touches: list[str] = []  # what it does
        self.referee = Referee(
            self.truth, GAME, VEHICLE, role, random_role, gate_passed, lambda _: self.touches
        )
        self.step = 0
        self.pose = self.truth.start_frame @ at(0.0, 0.0, -0.25)
        self.torpedoes = [None, None]  # where they are once launched
        self.markers = [None, None]
        self.objects = {p.name: np.array(p.pose.xyz) for p in self.truth.of("object")}
        self.held = None  # the object's name and where it is in base_link
        self.wait(1.5)
        self.referee.kill_switch(self.t, False)

    @property
    def t(self) -> float:
        return self.step * 0.02

    @property
    def score(self) -> dict:
        return self.referee.report()

    @property
    def tasks(self) -> dict[str, float]:
        return self.score["tasks"]

    @property
    def log(self) -> str:
        return "\n".join(event.text for event in self.referee.events)

    def tick(self, pose: Transform) -> None:
        self.step += 1
        self.pose = pose
        self.referee.vehicle(self.t, pose)
        for i in range(2):
            if self.torpedoes[i] is None:
                self.referee.torpedo(i, self.t, pose @ TUBES[i])
            marker = self.markers[i]
            if marker is None:
                marker = pose.M @ DROPPERS[i].M[:, 3]
            self.referee.marker(i, self.t, np.array(marker[:3]))
        if self.held:
            name, where = self.held
            self.objects[name] = np.array((pose @ at(*where)).xyz)
        if self.step % 5 == 0:
            for name, position in self.objects.items():
                self.referee.object(name, self.t, position)

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / 0.02)):
            self.tick(self.pose)

    def go(self, *poses: Transform, speed: float = 1.0) -> None:
        for target in poses:
            start, there = self.pose, np.array(target.xyz)
            turn = math.remainder(target.rpy[2] - start.rpy[2], math.tau)
            here = np.array(start.xyz)
            steps = max(
                round(np.linalg.norm(there - here) / speed / 0.02), round(abs(turn) / 0.05), 1
            )
            for i in range(1, steps + 1):
                part = i / steps
                self.tick(at(*(here + part * (there - here)), start.rpy[2] + part * turn))

    def jump(self, pose: Transform) -> None:
        """Somewhere else, past nothing that would score."""
        self.step += 100
        self.tick(pose)

    def turn(self, yaw=0.0, roll=0.0, pitch=0.0) -> None:
        """Degrees about the body's own axis."""
        start = self.pose
        steps = round(max(map(abs, (yaw, roll, pitch))) / 3)
        for i in range(1, steps + 1):
            part = math.radians(1) * i / steps
            self.tick(
                start @ Transform.from_xyz_rpy((0, 0, 0), (part * roll, part * pitch, part * yaw))
            )

    def through_gate(self, lane=0.74, before=2.0, after=1.5) -> None:
        gate = self.props["gate"]
        self.go(self.pose @ at(0.0, 0.0, DEEP + 0.25), gate @ at(-before, lane, DEEP + 0.2))
        self.go(gate @ at(after, lane, DEEP + 0.2))

    def fire(
        self, i: int, y: float, z: float, nose=0.5, speed=5.0, reach=2.0, bounce=False
    ) -> None:
        """At y, z on the board, square to it, from `nose` in front."""
        board = self.props["torpedo_board"]
        tube = TUBES[i].xyz
        self.jump(board @ at(-nose - 0.49, y - tube[1], z - tube[2]))
        self.wait(0.5)
        start = (board.inverse() @ self.pose @ TUBES[i]).xyz[0]
        hits = -0.106 - 0.002  # its nose at the sheet
        t = self.t
        for k in range(1, 500):
            x = min(start + speed * 0.01 * k, start + reach)
            if bounce and x > hits:
                x = max(2 * hits - x, hits - 0.05)
            self.torpedoes[i] = board @ at(x, y, z)
            self.referee.torpedo(i, t + 0.01 * k, self.torpedoes[i])
            if k % 2 == 0:
                self.tick(self.pose)

    def drop(self, i: int, prop: str, x=0.0, y=0.0, z=-0.2) -> None:
        self.markers[i] = (self.props[prop] @ at(x, y, z)).xyz
        self.wait(2.0)

    def surface(self, x=0.0, y=0.0, yaw=0.0) -> None:
        """In the octagon, facing `yaw` from its x."""
        octagon = self.props["octagon"]
        self.jump(octagon @ at(x, y, -1.0, yaw))
        self.go(octagon @ at(x, y, -0.25, yaw))

    def dive(self) -> None:
        self.go(self.pose @ at(0.0, 0.0, -0.75))

    def deliver(self, name: str, role: str) -> None:
        """The object from the table to a basket, over the surface."""
        over = at(*self.objects[name], self.pose.rpy[2]) @ at(*(-g for g in GRASP))
        self.jump(over)
        self.held = (name, GRASP)
        self.surface()
        self.wait(2.5)
        basket = self.props[f"basket_{role}"] @ at(*(-g for g in GRASP))
        self.go(basket @ at(0.0, 0.0, 0.2))
        self.held = None
        self.objects[name] = np.array((self.props[f"basket_{role}"] @ at(0.0, 0.0, -0.1)).xyz)
        self.wait(2.0)


# The gate


@pytest.mark.parametrize("course", ["D1", "D2", "M1"])
@pytest.mark.parametrize("lane, side", [(0.74, "left"), (-0.74, "right")])
def test_passing_the_gate_takes_the_role_of_that_side(course, lane, side):
    pilot = Pilot(course)
    role = pilot.truth.gate[1][side]
    pilot.through_gate(lane)
    assert pilot.tasks == {"gate": 250}
    assert pilot.score["role"] == role
    assert f"through the gate's {side} side, {role}'s" in pilot.log


@pytest.mark.parametrize(
    "way, says",
    [
        ([(-2, 2.2, -1), (1, 2.2, -1)], "went 77 cm left of the gate"),
        ([(-2, 5, -1), (1, 5, -1), (1, 0.7, -1), (-2, 0.7, -1)], "the wrong way"),
    ],
)
def test_past_the_gate_scores_nothing(way, says):
    pilot = Pilot()
    pilot.go(*(pilot.props["gate"] @ at(*point) for point in way))
    assert pilot.tasks == {}
    assert says in pilot.log


def test_a_touched_leg_is_not_in_control():
    pilot = Pilot()
    pilot.through_gate(lane=1.2)  # its side is 13 cm over the leg's
    assert pilot.tasks == {"gate": 100}
    assert "touched a leg" in pilot.log


def test_the_start_zone_is_left_submerged():
    pilot = Pilot()
    start = pilot.pose
    pilot.go(start @ at(1.5, 0.0))
    pilot.wait(1)
    assert pilot.score["state"] == "running"  # it drifts a little while it is let go
    pilot.go(start @ at(2.5, 0.0))
    pilot.wait(0.5)
    assert (pilot.score["state"], pilot.score["ended"]) == ("over", "left the start afloat")


def bob(pilot, seconds, middle=-0.345, by=0.085):
    """As the simulated vehicle does afloat, its top up to 5 cm under and out again."""
    start = pilot.pose
    for i in range(round(seconds / 0.02)):
        z = middle + by * math.cos(math.tau * i * 0.02 / 5.5)
        pilot.tick(at(*start.xyz[:2], z, start.rpy[2]))


def test_bobbing_at_the_start_is_no_breach():
    """However long the mission takes to dive."""
    pilot = Pilot()
    bob(pilot, 20)
    assert pilot.score["state"] == "running"
    pilot.through_gate()
    assert pilot.tasks == {"gate": 250}


def test_who_has_dived_may_not_surface_at_the_start_either():
    pilot = Pilot()
    start = pilot.pose
    pilot.go(start @ at(0, 0, -0.8), start)
    pilot.wait(0.5)
    assert pilot.score["ended"] == "surfaced outside the octagon"


def test_a_release_under_water_may_still_rise():
    """No diver takes the vehicle back to the dock here: killed on the way it floats up."""
    pilot = Pilot()
    pilot.go(pilot.pose @ at(1.0, 0, -0.9))
    pilot.referee.kill_switch(pilot.t, True)
    pilot.referee.kill_switch(pilot.t, False)
    pilot.go(pilot.pose @ at(0.2, 0, 0.9), speed=0.3)
    pilot.wait(1)
    pilot.through_gate()
    assert (pilot.score["run"], pilot.tasks) == (2, {"gate": 250})
    pilot.go(pilot.pose @ at(0, 0, 1))
    pilot.wait(0.5)
    assert pilot.score["ended"] == "surfaced outside the octagon"


@pytest.mark.parametrize(
    "throw",
    [
        lambda pilot: pilot.go(pilot.pose @ at(0.5, 0, 0.6), speed=3.0),
        lambda pilot: [pilot.tick(pilot.pose @ at(0, 0, 0, 0.08)) for _ in range(20)],
    ],
    ids=["out of the water", "round and round"],
)
def test_what_no_vehicle_can_do_is_no_run(throw):
    """A pole that got between the hull and a torpedo threw the vehicle out of the water, 12 rad/s
    fast: that was a surfacing outside the octagon, for a worse score than it deserved."""
    pilot = Pilot()
    pilot.through_gate()
    assert pilot.score["state"] == "running"
    throw(pilot)
    assert pilot.score["ended"] == BLEW_UP
    assert f"{BLEW_UP}: no vehicle does" in pilot.log


def test_coin_flip_and_random_role_count_with_the_gate():
    pilot = Pilot(role="SURVEY", random_role=True, coin_flip="tails")
    assert pilot.truth.gate[1]["left"] == "SURVEY"
    pilot.through_gate(lane=0.74)
    assert pilot.tasks == {"gate": 100 + 150 + 300 + 150}
    other = Pilot(role="SURVEY", random_role=True, coin_flip="tails")
    other.through_gate(lane=-0.74)
    assert other.tasks == {"gate": 100 + 150 + 300}
    assert "took SEARCH's side, not SURVEY's" in other.log


def test_nothing_scores_before_the_gate():
    pilot = Pilot()
    pilot.go(pilot.pose @ at(0, 0, -1), pilot.pose @ at(0, 3, -1))
    for row in ("slalom_1", "slalom_2"):
        pilot.go(pilot.props[row] @ at(-0.8, 0.7), pilot.props[row] @ at(0.8, 0.7))
    pilot.drop(0, "bin_SURVEY_1")
    pilot.surface()
    pilot.wait(3)
    assert pilot.tasks == {}
    assert pilot.score["ended"] == "surfaced outside the octagon"  # which is no task yet


@pytest.mark.parametrize("role", ["SURVEY", "SEARCH"])
def test_one_task_alone_scores_as_past_the_gate(role):
    pilot = Pilot(role=role, gate_passed=True)
    lane = 0.7 if pilot.truth.gate[1]["left"] == role else -0.7  # its side of the red pole counts
    pilot.go(pilot.pose @ at(0, 0, -1), pilot.pose @ at(0, 3, -1))
    pilot.go(pilot.props["slalom_1"] @ at(-0.8, lane), pilot.props["slalom_1"] @ at(0.8, lane))
    pilot.drop(0, f"bin_{role}_1")
    pilot.surface()
    pilot.wait(3)
    assert pilot.tasks["slalom"] == 600
    assert pilot.tasks["bins"] == 800
    assert pilot.tasks["octagon"] >= 800
    assert pilot.score["role"] == role
    assert not pilot.score["ended"]


# Style


def test_two_turns_of_yaw_before_the_gate():
    pilot = Pilot()
    pilot.go(pilot.pose @ at(0, 0, -1), pilot.props["gate"] @ at(-2, 0.74, -1))
    pilot.turn(yaw=720)
    assert pilot.tasks == {}
    pilot.go(pilot.props["gate"] @ at(1.5, 0.74, -1))
    assert pilot.tasks == {"gate": 250 + 800}
    pilot.turn(yaw=360)
    assert pilot.tasks == {"gate": 250 + 800}  # 8 at most


def test_rolling_is_worth_more_and_counts_first():
    pilot = Pilot()
    pilot.through_gate()
    pilot.turn(yaw=360)
    assert pilot.tasks == {"gate": 250 + 400}
    pilot.turn(roll=360)
    assert pilot.tasks == {"gate": 250 + 4 * 200 + 4 * 100}
    pilot.turn(roll=360)
    assert pilot.tasks == {"gate": 250 + 1600}


def test_a_somersault_is_pitch_alone():
    pilot = Pilot()
    pilot.through_gate()
    pilot.turn(pitch=360)
    assert pilot.tasks == {"gate": 250 + 4 * 200}
    pilot.turn(pitch=-90)  # back to where it was before the last quarter
    pilot.turn(pitch=90)
    pilot.turn(roll=90)
    assert pilot.tasks == {"gate": 250 + 5 * 200}


@pytest.mark.parametrize("roll, pitch", [(0, 10), (-15, 0), (12, 12)])
def test_a_yaw_that_is_not_level_is_a_yaw(roll, pitch):
    """About its own axes such a vehicle rolls or pitches as well: by 125 degrees in two turns at
    10 degrees."""
    pilot = Pilot()
    pilot.through_gate()
    tilt = Transform.from_xyz_rpy((0, 0, 0), (math.radians(roll), math.radians(pitch), 0))
    level = pilot.pose
    pilot.jump(level @ tilt)
    for i in range(241):
        pilot.tick(level @ at(0, 0, 0, math.radians(3 * i)) @ tilt)
    assert pilot.tasks == {"gate": 250 + 800}


def test_style_only_counts_near_the_gate():
    pilot = Pilot()
    pilot.through_gate()
    pilot.jump(pilot.props["gate"] @ at(3.2, 0.74, -1))
    pilot.turn(yaw=720)
    assert pilot.tasks == {"gate": 250}


def test_turning_to_the_gate_after_the_coin_flip_is_no_style():
    pilot = Pilot()
    pilot.go(pilot.pose @ at(0, 0, 0, math.pi), pilot.pose @ at(0, 0, -1, math.pi))
    pilot.turn(yaw=180)
    pilot.through_gate()
    assert pilot.tasks == {"gate": 250}


def test_a_later_attempt_at_style_replaces_a_lower_one():
    pilot = Pilot()
    pilot.through_gate()
    pilot.turn(yaw=180)
    gate = pilot.props["gate"]
    pilot.jump(gate @ at(4, 0.74, -1))
    pilot.wait(0.1)
    pilot.jump(gate @ at(2, 0.74, -1))
    pilot.turn(yaw=90)
    assert pilot.tasks == {"gate": 250 + 200}
    pilot.turn(yaw=270)
    assert pilot.tasks == {"gate": 250 + 400}


def quarters(*degrees: float) -> int:
    turns = QuarterTurns()
    for angle in degrees:
        for _ in range(90):
            turns.turn(math.radians(angle) / 90)
    return turns.count


def test_going_back_to_the_last_orientation_does_not_count():
    assert quarters(90, -90) == 1
    assert quarters(90, -90, 90, -90) == 1
    assert quarters(180, -90) == 2
    assert quarters(180, -180) == 3  # the second quarter back is another orientation again
    assert quarters(45, -45, 60) == 0
    assert quarters(-720) == 8


# The slalom


@pytest.mark.parametrize("course", ["D1", "M1"])
@pytest.mark.parametrize("lane", [0.74, -0.74])
def test_the_slalom_on_the_gates_side(course, lane):
    pilot = Pilot(course)
    pilot.through_gate(lane)
    for i in range(3):
        row = pilot.props[f"slalom_{i + 1}"]
        pilot.go(row @ at(-0.8, lane), row @ at(0.8, lane))
    assert pilot.tasks == {"gate": 250, "slalom": 3 * (400 + 200)}
    assert "slalom row 2, 74 cm" in pilot.log


@pytest.mark.parametrize(
    "y, z, points, says",
    [
        (-0.7, 0.0, 200 + 200, "70 cm right of the red pole: the wrong side"),
        (0.7, 0.72, 400, "70 cm left of the red pole"),  # over the poles
        (0.7, 0.6, 400 + 200, "between the poles' ends"),  # part of the hull is still between
        (1.8, 0.0, 0, "went 28 cm left of slalom row 1's poles"),
        (4.0, 0.0, 0, None),
    ],
)
def test_the_slalom_row_passed_otherwise(y, z, points, says):
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    row = pilot.props["slalom_1"]
    pilot.go(row @ at(-0.8, y), row @ at(-0.8, y, z), row @ at(0.8, y, z))
    assert pilot.tasks.get("slalom", 0) == points
    if says:
        assert says in pilot.log
    else:
        assert "slalom" not in pilot.log


def test_the_other_way_through_the_slalom_left_is_right():
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    row, back = pilot.props["slalom_1"], math.pi
    pilot.go(row @ at(-0.8, 3), row @ at(0.8, 3), row @ at(0.8, -0.7), row @ at(-0.8, -0.7))
    assert pilot.tasks["slalom"] == 400  # backwards, with the red pole on its left
    pilot.go(row @ at(-0.8, 3), row @ at(0.8, 3), row @ at(0.8, -0.7, 0, back))
    pilot.go(row @ at(-0.8, -0.7, 0, back))
    assert pilot.tasks["slalom"] == 600  # the red pole on its right, as the gate's divider
    pilot.go(row @ at(-0.8, -0.7), row @ at(0.8, -0.7))
    assert pilot.tasks["slalom"] == 600  # the higher value stands


def test_caught_on_a_pole_is_not_through():
    """Shaken back and forth across the row, as in the simulator."""
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    row = pilot.props["slalom_1"]
    pilot.go(row @ at(-0.8, -1.0))
    for _ in range(5):
        pilot.go(row @ at(0.2, -1.0), row @ at(-0.2, -1.0))
    assert "slalom" not in pilot.tasks
    pilot.go(row @ at(-0.8, 0.7), row @ at(0.8, 0.7))
    assert pilot.tasks["slalom"] == 600


def test_half_way_through_the_gate_and_back_is_not_through():
    pilot = Pilot()
    gate = pilot.props["gate"]
    pilot.go(pilot.pose @ at(0, 0, -0.9), gate @ at(-1, 0.74, -1), gate @ at(0.3, 0.74, -1))
    pilot.go(gate @ at(-1, 0.74, -1))
    assert pilot.tasks == {}
    pilot.go(gate @ at(1, -0.74, -1))
    assert (pilot.tasks, pilot.score["role"]) == ({"gate": 250}, pilot.truth.gate[1]["right"])


# The bins


@pytest.mark.parametrize(
    "crates, points",
    [
        (["bin_SURVEY_1", "bin_SURVEY_2"], 1600),
        (["bin_SURVEY_2", "bin_SURVEY_2"], 1100),
        (["bin_SURVEY_1", "bin_SEARCH_1"], 1100),
        (["bin_SEARCH_1", "bin_SEARCH_2"], 600),
    ],
)
def test_markers(crates, points):
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    pilot.jump(pilot.props["bin_SURVEY_1"] @ at(0, 0, 0.5))
    for i, crate in enumerate(crates):
        pilot.drop(i, crate, 0.1, -0.1)
    assert pilot.tasks["bins"] == points


def test_a_marker_beside_a_crate():
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    pilot.jump(pilot.props["bin_SURVEY_1"] @ at(0, 0, 0.5))
    pilot.drop(0, "bin_SURVEY_1", y=-0.3, z=-0.55)
    pilot.drop(1, "bin_SURVEY_1", z=0.1)
    assert "bins" not in pilot.tasks
    assert "marker 0 came to rest 13 cm beside bin_SURVEY_1" in pilot.log
    assert "marker 1 came to rest on top of bin_SURVEY_1" in pilot.log


def test_a_marker_let_go_before_the_gate_never_counts():
    pilot = Pilot()
    pilot.go(pilot.pose @ at(0, 0, -1))
    pilot.jump(pilot.props["bin_SURVEY_1"] @ at(0, 0, 0.5))
    pilot.drop(0, "bin_SURVEY_1")
    pilot.jump(pilot.props["gate"] @ at(-2, 0.74, -1))
    pilot.go(pilot.props["gate"] @ at(1.5, 0.74, -1))
    pilot.wait(2)
    assert pilot.tasks == {"gate": 250}


def test_where_a_marker_was_let_go_is_noted():
    pilot = Pilot()
    pilot.through_gate()
    dropper = DROPPERS[0].xyz
    pilot.jump(pilot.props["bin_SURVEY_1"] @ at(0.15, 0, 0.5) @ at(-dropper[0], -dropper[1]))
    pilot.wait(0.1)
    x, y, z = (pilot.pose @ DROPPERS[0]).xyz
    pilot.markers[0] = (x, y, z - 0.25)
    pilot.wait(0.1)
    assert "marker 0 let go 15 cm from the middle of bin_SURVEY_1" in pilot.log


def test_a_marker_falling_through_the_air_above_a_crate_does_not_count_yet():
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    for i in range(20):
        pilot.markers[0] = (pilot.props["bin_SURVEY_1"] @ at(0, 0, 0.3 - 0.03 * i)).xyz
        pilot.wait(0.1)
    assert "bins" not in pilot.tasks


# The torpedoes


def openings(pilot):
    return {f"{o.role} {o.size}": o.at for o in GAME.openings(pilot.truth.layout)}


@pytest.mark.parametrize(
    "shots, points",
    [
        (["SURVEY large", "SURVEY small"], 1400 + 2 * 400),
        (["SURVEY small", "SURVEY large"], 1200 + 2 * 400),
        (["SURVEY large", "SURVEY large"], 1200 + 2 * 400),
        (["SEARCH large", "SEARCH small"], 1200 + 2 * 400),
    ],
)
def test_torpedoes_through_the_openings(shots, points):
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    for i, shot in enumerate(shots):
        y, z = openings(pilot)[shot]
        pilot.fire(i, y + 0.01, z - 0.02)
    assert pilot.tasks["torpedoes"] == points


@pytest.mark.parametrize("size, brushes, hits", [("large", 0.052, 0.058), ("small", 0.040, 0.045)])
def test_the_fins_may_brush_the_rim(size, brushes, hits):
    """They stand out further than the body, which is through all the same."""
    for off, points in ((brushes, 1000), (hits, 300)):
        pilot = Pilot()
        pilot.through_gate(lane=0.74)
        y, z = openings(pilot)[f"SURVEY {size}"]
        pilot.fire(0, y - off, z)
        assert pilot.tasks["torpedoes"] == points


def test_a_launch_says_what_it_was_aimed_at():
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    y, z = openings(pilot)["SURVEY large"]
    pilot.fire(0, y + 0.02, z - 0.01, nose=0.6)
    aimed = "torpedo 0 launched from 0.60 m, aimed 2 cm left and 1 cm below the middle of"
    assert f"{aimed} opening_SURVEY_large" in pilot.log


@pytest.mark.parametrize("ahead, lost", [(3, 0), (-3, 0), (0, 15), (3, 40)])
def test_samples_that_come_late_or_never_launch_nothing(ahead, lost):
    """At cruise a torpedo is 4 cm from where its tube was 60 ms ago. On a busy computer the
    vehicle's sample of then may be the nearest there is."""
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    poses = [pilot.pose @ at(-0.012 * i, 0.0) for i in range(100)]
    start = pilot.t
    for i in range(-3, 103):
        if 0 <= i < 100 and not 30 <= i < 30 + lost:
            pilot.referee.vehicle(start + 0.02 * (i + 1), poses[i])
        if 0 <= i + ahead < 100:
            t = start + 0.02 * (i + ahead + 1)
            for k in range(2):
                pilot.referee.torpedo(k, t, poses[i + ahead] @ TUBES[k])
                ball = (poses[i + ahead] @ DROPPERS[k]).xyz
                pilot.referee.marker(k, t, np.array(ball))
    pilot.step += 100
    assert "launched" not in pilot.log and "let go" not in pilot.log
    pilot.fire(0, *openings(pilot)["SURVEY large"])
    assert pilot.tasks["torpedoes"] == 1000


def test_what_swings_in_its_place_is_still_aboard():
    """The simulator's glue gives. Torpedoes that seemed to have left their tubes in a hard turn cost
    a run what they scored later."""
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    for i in range(50):
        swing = at(0.0, 0.08 * math.sin(i), 0.08 * math.cos(i))
        for k in range(2):
            pilot.referee.torpedo(k, pilot.t, pilot.pose @ swing @ TUBES[k])
            ball = (pilot.pose @ swing @ DROPPERS[k]).xyz
            pilot.referee.marker(k, pilot.t, np.array(ball))
        pilot.wait(0.02)
    assert "launched" not in pilot.log and "let go" not in pilot.log
    pilot.fire(0, *openings(pilot)["SURVEY large"])
    assert pilot.tasks["torpedoes"] == 1000


@pytest.mark.parametrize("nose", [0.05, 0.12, 0.2])
def test_a_torpedo_from_right_in_front(nose):
    """It is through the sheet before it is clear of its tube."""
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    pilot.fire(0, *openings(pilot)["SURVEY large"], nose=nose)
    assert pilot.tasks["torpedoes"] == 600


@pytest.mark.parametrize("nose, points", [(0.47, 1000), (0.45, 800), (0.31, 800), (0.28, 600)])
def test_a_torpedo_from_further_away(nose, points):
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    pilot.fire(0, *openings(pilot)["SURVEY large"], nose=nose)
    assert pilot.tasks["torpedoes"] == points


@pytest.mark.parametrize("bounce", [False, True])
def test_a_torpedo_that_only_touches_the_board(bounce):
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    y, z = openings(pilot)["SURVEY large"]
    pilot.fire(0, y + 0.07, z + 0.03, bounce=bounce, reach=5.0 if bounce else 0.72)
    assert pilot.tasks["torpedoes"] == 300
    assert "torpedo 0 only touched the board, 7 cm left and 3 cm above the middle" in pilot.log


@pytest.mark.parametrize(
    "y, z, reach, says",
    [
        (0.5, 0.0, 2.0, "torpedo 0 missed the board, 30 cm left"),
        (0.2, 0.05, 0.3, "torpedo 0 stopped 0.23 m short of the board"),
    ],
)
def test_a_torpedo_that_misses(y, z, reach, says):
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    pilot.fire(0, y, z, reach=reach)
    assert "torpedoes" not in pilot.tasks
    assert says in pilot.log


def test_a_torpedo_stuck_in_an_opening_only_touched():
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    pilot.fire(0, *openings(pilot)["SURVEY large"], reach=0.6)
    assert pilot.tasks["torpedoes"] == 300


# The octagon


def test_surfacing_in_the_octagon():
    pilot = Pilot()
    pilot.through_gate()
    pilot.surface(x=0.1, y=-0.1, yaw=math.pi / 4)  # between two pictures
    pilot.wait(3)
    assert pilot.tasks == {"gate": 250, "octagon": 800}
    pilot.dive()
    pilot.wait(1)
    assert pilot.score["state"] == "running"


def test_surfacing_half_outside_the_octagon():
    pilot = Pilot()
    pilot.through_gate()
    pilot.surface(x=1.2, yaw=math.pi / 8)
    pilot.wait(3)
    assert pilot.tasks["octagon"] == 400


def test_surfacing_elsewhere_ends_the_run():
    pilot = Pilot()
    pilot.through_gate()
    pilot.surface(x=2.0)
    pilot.wait(0.5)
    assert pilot.score["state"] == "over"
    assert pilot.score["ended"] == "surfaced outside the octagon"
    pilot.surface()
    pilot.wait(3)
    assert "octagon" not in pilot.tasks


@pytest.mark.parametrize("facing, points", [(3, 400), (1, 400), (0, 200), (2, 200)])
def test_facing_an_image_without_objects(facing, points):
    """Of the role's two images either is the role's, but neither the correct one."""
    pilot = Pilot()  # SURVEY
    pilot.through_gate()
    pilot.surface(yaw=facing * math.pi / 2 + 0.2)
    pilot.wait(3)
    assert pilot.tasks["octagon"] == 800 + points


def test_turning_past_the_pictures_is_not_facing_one():
    pilot = Pilot()
    pilot.through_gate()
    pilot.surface(yaw=math.pi / 4)
    for _ in range(700):  # at 0.45 rad/s
        pilot.tick(pilot.pose @ at(0, 0, 0, 0.009))
    assert pilot.tasks["octagon"] == 800


def test_an_object_in_its_basket():
    pilot = Pilot()
    pilot.through_gate()
    pilot.deliver("plug", "SURVEY")
    got = {award["what"]: award["points"] for award in pilot.score["awards"]}
    assert got["surfaced with plug"] == 400
    assert got["let go of plug"] == 200
    assert got["plug in SURVEY's basket"] == 700
    pilot.surface(yaw=3 * math.pi / 2)  # the compass
    pilot.wait(3)
    assert max(a["points"] for a in pilot.score["awards"] if "facing" in a["what"]) == 700


def test_an_object_that_swings_in_the_jaws_was_not_let_go():
    pilot = Pilot()
    pilot.through_gate()
    pilot.jump(at(*pilot.objects["plug"], pilot.pose.rpy[2]) @ at(*(-g for g in GRASP)))
    pilot.held = ("plug", GRASP)
    pilot.go(pilot.pose @ at(0, 0, 0.3))
    x, y, z = GRASP
    pilot.held = ("plug", (x, y + 0.15, z))
    pilot.wait(0.5)
    assert "let go of plug" not in pilot.log
    pilot.held = ("plug", (x, y + 0.25, z))
    pilot.wait(0.5)
    assert "let go of plug" in pilot.log


def test_the_second_object_wants_the_second_image():
    pilot = Pilot()
    pilot.through_gate()
    pilot.deliver("plug", "SURVEY")
    pilot.deliver("pill", "SURVEY")
    got = {award["what"]: award["points"] for award in pilot.score["awards"]}
    assert got["pill in SURVEY's basket: the wrong one"] == 500
    pilot.surface(yaw=math.pi / 2)
    pilot.wait(3)
    assert "surfaced facing the hammer_and_wrench with 2 objects in the baskets" in pilot.log
    assert max(a["points"] for a in pilot.score["awards"] if "facing" in a["what"]) == 700


@pytest.mark.parametrize("turns, points", [(1, 1000), (2, 500), (3, 0)])
def test_turns_for_the_objects(turns, points):
    pilot = Pilot()
    pilot.through_gate()
    pilot.deliver("bandage", "SEARCH")
    before = pilot.tasks["octagon"]
    pilot.turn(yaw=360 * turns)
    pilot.wait(2)
    assert pilot.tasks["octagon"] - before == points


def test_turns_without_objects_score_nothing():
    pilot = Pilot()
    pilot.through_gate()
    pilot.jump(pilot.props["octagon"] @ at(0, 0, -1))
    pilot.turn(yaw=360)
    pilot.wait(2)
    assert "octagon" not in pilot.tasks


def test_an_object_nudged_on_the_table_is_not_picked_up():
    pilot = Pilot()
    pilot.through_gate()
    pilot.go(at(*pilot.objects["pill"]) @ at(*(-g for g in GRASP)))
    pilot.objects["pill"] = pilot.objects["pill"] + (0.08, 0.0, 0.0)
    pilot.go(pilot.pose @ at(0, 0, 0.4))
    pilot.wait(2)
    assert "octagon" not in pilot.tasks


def test_whole_turns():
    def turns(*degrees):
        spin = FullTurns()
        for angle in degrees:
            for _ in range(180):
                spin.turn(math.radians(angle) / 180)
        return spin.count

    assert turns(300) == 0
    assert turns(345) == turns(-345) == 1
    assert turns(720) == 2
    assert turns(5, -365) == 1
    assert turns(360, -360) == 2
    assert turns(200, -200, 200) == 0


# Home, the pinger and the clock


def test_return_home():
    pilot = Pilot()
    gate = pilot.props["gate"]
    pilot.through_gate(after=1.0)
    pilot.go(gate @ at(-1, 0.7, -1))  # straight back: it never left
    assert "home" not in pilot.tasks
    pilot.jump(gate @ at(3.5, 0.7, -1, math.pi))
    pilot.wait(0.1)
    pilot.jump(gate @ at(1, 0.7, -1, math.pi))
    pilot.go(gate @ at(-1, 0.7, -1, math.pi))
    assert pilot.tasks == {"gate": 250, "home": 300}


def slalom(pilot):
    pilot.jump(pilot.props["slalom_1"] @ at(-0.8, 0.7))
    pilot.go(pilot.props["slalom_1"] @ at(0.8, 0.7))


def test_random_pinger_in_its_order():
    pilot = Pilot(pinger="torpedo_board", random_pinger=True)
    pilot.through_gate()
    assert pilot.referee.pinger == "torpedo_board"
    pilot.fire(0, *openings(pilot)["SURVEY large"])
    assert pilot.tasks["pinger"] == 500
    assert pilot.referee.pinger == "octagon"
    pilot.surface()
    pilot.wait(2)
    assert pilot.tasks["pinger"] == 2000


def test_random_pinger_in_the_other_order():
    pilot = Pilot(pinger="octagon", random_pinger=True)
    pilot.through_gate()
    pilot.fire(0, *openings(pilot)["SURVEY large"])
    pilot.surface()
    pilot.wait(2)
    assert "pinger" not in pilot.tasks
    assert "torpedo_board scored before the octagon" in pilot.log


@pytest.mark.parametrize("random", [False, True])
def test_a_pinger_asked_for_scores_nothing(random):
    pilot = Pilot(pinger="octagon", random_pinger=random)
    pilot.through_gate()
    pilot.referee.switch_pinger(pilot.t, "torpedo_board")
    assert pilot.referee.pinger == "torpedo_board"
    pilot.fire(0, *openings(pilot)["SURVEY large"])
    assert "pinger" not in pilot.tasks
    assert ("no points for a random one" in pilot.log) == random


@pytest.mark.parametrize("random, starts_with", [(False, "octagon"), (True, "torpedo_board")])
def test_the_pinger_of_the_next_run(random, starts_with):
    """The one that was asked for, or the one that was drawn."""
    pilot = Pilot(pinger="torpedo_board", random_pinger=random)
    pilot.referee.kill_switch(pilot.t, True)
    pilot.referee.switch_pinger(pilot.t, "octagon")
    pilot.referee.kill_switch(pilot.t, False)
    assert pilot.referee.pinger == starts_with


def test_the_time_left_counts_after_the_three_tasks():
    pilot = Pilot()
    pilot.through_gate()
    slalom(pilot)
    pilot.jump(pilot.props["bin_SURVEY_1"] @ at(0, 0, 0.5))
    pilot.drop(0, "bin_SEARCH_1")
    pilot.surface()
    pilot.wait(2)
    pilot.referee.mission_over(pilot.t)
    elapsed = pilot.t - 1.5
    pilot.wait(6)
    assert pilot.score["ended"] == "mission finished"
    assert pilot.score["time"] == pytest.approx(elapsed, abs=0.1)
    assert pilot.tasks["time"] == pytest.approx(100 * (900 - elapsed) / 60, abs=0.2)


@pytest.mark.parametrize("without", ["slalom", "marker", "octagon"])
def test_no_time_bonus_without_one_of_them(without):
    pilot = Pilot()
    pilot.through_gate()
    if without != "slalom":
        slalom(pilot)
    pilot.jump(pilot.props["bin_SURVEY_1"] @ at(0, 0, 0.5))
    if without != "marker":
        pilot.drop(0, "bin_SURVEY_1")
    pilot.surface(x=0.0 if without != "octagon" else 1.2)
    pilot.wait(2)
    pilot.referee.mission_over(pilot.t)
    pilot.wait(6)
    assert pilot.score["state"] == "over"
    assert "time" not in pilot.tasks


def test_the_run_ends_after_its_time():
    pilot = Pilot()
    pilot.through_gate()
    pilot.step += 50 * 880
    pilot.wait(40)
    assert pilot.score["ended"] == "out of time"
    assert pilot.score["time"] == 900
    slalom(pilot)
    assert "slalom" not in pilot.tasks


def test_a_marker_still_falling_when_the_mission_finishes_counts():
    pilot = Pilot()
    pilot.through_gate()
    pilot.jump(pilot.props["bin_SURVEY_1"] @ at(0, 0, 0.5))
    pilot.referee.mission_over(pilot.t)
    pilot.drop(0, "bin_SURVEY_1")
    pilot.wait(5)
    assert pilot.tasks["bins"] == 800


# Kills and new runs


def test_a_kill_ends_the_run_and_a_release_starts_another():
    pilot = Pilot()
    pilot.through_gate()
    pilot.fire(0, *openings(pilot)["SURVEY large"])
    pilot.referee.kill_switch(pilot.t, True)
    killed = pilot.t - 1.5
    pilot.wait(8)
    score = pilot.score
    assert (score["state"], score["ended"], score["run"]) == ("over", "killed", 1)
    assert score["time"] == pytest.approx(killed, abs=0.1)
    pilot.referee.kill_switch(pilot.t, False)
    assert (pilot.score["state"], pilot.score["run"], pilot.tasks) == ("running", 2, {})
    pilot.go(pilot.props["gate"] @ at(-2, 4, -1))
    pilot.through_gate()
    assert pilot.tasks == {"gate": 250}  # and nothing for the torpedo already through


def test_every_kill_ends_the_run():
    """However short: no propeller may start by itself after one."""
    pilot = Pilot()
    pilot.through_gate()
    pilot.referee.kill_switch(pilot.t, True)
    assert pilot.score["ended"] == "killed"
    pilot.wait(0.1)
    pilot.referee.kill_switch(pilot.t, False)
    slalom(pilot)
    assert (pilot.score["run"], pilot.tasks) == (2, {})


def test_only_a_release_after_a_kill_starts_a_run():
    pilot = Pilot()
    pilot.referee.kill_switch(pilot.t, False)  # said again
    assert pilot.referee.runs == 1
    pilot.go(pilot.pose @ at(0, 0, -1), pilot.pose @ at(0, 3, -1), pilot.pose @ at(0, 3, 0))
    pilot.wait(1)
    assert pilot.score["ended"] == "surfaced outside the octagon"
    pilot.referee.kill_switch(pilot.t, False)
    assert (pilot.referee.runs, pilot.score["state"]) == (1, "over")


def test_what_comes_after_the_mission_does_not_change_how_it_ended():
    pilot = Pilot()
    pilot.through_gate()
    pilot.referee.mission_over(pilot.t, "mission failed")
    over = pilot.t - 1.5
    pilot.wait(1)
    pilot.referee.kill_switch(pilot.t, True)
    assert (pilot.score["state"], pilot.score["ended"]) == ("over", "mission failed")
    assert pilot.score["time"] == pytest.approx(over, abs=0.1)


def test_a_release_seen_late_starts_the_run():
    """Without having seen the kill before it."""
    pilot = Pilot()
    pilot.referee.kill_switch(pilot.t, False)
    assert pilot.referee.runs == 1


# What it runs into


def test_what_holds_the_vehicle_is_said_while_it_does():
    pilot = Pilot()
    pilot.touches = ["slalom_2"]
    pilot.wait(9.5)
    assert "slalom_2" not in pilot.log
    pilot.wait(1)
    [event] = pilot.referee.events
    assert (event.text, event.prop, event.loud) == (
        "HELD by slalom_2 for 10 s now",
        "slalom_2",
        True,
    )
    pilot.wait(9.5)
    pilot.touches = []
    pilot.wait(0.9)
    assert pilot.score["held"] == {}  # it may still have come back
    pilot.wait(0.5)
    [_, event] = pilot.referee.events
    assert (event.text, event.loud) == ("was HELD by slalom_2 for 20 s", True)
    assert pilot.score["held"] == pilot.score["touched"] == {"slalom_2": pytest.approx(20, abs=0.3)}


def test_what_it_brushes_is_noted_once_it_is_past():
    pilot = Pilot()
    for touches, seconds in ((["bins"], 0.5), ([], 0.8), (["bins", "floor"], 0.7), ([], 1.5)):
        pilot.touches = touches
        pilot.wait(seconds)
    assert [e.text[:-6] for e in pilot.referee.events] == ["touched bins for", "touched floor for"]
    assert not any(event.loud for event in pilot.referee.events)
    pilot.touches = ["floor"]
    pilot.wait(1)
    pilot.referee.kill_switch(pilot.t, True)  # still there when the run ends
    touched = {"bins": pytest.approx(2.0, abs=0.2), "floor": pytest.approx(1.7, abs=0.2)}
    assert (pilot.score["touched"], pilot.score["held"]) == (touched, {})
    pilot.referee.kill_switch(pilot.t, False)
    assert pilot.score["touched"] == {}


def test_a_vehicle_kept_at_a_pole(monkeypatch):
    monkeypatch.setattr(
        sub_sim.contacts, "get_package_share_directory", lambda _: Path(__file__).parents[1]
    )
    pilot = Pilot()
    pilot.through_gate(lane=0.74)
    assert pilot.score["touched"] == {}
    pilot.referee._contacts = Contacts(pilot.truth, VEHICLE)
    row = pilot.props["slalom_2"]
    pilot.go(row @ at(-1.5, 0.35), row @ at(-0.51, 0.35))  # its left side plate at the red pole
    pilot.wait(20)
    pilot.go(row @ at(-1.5, 0.35))
    pilot.wait(1.5)
    assert "was HELD by slalom_2 for 20 s" in pilot.log


# Telling


def test_the_report_says_what_was_off():
    errors = Errors(start_x=0.2, bearing=-7.0)
    pilot = Pilot(conditions="pool", errors=errors)
    assert pilot.score["conditions"] == "pool"
    assert pilot.score["errors"]["bearing"] == -7.0
    assert pilot.score["start"] == pilot.truth.start


def test_the_report_is_what_the_awards_add_up_to():
    pilot = Pilot(coin_flip="heads")
    assert pilot.score["state"] == "running" and pilot.score["score"] == 0
    pilot.through_gate()
    slalom(pilot)
    score = pilot.score
    assert score["score"] == sum(award["points"] for award in score["awards"]) == 550 + 600
    assert [award["time"] for award in score["awards"]] == sorted(
        a["time"] for a in score["awards"]
    )
    assert {"task", "what", "points", "time"} == set(score["awards"][0])
    assert (score["course"], score["seed"], score["coin_flip"]) == ("D1", None, "heads")
