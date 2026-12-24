"""Scores a run as the judges would, from the simulator's ground truth alone. No ROS here.

The rules are the 2026 handbook's (sections 3.2, 3.4 and 4.2), the points, limits and sizes the game
file's. Poses are in the pool frame (truth.py), times in seconds. What a judge decides by eye is a
rule of thumb here, marked "by eye".
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from sub_description.game import Game, Opening
from sub_description.vehicle import Transform, Vehicle
from sub_sim.truth import Truth, crates_by_name, object_height, octagon_pictures

# Boxes around the hull in base_link [m], x, y and z from and to: the frame, and the tube on top
HULL = (
    ((-0.46, 0.49), (-0.36, 0.36), (-0.21, 0.13)),
    ((-0.34, 0.34), (-0.15, 0.15), (0.13, 0.38)),
)
TORPEDO_LENGTH = 0.106
TORPEDO_RADIUS = 0.008  # at its middle: the fins, 5 mm wider, may brush an opening's rim

START_ZONE = 2.0  # [m] around the release, by eye: the vehicle has to submerge in it (3.2.1)
BOBBING = 0.2  # [m] the vehicle's top may go under in it before it dives, and come out again
NEAR = 3.0  # [m] a task's buffer: leaving it ends the attempt (4.2.1), and style only counts inside
# [m] What is further than this from its place aboard has left the vehicle. Stonefish's glue gives:
# in a hard turn torpedoes swing by 4 cm, in a collision markers by 8
LOOSE = 0.2
SETTLE_TIME = 5.0  # [s] after the mission is over, for the last marker or torpedo to arrive
FLIGHT_TIME = 4.0  # [s] a torpedo gets to reach the board
SLOW = 0.1  # [rad/s] by eye: turning slower than this is facing something, or having stopped
QUARTER = math.pi / 2
QUARTER_SLACK = math.radians(10)  # by eye: how early a quarter turn counts
TURN_SLACK = math.radians(30)  # by eye: how early a whole one does
# [s] How often to look what the vehicle touches, how soon it has let go of it, and from when on it is
# held by it: a vehicle that is entangled has ended its run, says the handbook
FEEL, LET_GO, HELD = 0.1, 1.0, 10.0

# [m/s] and [rad/s] No thruster makes the vehicle this fast. When two bodies are pushed into each other
# the physics may, at up to a thousand times that, and what scores then is no score
IMPOSSIBLE = 2.5, 3.5
BLEW_UP = "the simulation blew up"

CORNERS = np.array([[x, y, z, 1.0] for xs, ys, zs in HULL for x in xs for y in ys for z in zs]).T
# Pairs of a box's corners that differ in one axis
EDGES = np.array(
    [
        (box + i, box + i + bit)
        for box in (0, 8)
        for bit in (1, 2, 4)
        for i in range(8)
        if not i & bit
    ]
).T
# Outward normals of an octagon's sides
OCTAGON = np.array([[math.cos(a), math.sin(a)] for a in np.arange(8) * math.tau / 8])


@dataclass(frozen=True)
class Award:
    task: str
    what: str
    points: float
    time: float  # [s] since the release


@dataclass(frozen=True)
class Event:
    """Something worth logging. `prop` is the one it happened at, by the name missions use."""

    time: float
    text: str
    points: float = 0.0
    prop: str | None = None
    loud: bool = False  # nobody may miss it


class QuarterTurns:
    """Counts quarter turns about one axis. Going back to the orientation before does not count
    (3.2.2)."""

    def __init__(self):
        self.count = 0
        self._angle = 0.0
        self._quarter = 0
        self._before: int | None = None

    def turn(self, by: float) -> None:
        self._angle += by
        for step in (1, -1):
            reached = self._quarter + step
            if step * (self._angle - reached * QUARTER) >= -QUARTER_SLACK:
                self.count += reached != self._before
                self._before, self._quarter = self._quarter, reached


class FullTurns:
    """Counts whole turns of yaw, whichever way round."""

    def __init__(self):
        self._yaw = 0.0
        self._start = self._end = 0.0  # of the sweep in one direction that is going on
        self._done = 0

    def turn(self, by: float) -> None:
        self._yaw += by
        swept = self._end - self._start
        if (self._yaw - self._end) * (swept or by) > 0:
            self._end = self._yaw
        elif abs(self._yaw - self._end) > math.pi / 4:  # turned back
            self._done = self.count
            self._start, self._end = self._end, self._yaw

    @property
    def count(self) -> int:
        return self._done + int((abs(self._end - self._start) + TURN_SLACK) // math.tau)


class Still:
    """Whether something has kept within 2 cm of a place for a second."""

    def __init__(self):
        self._place: np.ndarray | None = None
        self._since = 0.0

    def __call__(self, t: float, position: np.ndarray) -> bool:
        if self._place is None or np.linalg.norm(position - self._place) > 0.02:
            self._place, self._since = position, t
        return t - self._since >= 1.0


class Lasting:
    """Whether a condition has held for `duration` without a break."""

    def __init__(self, duration: float):
        self._duration = duration
        self._since: float | None = None

    def __call__(self, t: float, holds: bool) -> bool:
        if not holds:
            self._since = None
            return False
        if self._since is None:
            self._since = t
        return t - self._since >= self._duration


class Passage:
    """Through the plane x = 0 of a prop, once all of the hull is: not by getting caught in it and
    shaken back and forth."""

    def __init__(self):
        self._side = 0  # where all of the hull was last, along x
        self._crossing: tuple[np.ndarray, np.ndarray] | None = None

    def __call__(
        self, before: np.ndarray, now: np.ndarray
    ) -> tuple[int, np.ndarray, np.ndarray] | None:
        """The vehicle's last two poses in the prop's frame. Which way it has just gone through (1:
        along x), where its middle did, and its corners then."""
        corners = now @ CORNERS
        a, b = before[:3, 3], now[:3, 3]
        if (a[0] < 0) != (b[0] < 0):
            self._crossing = a + (b - a) * a[0] / (a[0] - b[0]), corners
        side = int(corners[0].min() > 0) - int(corners[0].max() < 0)
        if not side:
            return None
        came, self._side = self._side, side
        crossing, self._crossing = self._crossing, None  # or that attempt is over
        return (side, *crossing) if came == -side and crossing else None


@dataclass
class Torpedo:
    aboard: bool
    launched_at: float | None = None  # in this run
    distance: float = 0.0  # [m] from the hull to the sheet at the launch
    landed: bool = False
    opening: str | None = None  # it went through
    nose: np.ndarray | None = None  # where it was last, in the board's frame, from the tube on
    step: np.ndarray = field(default_factory=lambda: np.zeros(3))  # and how it had got there
    touched: np.ndarray | None = None  # y, z on the sheet
    crossed: np.ndarray | None = None  # y, z where its middle went through the sheet's plane


@dataclass
class Marker:
    aboard: bool
    dropped: bool = False  # in this run
    crate: str | None = None
    still: Still = field(default_factory=Still)


@dataclass
class Object:
    still: Still = field(default_factory=Still)
    height: float | None = None  # [m] where it lay on the table
    held: bool = False
    lifted: bool = False
    carried: bool = False  # in this run
    basket: str | None = None  # the role whose it is in
    surfaced: Lasting = field(default_factory=lambda: Lasting(1.0))


@dataclass
class Touch:
    since: float
    last: float
    holds: bool = False


@dataclass
class Run:
    """What a run has come to, from its release at `start`."""

    start: float
    torpedoes: list[Torpedo]
    markers: list[Marker]
    pinger_first: str | None  # the task that has to score first for the random pinger's points
    awards: dict[str, Award] = field(default_factory=dict)
    end: float | None = None
    ended: str = ""
    mission_over: tuple[float, str] | None = None  # since when, and how it ended

    taken: str | None = None  # the role, by the side of the gate passed: nothing scores before
    left_lane: bool = False
    released_at: np.ndarray | None = None  # x, y
    afloat: bool = False  # has been: a release may also come before it has risen after a kill
    dived: bool = False  # since: now it may not surface any more
    breach: Lasting = field(default_factory=lambda: Lasting(0.2))

    passages: defaultdict[str, Passage] = field(default_factory=lambda: defaultdict(Passage))
    gate_touched: bool = False  # since all of the hull was on one side of it
    been_away: bool = False  # from the gate, since passing it
    faced_gate: bool = False
    style: list[QuarterTurns] | None = None  # roll, pitch, yaw of the attempt going on

    surfaced: Lasting = field(default_factory=lambda: Lasting(1.0))
    wholly_surfaced: bool = False
    facing: dict[str, Lasting] = field(default_factory=dict)
    spin: FullTurns = field(default_factory=FullTurns)
    spun: Lasting = field(default_factory=lambda: Lasting(1.5))

    felt: float = -math.inf  # when it was last looked at what the vehicle touches
    touching: dict[str, Touch] = field(default_factory=dict)
    touched: dict[str, float] = field(default_factory=dict)  # [s] in all, by what
    held: dict[str, float] = field(default_factory=dict)  # [s] at once, by what held it longest


class Referee:
    """Feed it the ground truth as it comes: the kill switch, and samples of the vehicle, torpedoes,
    markers and objects, each in the order of its own time. A run lasts from a release to its end,
    and any kill is one; the next release starts another. Whoever feeds it logs and clears
    `events`. With `gate_passed` every run counts as through the gate on the role's side from its
    start, to score one task alone: nothing scores before the gate (4.2.1). `contacts` tells what the
    vehicle touches from its pose (contacts.Contacts); without it nobody looks."""

    def __init__(
        self,
        truth: Truth,
        game: Game,
        vehicle: Vehicle,
        role: str,
        random_role: bool = False,
        gate_passed: bool = False,
        contacts: Callable[[np.ndarray], list[str]] = lambda _: [],
    ):
        self.truth, self.game = truth, game
        self._contacts = contacts
        self.role = role
        self.random_role = random_role
        self.gate_passed = gate_passed
        self.pinger = truth.pinger  # the one that is on
        self.run: Run | None = None
        self.runs = 0
        self.events: list[Event] = []

        self._props = truth.named(game)
        self._inverse = {name: pose.inverse().M for name, pose in self._props.items()}
        self._rows = [name for name in self._props if name.startswith("slalom_")]
        self._crates = crates_by_name(game)
        # The partial courses have neither
        self._has_board, self._has_octagon = truth.layout is not None, "octagon" in self._props
        self._openings = {
            f"opening_{o.role}_{o.size}": o
            for o in (game.openings(truth.layout) if self._has_board else ())
        }
        pictures = octagon_pictures(game)
        self._pictures = {  # whose, what it shows and where it hangs in the octagon
            f"image_{role.name}_{i + 1}": (role.name, art, pictures[art].M[:2, 3])
            for role in game.roles.values()
            for i, art in enumerate(role.images)
        }
        self._tubes = [vehicle.pose(f"torpedo_{i}_link").M for i in range(2)]
        self._droppers = [np.array(vehicle.pose(f"dropper_{i}_link").xyz) for i in range(2)]
        self._grasp = np.array(vehicle.pose("grasp_link").xyz)

        self._killed: bool | None = None  # nobody has said yet
        self._vehicle: tuple[float, np.ndarray] | None = None  # the last sample
        self._before: tuple[float, np.ndarray, dict[str, np.ndarray]] | None = None
        self._torpedoes = [Torpedo(aboard=True), Torpedo(aboard=True)]
        self._markers = [Marker(aboard=True), Marker(aboard=True)]
        self._objects = {name: Object() for role in game.roles.values() for name in role.objects}

    # What happens

    def kill_switch(self, t: float, killed: bool) -> None:
        was, self._killed = self._killed, killed
        if killed and self._running():
            self._finish(t, "killed")
        elif not killed and was is not False:
            self._begin(t)

    def mission_over(self, t: float, how: str = "mission finished") -> None:
        """The mission has nothing left to do, so the team lead ends the run."""
        if (run := self._running()) and run.mission_over is None:
            run.mission_over = t, how

    def switch_pinger(self, t: float, pinger: str) -> None:
        """As the team lead may ask at any time. Before the first task has scored, that gives up the
        random pinger's points (4.2.1)."""
        if pinger == self.pinger:
            return
        run = self._running()
        if run and run.pinger_first and "random_pinger_first" not in run.awards:
            run.pinger_first = None
            self._note(t, "pinger switched before its task scored: no points for a random one")
        self.pinger = pinger

    def vehicle(self, t: float, pose: Transform) -> None:
        self._vehicle = t, pose.M
        if (run := self._running()) is None:
            return
        run_time = self.game.limits["run_time"]
        if t - run.start >= run_time:
            self._finish(run.start + run_time, "out of time")
            return
        if run.mission_over is not None and t - run.mission_over[0] >= SETTLE_TIME:
            self._finish(*run.mission_over)
            return
        self._feel(run, t, pose.M)

        relative = {name: self._inverse[name] @ pose.M for name in ("gate", *self._rows)}
        top = (pose.M @ CORNERS)[2].max()
        if run.released_at is None:
            run.released_at = pose.M[:2, 3]
        away = np.hypot(*(pose.M[:2, 3] - run.released_at)) > START_ZONE
        run.afloat |= top > 0
        run.dived |= (top < 0 and away) or (run.afloat and top < -BOBBING)
        before, self._before = self._before, (t, pose.M, relative)
        if before is None or not 0 < t - before[0] < 1.0:
            return
        if self._blown_up(before[1], pose.M, t - before[0]):
            self._finish(t, BLEW_UP)
            return
        turned = _turned(before[1], pose.M)

        self._gate(run, t, before[2]["gate"], relative["gate"], top < 0)
        self._style(run, t, relative["gate"], turned, top < 0)
        inside = False
        if run.taken is not None:
            for name in self._rows:
                self._slalom(run, t, name, before[2][name], relative[name])
            if self._has_octagon:
                in_octagon = self._inverse["octagon"] @ pose.M
                rate = turned[2] / (t - before[0])
                inside = self._octagon(run, t, in_octagon, top > 0, turned[2], rate)
        if run.breach(t, top > 0 and not inside and (run.dived or away)):
            how = "surfaced outside the octagon" if run.dived else "left the start afloat"
            self._finish(t, how)

    def _blown_up(self, before: np.ndarray, now: np.ndarray, elapsed: float) -> bool:
        speed = np.linalg.norm(now[:3, 3] - before[:3, 3]) / elapsed
        cosine = (np.sum(before[:3, :3] * now[:3, :3]) - 1.0) / 2.0
        rate = math.acos(min(1.0, max(-1.0, cosine))) / elapsed
        if speed < IMPOSSIBLE[0] and rate < IMPOSSIBLE[1]:
            return False
        what = f"{BLEW_UP}: no vehicle does {speed:.1f} m/s and {rate:.1f} rad/s"
        self._note(self._vehicle[0], what, loud=True)
        return True

    def torpedo(self, i: int, t: float, pose: Transform) -> None:
        """`pose` is the torpedo's frame: its tail, x ahead."""
        torpedo, run = self._torpedoes[i], self._running()
        if not self._has_board:
            return
        on_board = self._inverse["torpedo_board"]
        if torpedo.aboard:
            if self._off(t, pose.M[:3, 3], self._tubes[i][:3, 3]) < LOOSE:
                return
            torpedo.aboard = False
            if run is None or run.taken is None:
                return
            torpedo.launched_at = t
            self._launched(i, t, torpedo, on_board @ self._vehicle[1])
        if run and torpedo.launched_at is not None and not torpedo.landed:
            self._fly(run, i, t, torpedo, on_board @ pose.M)

    def marker(self, i: int, t: float, position: np.ndarray) -> None:
        marker, run = self._markers[i], self._running()
        if marker.aboard:
            if self._off(t, position, self._droppers[i]) < LOOSE:
                return
            marker.aboard = False
            marker.dropped = run is not None and run.taken is not None
            if marker.dropped:
                away = {name: np.hypot(*self._over(name, position)[:2]) for name in self._crates}
                name = min(away, key=away.get)
                what = f"marker {i} let go {away[name] * 100:.0f} cm from the middle of {name}"
                self._note(t, what, name)
        if run and marker.dropped and marker.still(t, position):
            self._marker_rests(run, i, t, position)

    def object(self, name: str, t: float, position: np.ndarray) -> None:
        thing, run = self._objects[name], self._running()
        still = thing.still(t, position)
        if thing.height is None and still:
            thing.height = position[2]
        if thing.height is None or run is None or run.taken is None:
            return
        # Between the jaws, and until it has left them
        within = LOOSE if thing.held else 0.1
        thing.held = bool(self._off(t, position, self._grasp) < within)
        if thing.held:
            thing.lifted |= bool(position[2] > thing.height + 0.05)
            if thing.lifted:
                thing.carried, thing.basket = True, None
        elif thing.lifted:
            thing.lifted = False
            run.spin = FullTurns()  # turns count from the last object let go
            if np.hypot(*self._over("octagon", position)[:2]) < self._octagon_radius:
                self._give(f"drop {name}", "octagon", "octagon_drop_object", f"let go of {name}", t)
        if thing.carried and still and not thing.held:
            self._object_rests(name, t, thing, position)

    # The rules

    def _gate(
        self, run: Run, t: float, before: np.ndarray, now: np.ndarray, submerged: bool
    ) -> None:
        half = self.game.props["gate"]["half_width"]
        run.been_away |= run.taken is not None and self._from_gate(now) > NEAR
        touched = run.gate_touched
        if (points := _section(now @ CORNERS)) is None:
            run.gate_touched = False
        elif np.abs(points[:, 0]).max() > half or points[:, 1].max() > -0.01:
            run.gate_touched = True

        if (passed := run.passages["gate"](before, now)) is None:
            return
        way, (_, y, z), _ = passed
        between = abs(y) < half and z < 0
        if run.taken is None:
            if between and way > 0:
                self._pass_gate(run, t, y, touched)
            elif between:
                self._note(t, "went through the gate the wrong way", "gate")
            elif 0.0 < abs(y) - half < 2.0:
                self._note(t, f"went {_side(y - math.copysign(half, y))} of the gate", "gate")
        elif between and way < 0 and run.been_away and submerged:
            self._give("home", "home", "return_home", "back through the gate", t, "gate")

    def _pass_gate(self, run: Run, t: float, y: float, touched: bool) -> None:
        run.left_lane = y > 0
        side = "left" if run.left_lane else "right"
        run.taken = self.truth.gate[1][side]
        what = f"through the gate's {side} side, {run.taken}'s"
        self._give("gate", "gate", "gate", what, t, "gate")
        if touched:
            self._note(t, "touched a leg or the bar on the way through the gate", "gate")
        else:  # by eye: a clean pass is a controlled one
            self._give("control", "gate", "maintain_control", "in control through the gate", t)
        if self.truth.coin_flip != "none":
            self._give("coin", "gate", "coin_flip", f"coin flip: {self.truth.coin_flip}", t)
        if run.taken != self.role:
            self._note(t, f"took {run.taken}'s side, not {self.role}'s", "gate")
        elif self.random_role:
            self._give("role", "gate", "random_role", f"the role assigned, {self.role}", t)
        self._award_style(run, t)

    def _from_gate(self, now: np.ndarray) -> float:
        beside = abs(now[1, 3]) - self.game.props["gate"]["half_width"]
        return math.hypot(now[0, 3], max(beside, 0.0))

    def _style(
        self, run: Run, t: float, now: np.ndarray, turned: np.ndarray, submerged: bool
    ) -> None:
        # By eye: turning towards the gate after the coin flip is no style
        run.faced_gate |= submerged and now[0, 0] > math.cos(math.pi / 4)
        if not run.faced_gate or self._from_gate(now) > NEAR:
            run.style = None
            return
        if run.style is None:
            run.style = [QuarterTurns(), QuarterTurns(), QuarterTurns()]
        count = sum(axis.count for axis in run.style)
        for axis, by in zip(run.style, turned, strict=True):
            axis.turn(by)
        if sum(axis.count for axis in run.style) > count:
            self._award_style(run, t)

    def _award_style(self, run: Run, t: float) -> None:
        if run.style is None or run.taken is None:
            return
        points = self.game.points
        roll, pitch, yaw = (axis.count for axis in run.style)
        tilts = min(roll + pitch, int(points["style_max_turns"]))
        yaws = min(yaw, int(points["style_max_turns"]) - tilts)
        counts = ((tilts, "roll or pitch"), (yaws, "yaw"))
        what = " and ".join(f"{n} quarter turns of {axis}" for n, axis in counts if n)
        value = tilts * points["style_roll_pitch"] + yaws * points["style_yaw"]
        self._give("style", "gate", value, f"style: {what}", t, "gate")

    def _slalom(self, run: Run, t: float, name: str, before: np.ndarray, now: np.ndarray) -> None:
        if (passed := run.passages[name](before, now)) is None:
            return
        slalom = self.game.props["slalom"]
        _, (_, y, _), corners = passed
        if now[0, 0] < 0:  # facing the other way, where left is right
            y = -y
        row = name.replace("_", " row ")
        if (outside := abs(y) - slalom["spacing"]) >= 0:
            if name not in run.awards and outside < 1.5:
                self._note(t, f"went {_side(math.copysign(outside, y))} of {row}'s poles", name)
            return
        correct = (y > 0) == run.left_lane
        what = f"{row}, {_side(y)} of the red pole" + ("" if correct else ": the wrong side")
        points = "slalom_correct" if correct else "slalom_any"
        self._give(name, "slalom", points, what, t, name)
        z, end = corners[2], slalom["pole_height"] / 2
        if z.min() < end and z.max() > -end:
            what = f"{row}, between the poles' ends"
            self._give(f"{name} depth", "slalom", "slalom_depth", what, t, name)

    def _marker_rests(self, run: Run, i: int, t: float, position: np.ndarray) -> None:
        half = self.game.props["bins"]["opening"] / 2

        def off(name: str) -> float:
            return np.abs(self._over(name, position)[:2]).max() - half

        nearest = min(self._crates, key=off)
        z = self._over(nearest, position)[2]
        crate, marker = self._crates[nearest], run.markers[i]
        if not (off(nearest) < 0 and crate.picture - crate.rim < z < 0.02):
            if marker.crate is None:
                marker.dropped = False  # looked at once
                miss = f"{off(nearest) * 100:.0f} cm beside" if off(nearest) > 0 else "on top of"
                self._note(t, f"marker {i} came to rest {miss} {nearest}", nearest)
            return
        if marker.crate == nearest:
            return
        marker.crate = nearest
        others = {m.crate for m in run.markers if m is not marker}
        correct = crate.art == self.game.roles[run.taken].bin
        what = f"marker {i} in {nearest}"
        if not correct:
            what += ": the wrong one"
        elif nearest in others:
            what += ", which had one"
        points = "bin_correct" if correct and nearest not in others else "bin_any"
        self._give(f"marker {i}", "bins", points, what, t, nearest)

    def _launched(self, i: int, t: float, torpedo: Torpedo, vehicle: np.ndarray) -> None:
        """`vehicle` is in the board's frame. Says where the tube pointed: a miss is the aim's fault,
        or the flight's."""
        tube = vehicle @ self._tubes[i]
        axis, tail = tube[:3, 0], tube[:3, 3]
        torpedo.nose = tail + axis * TORPEDO_LENGTH
        torpedo.distance = -(vehicle @ CORNERS)[0].max()
        what, name = f"torpedo {i} launched from {torpedo.distance:.2f} m", "torpedo_board"
        if tail[0] < 0 < axis[0]:
            name, miss, _ = self._nearest_opening((tail - axis * tail[0] / axis[0])[1:])
            what += f", aimed {_beside(miss)} the middle of {name}"
        self._note(t, what, name)

    def _fly(self, run: Run, i: int, t: float, torpedo: Torpedo, pose: np.ndarray) -> None:
        """`pose` is in the board's frame."""
        axis, tail = pose[:3, 0], pose[:3, 3]
        nose = tail + axis * TORPEDO_LENGTH
        edge = self.game.props["torpedo_board"]["size"] / 2 + TORPEDO_RADIUS
        was, step = torpedo.nose, nose - torpedo.nose
        if torpedo.touched is None and was[0] < 0:
            # Between two samples it may hit the sheet and bounce off: it was due there
            due = was[0] + torpedo.step[0] > 0
            at_sheet = was - torpedo.step * was[0] / torpedo.step[0] if due else nose
            if (due or nose[0] > -0.015) and np.abs(at_sheet[1:]).max() < edge:
                torpedo.touched = at_sheet[1:]
        middle = nose - axis * TORPEDO_LENGTH / 2
        before = middle - step
        if before[0] < 0 <= middle[0]:
            torpedo.crossed = (before + step * before[0] / (before[0] - middle[0]))[1:]
        torpedo.nose, torpedo.step = nose, step

        if torpedo.crossed is not None and tail[0] > 0:  # all of it is through
            name, miss, opening = self._nearest_opening(torpedo.crossed)
            if np.linalg.norm(miss) <= opening.diameter / 2 - TORPEDO_RADIUS:
                torpedo.opening, torpedo.landed = name, True
                self._award_torpedoes(run, t)
                return
        if t - torpedo.launched_at < FLIGHT_TIME:
            return
        torpedo.landed = True
        where = torpedo.touched if torpedo.touched is not None else torpedo.crossed
        if where is None:
            short = f"torpedo {i} stopped {-nose[0]:.2f} m short of the board"
            self._note(t, short, "torpedo_board")
            return
        name, miss, _ = self._nearest_opening(where)
        off = f"{_beside(miss)} the middle of {name}"
        if torpedo.touched is None:
            self._note(t, f"torpedo {i} missed the board, {off}", name)
        else:  # partial points: the judges gave half in 2026
            half = self.game.points["torpedo_any"] / 2
            what = f"torpedo {i} only touched the board, {off}"
            self._give(f"torpedo {i}", "torpedoes", half, what, t, name)

    def _nearest_opening(self, where: np.ndarray) -> tuple[str, np.ndarray, Opening]:
        """And how far `where` is from its middle."""
        name, opening = min(self._openings.items(), key=lambda item: math.dist(item[1].at, where))
        return name, where - np.array(opening.at), opening

    def _award_torpedoes(self, run: Run, t: float) -> None:
        points, limits = self.game.points, self.game.limits
        for i, torpedo in enumerate(run.torpedoes):
            if torpedo.opening is None:
                continue
            what = f"torpedo {i} through {torpedo.opening}"
            self._give(f"torpedo {i}", "torpedoes", "torpedo_any", what, t, torpedo.opening)
            if torpedo.distance >= limits["far"]:
                far = "torpedo_farther" if torpedo.distance >= limits["farther"] else "torpedo_far"
                what = f"torpedo {i} from {torpedo.distance:.2f} m"
                self._give(f"torpedo {i} far", "torpedoes", far, what, t)
        through = [torpedo for torpedo in run.torpedoes if torpedo.opening]
        order = [o.opening for o in sorted(through, key=lambda torpedo: torpedo.launched_at)]
        if order == [f"opening_{run.taken}_{size}" for size in ("large", "small")]:
            extra = points["torpedo_sequence"] - 2 * points["torpedo_any"]
            what = "the large opening, then the small one"
            self._give("sequence", "torpedoes", extra, what, t)

    @property
    def _octagon_radius(self) -> float:
        return self.game.props["octagon"]["radius"]

    def _octagon(
        self, run: Run, t: float, now: np.ndarray, breached: bool, yaw: float, rate: float
    ) -> bool:
        """Whether the vehicle is inside, where it may surface. It has just turned by `yaw`."""
        inside = bool((OCTAGON @ now[:2, 3]).max() < self._octagon_radius)
        if inside:
            run.spin.turn(yaw)
        else:
            run.spin = FullTurns()
        surfaced = run.surfaced(t, breached and inside)
        filled = sum(thing.basket is not None for thing in self._objects.values())
        if surfaced:
            # Partial points for being partly inside: the judges gave half in 2026
            whole = bool((OCTAGON @ (now @ CORNERS)[:2]).max() < self._octagon_radius)
            run.wholly_surfaced |= whole
            what = "surfaced in the octagon" + ("" if whole else ", partly outside it")
            points = self.game.points["octagon_surface"] / (1 if whole else 2)
            self._give("surface", "octagon", points, what, t, "octagon")
            self._face(run, t, now, filled, abs(rate) < SLOW)
        else:
            run.facing.clear()
        for name, thing in self._objects.items():
            if thing.surfaced(t, surfaced and thing.held and thing.lifted):
                what = f"surfaced with {name}"
                self._give(f"surface {name}", "octagon", "octagon_with_object", what, t)
        if run.spun(t, inside and abs(rate) < SLOW) and filled and (turns := run.spin.count):
            if abs(turns - filled) <= 1:
                points = "basket_turns" if turns == filled else "basket_turns_close"
                what = f"{turns} turns for {filled} objects in the baskets"
                self._give("turns", "octagon", points, what, t)
        return inside

    def _face(self, run: Run, t: float, now: np.ndarray, filled: int, steady: bool) -> None:
        """Surfaced and facing a picture: the one for the objects in the baskets, the role's other
        one, or any."""
        images = self.game.roles[run.taken].images
        wanted = images[min(filled, 2) - 1] if filled else None
        heading = math.atan2(now[1, 0], now[0, 0])
        for name, (role, art, place) in self._pictures.items():
            x, y = place - now[:2, 3]
            off = math.remainder(math.atan2(y, x) - heading, math.tau)
            facing = run.facing.setdefault(name, Lasting(1.5))
            if facing(t, steady and abs(off) < math.pi / 8):
                kind = "correct" if art == wanted else "role" if role == run.taken else "any"
                what = f"surfaced facing the {art} with {filled} objects in the baskets"
                self._give("image", "octagon", f"octagon_image_{kind}", what, t, name)

    def _object_rests(self, name: str, t: float, thing: Object, position: np.ndarray) -> None:
        baskets = self.game.props["table"]["baskets"]
        half = np.array(baskets["size"]) / 2
        top = object_height(self.game, name) / 2
        thing.basket = None
        for role in self.game.roles:
            x, y, z = self._over(f"basket_{role}", position)
            if abs(x) < half[0] and abs(y) < half[1] and -baskets["depth"] < z < top:
                thing.basket = role
                correct = self.game.role_of[name] == role
                what = f"{name} in {role}'s basket" + ("" if correct else ": the wrong one")
                points = "basket_correct" if correct else "basket_any"
                self._give(f"basket {name}", "octagon", points, what, t, f"basket_{role}")

    # What it runs into

    def _feel(self, run: Run, t: float, pose: np.ndarray) -> None:
        if t < run.felt + FEEL:
            return
        run.felt = t
        for name in self._contacts(pose):
            touch = run.touching.setdefault(name, Touch(t, t))
            touch.last = t
            if not touch.holds and t - touch.since >= HELD:
                touch.holds = True
                self._note(t, f"HELD by {name} for {HELD:.0f} s now", name, loud=True)
        for name in [n for n, touch in run.touching.items() if t - touch.last > LET_GO]:
            self._let_go(run, name)

    def _let_go(self, run: Run, name: str) -> None:
        touch = run.touching.pop(name)
        lasted = round(touch.last - touch.since + FEEL, 1)
        run.touched[name] = round(run.touched.get(name, 0.0) + lasted, 1)
        what = f"touched {name} for {lasted:.1f} s"
        if touch.holds:
            run.held[name] = max(lasted, run.held.get(name, 0.0))
            what = f"was HELD by {name} for {lasted:.0f} s"
        self._note(touch.last, what, name, loud=touch.holds)

    # Keeping score

    def _give(
        self,
        key: str,
        task: str,
        points: str | float,
        what: str,
        t: float,
        prop: str | None = None,
    ) -> None:
        """When something is done again the higher value stands (4.2.1)."""
        value = self.game.points[points] if isinstance(points, str) else points
        had = self.run.awards[key].points if key in self.run.awards else 0.0
        if value <= had:
            return
        elapsed = t - self.run.start
        self.run.awards[key] = Award(task, what, round(value, 1), round(elapsed, 2))
        self.events.append(Event(elapsed, what, value - had, prop))
        self._score_pinger(self.run, task, t)

    def _score_pinger(self, run: Run, task: str, t: float) -> None:
        """The task whose pinger was on first has to score first; then the pinger is switched to the
        other one."""
        scored = {"torpedoes": "torpedo_board", "octagon": "octagon"}.get(task)
        if run.pinger_first is None or scored is None:
            return
        what = f"random pinger: the {scored}"
        if "random_pinger_first" in run.awards:
            if scored != run.pinger_first:
                self._give("random_pinger_second", "pinger", "random_pinger_second", what, t)
        elif scored == run.pinger_first:
            self._give("random_pinger_first", "pinger", "random_pinger_first", what, t)
            self.pinger = "octagon" if scored == "torpedo_board" else "torpedo_board"
        else:
            other = f"the {scored} scored before the {run.pinger_first}, whose pinger was on"
            run.pinger_first = None
            self._note(t, f"{other}: no points for a random one")

    def _note(self, t: float, text: str, prop: str | None = None, loud: bool = False) -> None:
        self.events.append(Event(t - self.run.start, text, 0.0, prop, loud))

    def _running(self) -> Run | None:
        return self.run if self.run and self.run.end is None else None

    def _begin(self, t: float) -> None:
        # What was fired, dropped or moved before stays where it is: the simulator cannot reload
        self._torpedoes = [Torpedo(torpedo.aboard) for torpedo in self._torpedoes]
        self._markers = [Marker(marker.aboard) for marker in self._markers]
        self._objects = {name: Object(o.still, o.height) for name, o in self._objects.items()}
        first = None
        if self.truth.random_pinger:  # else the one last asked for stays on
            first = self.pinger = self.truth.pinger
        self.run = Run(t, self._torpedoes, self._markers, first)
        self.runs += 1
        self._before = None
        if self.gate_passed:
            self.run.taken = self.role
            self.run.left_lane = self.truth.gate[1]["left"] == self.role

    def _finish(self, t: float, why: str) -> None:
        run = self.run
        for name in list(run.touching):
            self._let_go(run, name)
        if run.mission_over is not None:
            t, why = run.mission_over  # whatever happened while the last marker fell
        left = self.game.limits["run_time"] - (t - run.start)
        released = any(m.crate for m in run.markers) or any(o.opening for o in run.torpedoes)
        if any(row in run.awards for row in self._rows) and released and run.wholly_surfaced:
            what = f"{int(left // 60)}:{int(left % 60):02d} left"
            self._give("time", "time", self.game.points["minute_left"] * left / 60, what, t)
        run.end, run.ended = t, why

    def _off(self, t: float, where: np.ndarray, place: np.ndarray) -> float:
        """How far something is from its `place` in base_link [m]; nothing while nobody knows where
        the vehicle is."""
        then, vehicle = self._vehicle or (-math.inf, None)
        if abs(t - then) > 0.1:
            return 0.0
        return float(np.linalg.norm(where - vehicle[:3, :3] @ place - vehicle[:3, 3]))

    def _over(self, name: str, position: np.ndarray) -> np.ndarray:
        """x, y, z in the prop's frame."""
        return (self._inverse[name] @ np.append(position, 1.0))[:3]

    @property
    def state(self) -> str:
        if self.run is None:
            return "waiting"
        return "running" if self.run.end is None else "over"

    def report(self) -> dict:
        """What sim/score and score.json hold."""
        run, elapsed = self.run, 0.0
        if run and run.end is not None:
            elapsed = run.end - run.start
        elif run and self._vehicle:
            elapsed = max(0.0, self._vehicle[0] - run.start)
        awards = sorted(run.awards.values(), key=lambda award: award.time) if run else []
        tasks: dict[str, float] = {}
        for award in awards:
            tasks[award.task] = round(tasks.get(award.task, 0.0) + award.points, 1)
        return {
            "run": self.runs,
            "state": self.state,
            "ended": run.ended if run else "",
            "score": round(sum(tasks.values()), 1),
            "time": round(elapsed, 1),
            "tasks": tasks,
            "awards": [asdict(award) for award in awards],
            "touched": run.touched if run else {},
            "held": run.held if run else {},
            "role": (run and run.taken) or self.role,
            "course": self.truth.course,
            "seed": self.truth.seed,
            "coin_flip": self.truth.coin_flip,
            "pinger": self.pinger,
            "conditions": self.truth.conditions,
            "start": self.truth.start,
            "errors": asdict(self.truth.errors),
        }


def _section(corners: np.ndarray) -> np.ndarray | None:
    """Where the hull's edges go through the plane x = 0: rows of y, z."""
    a, b = corners[:3, EDGES[0]], corners[:3, EDGES[1]]
    through = (a[0] < 0) != (b[0] < 0)
    if not through.any():
        return None
    a, b = a[:, through], b[:, through]
    return (a + (b - a) * a[0] / (a[0] - b[0]))[1:].T


def _turned(before: np.ndarray, now: np.ndarray) -> np.ndarray:
    """Roll, pitch and yaw from one attitude to the next [rad]: by where up is in the body, and
    where the nose points. About its own axes a vehicle that yaws but is not level rolls as well."""

    def swept(a: tuple[float, float], b: tuple[float, float]) -> float:
        # Next to nothing of a direction in this plane says nothing about the turn in it
        if min(math.hypot(*a), math.hypot(*b)) < 0.5:
            return 0.0
        return math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])

    (up, nose), (up_now, nose_now) = ((pose[2, :3], pose[:2, 0]) for pose in (before, now))
    roll = swept((up[2], up[1]), (up_now[2], up_now[1]))
    pitch = swept((up[2], -up[0]), (up_now[2], -up_now[0]))
    return np.array([roll, pitch, swept(nose, nose_now)])


def _side(distance: float, positive: str = "left", negative: str = "right") -> str:
    """6 cm left"""
    return f"{abs(distance) * 100:.0f} cm {positive if distance > 0 else negative}"


def _beside(miss: np.ndarray) -> str:
    """6 cm left and 2 cm below"""
    return f"{_side(miss[0])} and {_side(miss[1], 'above', 'below')}"
