"""By the 2026 handbook's sections (3.2.1), and rules of thumb for what a judge does "by eye". Poses
are in the pool frame (truth.py).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum, auto

import numpy as np

from sub_description.game import Game
from sub_description.vehicle import Transform, Vehicle
from sub_sim.judges.bins import Bins
from sub_sim.judges.contacts import Contacts
from sub_sim.judges.gate import Gate, Lane
from sub_sim.judges.hull import CORNERS
from sub_sim.judges.motion import Lasting, Step, Still
from sub_sim.judges.octagon import Octagon
from sub_sim.judges.scoresheet import Event, Scoresheet
from sub_sim.judges.slalom import Slalom
from sub_sim.judges.torpedoes import Torpedoes
from sub_sim.truth import Truth

START_ZONE = 2.0  # [m] around the release, by eye: the vehicle has to submerge in it (3.2.1)
MAX_BOB_DEPTH = 0.2  # [m] of the vehicle's top under water that is no dive yet
ABOARD_RADIUS = 0.2  # [m]
SETTLE_TIME = 5.0  # [s]

# No thruster makes it this fast, but the physics may, of bodies pushed into each other
IMPOSSIBLE_SPEED = 2.5  # [m/s]
IMPOSSIBLE_TURN_RATE = 3.5  # [rad/s]
BLEW_UP = "the simulation blew up"


class Depth(Enum):
    RELEASED = auto()
    AFLOAT = auto()
    DIVED = auto()


class Dive:
    """Down in the start zone, and up in the octagon alone (3.2.1)."""

    def __init__(self):
        self._depth = Depth.RELEASED
        self._released_at: np.ndarray | None = None
        self._away = False
        self._breach = Lasting(0.2)

    def look(self, position: np.ndarray, top: float) -> None:
        if self._released_at is None:
            self._released_at = position[:2]
        self._away = np.hypot(*(position[:2] - self._released_at)) > START_ZONE
        if self._depth is Depth.RELEASED and top > 0:
            self._depth = Depth.AFLOAT
        if (top < 0 and self._away) or (self._depth is Depth.AFLOAT and top < -MAX_BOB_DEPTH):
            self._depth = Depth.DIVED

    def broken_off(self, t: float, top: float, in_the_octagon: bool) -> str | None:
        dived = self._depth is Depth.DIVED
        if not self._breach(t, top > 0 and not in_the_octagon and (dived or self._away)):
            return None
        return "surfaced outside the octagon" if dived else "left the start afloat"


@dataclass
class Run:
    released: float
    sheet: Scoresheet
    contacts: Contacts
    gate: Gate
    slalom: Slalom
    bins: Bins
    torpedoes: Torpedoes | None
    octagon: Octagon | None
    dive: Dive = field(default_factory=Dive)
    last: tuple[float, np.ndarray] | None = None
    mission_over: tuple[float, str] | None = None
    end: float | None = None
    ended: str = ""

    @property
    def earns_time(self) -> bool:
        if self.octagon is None or not self.octagon.wholly_surfaced:
            return False
        return self.slalom.scored and (self.bins.scored or self.torpedoes.scored)


class Referee:
    """Any kill ends a run, and the next release starts another. Who feeds it clears `events`."""

    def __init__(
        self,
        truth: Truth,
        game: Game,
        vehicle: Vehicle,
        role: str,
        gate_passed: bool = False,
    ):
        self.truth = truth
        self.game = game
        self.role = role
        self.gate_passed = gate_passed
        self.run: Run | None = None
        self.runs = 0
        self.events: list[Event] = []

        self._to_prop = {name: pose.inverse().M for name, pose in truth.named(game).items()}
        self._tubes = [vehicle.pose(f"torpedo_{i}_link").M for i in range(2)]
        self._droppers = [np.array(vehicle.pose(f"dropper_{i}_link").xyz) for i in range(2)]
        self._grasp = np.array(vehicle.pose("grasp_link").xyz)

        self._killed: bool | None = None
        self._touching: set[str] = set()
        self._vehicle: tuple[float, np.ndarray] | None = None
        self._gone: set[str] = set()
        objects = [name for role in game.roles.values() for name in role.objects]
        self._still = {name: Still() for name in objects}
        self._table_heights: dict[str, float] = {}  # [m]

    def kill_switch(self, t: float, killed: bool) -> None:
        was, self._killed = self._killed, killed
        if killed and self.state == "running":
            self._finish(t, "killed")
        elif not killed and was is not False:
            self._begin(t)

    def mission_over(self, t: float, how: str = "mission finished") -> None:
        """With nothing left to do, the team lead ends the run."""
        if self.state == "running" and self.run.mission_over is None:
            self.run.mission_over = t, how

    def touches(self, names: set[str]) -> None:
        self._touching = names
        if self.run:
            self.run.contacts.change(names)

    def vehicle(self, t: float, pose: Transform) -> None:
        self._vehicle = t, pose.M
        if self.state != "running":
            return
        run, run_time = self.run, self.game.limits["run_time"]
        if t - run.released >= run_time:
            self._finish(run.released + run_time, "out of time")
        elif run.mission_over is not None and t - run.mission_over[0] >= SETTLE_TIME:
            self._finish(*run.mission_over)
        else:
            self._judge(run, t, pose.M)

    def torpedo(self, i: int, t: float, pose: Transform) -> None:
        """`pose` is its tail's, x ahead."""
        fired = self._has_just_left(f"torpedo_{i}", t, pose.M[:3, 3], self._tubes[i][:3, 3])
        run = self._scoring
        if run is None or run.torpedoes is None:
            return
        if fired:
            run.torpedoes.launch(i, t, self._vehicle[1])
        run.torpedoes.follow(i, t, pose.M, run.gate.lane.role)

    def marker(self, i: int, t: float, position: np.ndarray) -> None:
        dropped = self._has_just_left(f"marker_{i}", t, position, self._droppers[i])
        run = self._scoring
        if run is None:
            return
        if dropped:
            run.bins.let_go(i, t, position)
        run.bins.follow(i, t, position, run.gate.lane.role)

    def object(self, name: str, t: float, position: np.ndarray) -> None:
        still = self._still[name](t, position)
        if still:
            self._table_heights.setdefault(name, position[2])
        if (run := self._scoring) and name in self._table_heights:
            from_grasp = self._from_place(t, position, self._grasp)
            height = self._table_heights[name]
            run.octagon.move_object(name, t, position, still, height, from_grasp)

    @property
    def state(self) -> str:
        if self.run is None:
            return "waiting"
        return "running" if self.run.end is None else "over"

    @property
    def _scoring(self) -> Run | None:
        return self.run if self.state == "running" and self.run.gate.lane else None

    def _begin(self, t: float) -> None:
        truth, game, to_prop = self.truth, self.game, self._to_prop
        pinger_first = truth.pinger if truth.random_pinger else None
        sheet = Scoresheet(t, game.points, self.events, pinger_first)
        lane = None
        if self.gate_passed:
            lane = Lane.of(truth, left=truth.gate[1]["left"] == self.role)
        torpedoes = octagon = None
        if "octagon" in to_prop:
            to_board = to_prop["torpedo_board"]
            torpedoes = Torpedoes(sheet, game, truth.layout, to_board, self._tubes)
            octagon = Octagon(sheet, game, to_prop)
        self.run = Run(
            released=t,
            sheet=sheet,
            contacts=Contacts(sheet, self._touching),
            gate=Gate(sheet, game, truth, to_prop["gate"], self.role, lane),
            slalom=Slalom(sheet, game, to_prop),
            bins=Bins(sheet, game, to_prop),
            torpedoes=torpedoes,
            octagon=octagon,
        )
        self.runs += 1

    def _judge(self, run: Run, t: float, pose: np.ndarray) -> None:
        run.contacts.look(t)
        top = (pose @ CORNERS)[2].max()
        run.dive.look(pose[:3, 3], top)
        last, run.last = run.last, (t, pose)
        if last is None or not 0 < t - last[0] < 1.0:
            return
        step = Step(t, t - last[0], before=last[1], now=pose, top=top)
        if step.speed >= IMPOSSIBLE_SPEED or step.turn_rate >= IMPOSSIBLE_TURN_RATE:
            what = f"no vehicle does {step.speed:.1f} m/s and {step.turn_rate:.1f} rad/s"
            run.sheet.note(t, f"{BLEW_UP}: {what}", loud=True)
            self._finish(t, BLEW_UP)
            return
        run.gate.look(step)
        if lane := run.gate.lane:
            run.slalom.look(step, lane.left)
            if run.octagon:
                run.octagon.look(step, lane.role)
        in_the_octagon = run.octagon is not None and run.octagon.inside
        if how := run.dive.broken_off(t, top, in_the_octagon):
            self._finish(t, how)

    def _finish(self, t: float, how: str) -> None:
        run = self.run
        run.contacts.end()
        if run.mission_over is not None:
            t, how = run.mission_over
        if run.earns_time:
            left = self.game.limits["run_time"] - (t - run.released)
            points = self.game.points["minute_left"] * left / 60
            run.sheet.give(t, "time", "time", points, f"{clock(left)} left")
        run.end, run.ended = t, how

    def _has_just_left(self, name: str, t: float, position: np.ndarray, place: np.ndarray) -> bool:
        """True once, for something whose `place` is in base_link."""
        if name in self._gone or self._from_place(t, position, place) < ABOARD_RADIUS:
            return False
        self._gone.add(name)
        return True

    def _from_place(self, t: float, position: np.ndarray, place: np.ndarray) -> float:
        """[m] 0 while nobody knows where the vehicle is."""
        then, vehicle = self._vehicle or (-math.inf, None)
        if abs(t - then) > 0.1:
            return 0.0
        return float(np.linalg.norm(position - vehicle[:3, :3] @ place - vehicle[:3, 3]))

    def report(self) -> dict:
        run, elapsed = self.run, 0.0
        if run and run.end is not None:
            elapsed = run.end - run.released
        elif run and self._vehicle:
            elapsed = max(0.0, self._vehicle[0] - run.released)
        awards = sorted(run.sheet.awards.values(), key=lambda award: award.time) if run else []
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
            "touched": run.contacts.touched if run else {},
            "held": run.contacts.held if run else {},
            "role": run.gate.lane.role if run and run.gate.lane else self.role,
            "course": self.truth.course,
            "seed": self.truth.seed,
            "coin_flip": self.truth.coin_flip,
            "pinger": self.truth.pinger,
            "conditions": self.truth.conditions,
            "start": self.truth.start,
            "errors": asdict(self.truth.errors),
        }


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"
