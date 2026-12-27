"""Flies the vehicle through a course by hand, with what it carries, in front of a judge: the
referee, or its node by topics. Its world answers: a marker falls onto what is below it, a torpedo goes
through an opening or bounces off.

Everything is in the pool frame: x along the pool, y left, z up from the surface [m], angles in radians.
"""

import math
from collections import deque
from random import Random

import numpy as np

from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.truth import Truth, at, crates_by_name

GAME = load_game()
VEHICLE = load_vehicle("marlin_v3")
TUBES = [VEHICLE.pose(f"torpedo_{i}_link") for i in range(2)]
DROPPERS = [VEHICLE.pose(f"dropper_{i}_link").xyz for i in range(2)]

HULL_FRONT = 0.49  # of base_link, as the frame's mesh has it
TORPEDO_LENGTH = 0.106
TORPEDO_RADIUS = 0.008
AFLOAT = -0.25  # z of base_link: the hull's top is 13 cm out of the water
FLOOR = -2.13  # z of a marker that lies on it
CRUISE = 1.0  # [m/s]
TURN_RATE = 2.5  # [rad/s]
LAUNCH_SPEED = 5.0  # [m/s] a torpedo's to start with
SINKING = 0.6  # [m/s] a marker's


class Pilot:
    """`side` is that of the gate the run goes through, 1 left and -1 right. The samples come every
    `dt`, the vehicle's `late` of them behind its cargo's; a share of them is `lost`, and the cargo
    swings in its place by up to `swing`."""

    def __init__(self, judge, truth: Truth, side=1, dt=0.02, late=0, lost=0.0, swing=0.0):
        self.judge, self.truth, self.side = judge, truth, side
        self.dt, self.late, self.lost, self.swing = dt, late, lost, swing
        self.role = truth.gate[1]["left" if side > 0 else "right"]
        [self.other] = set(GAME.roles) - {self.role}
        self.props = truth.named(GAME)
        self.time = self.released = 0.0
        self.pose = truth.start_frame @ at(0.0, 0.0, AFLOAT)
        # Where each torpedo and marker is by the time, once it has left
        self.shots, self.drops = [], []
        self._chance = Random(1)
        self._delayed = deque()

    # Time

    def tick(self, pose: Transform) -> None:
        self.time += self.dt
        self.pose = pose
        self._delayed.append((self.time, pose))
        if len(self._delayed) > self.late:
            sample = self._delayed.popleft()
            if self._chance.random() >= self.lost:
                self.judge.vehicle(*sample)
        self._tell_of_the_cargo(pose)

    def _tell_of_the_cargo(self, pose: Transform) -> None:
        hanging = pose.M.copy()
        swung = 0.0, self.swing * math.sin(9.0 * self.time), self.swing * math.cos(9.0 * self.time)
        hanging[:3, 3] += hanging[:3, :3] @ swung
        for i in range(2):
            for t in (self.time - self.dt / 2, self.time):  # twice as often as the vehicle's
                gone = i < len(self.shots)
                if self._chance.random() >= self.lost:
                    aboard = Transform(hanging @ TUBES[i].M)
                    self.judge.torpedo(i, t, self.shots[i](t) if gone else aboard)
            gone = i < len(self.drops)
            aboard = hanging[:3, :3] @ DROPPERS[i] + hanging[:3, 3]
            place = np.array(self.drops[i](self.time)) if gone else aboard
            self.judge.marker(i, self.time, place)

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / self.dt)):
            self.tick(self.pose)

    def go(self, *poses: Transform, speed=CRUISE) -> None:
        for target in poses:
            start, way = self.pose, np.subtract(target.xyz, self.pose.xyz)
            turn = math.remainder(target.rpy[2] - start.rpy[2], math.tau)
            seconds = max(np.linalg.norm(way) / speed, abs(turn) / TURN_RATE, self.dt)
            for share in np.linspace(0.0, 1.0, math.ceil(seconds / self.dt) + 1)[1:]:
                self.tick(at(*(start.xyz + share * way), start.rpy[2] + share * turn))

    def jump(self, pose: Transform) -> None:
        """Somewhere else two seconds later, past nothing that scores."""
        self.wait(5 * self.dt)  # until it has been seen where it is
        self.time += 2.0
        self._delayed.clear()
        self.tick(pose)

    def release(self) -> None:
        self.judge.kill_switch(self.time, False)
        self.released = self.time
        self.wait(0.2)

    # What scores

    def through(self, prop: str, y: float, z=0.0, back=False) -> None:
        """Across a prop, `y` to the left of its middle; `back` against its way."""
        way = -1 if back else 1
        heading = math.pi if back else 0.0
        self.jump(self.props[prop] @ at(-1.2 * way, y, z, heading))
        self.go(self.props[prop] @ at(1.2 * way, y, z, heading))

    def pass_gate(self) -> None:
        self.through("gate", 0.74 * self.side, -1.0)

    def spin(self, roll=0.0, pitch=0.0, yaw=0.0) -> None:
        """Degrees about one of the body's axes, starting level."""
        start, angles = self.pose, np.radians((roll, pitch, yaw))
        steps = math.ceil(np.abs(angles).max() / TURN_RATE / self.dt)
        for share in np.linspace(0.0, 1.0, steps + 1)[1:]:
            self.tick(start @ Transform.from_xyz_rpy((0.0, 0.0, 0.0), tuple(share * angles)))

    def near_gate(self, away=2.0) -> None:
        """Behind the gate, for another attempt at style."""
        self.jump(self.props["gate"] @ at(4.0, 0.0, -1.0))
        self.jump(self.props["gate"] @ at(away, 0.0, -1.0))

    def drop(self, crate: str, x=0.0, y=0.0, on: float | None = None) -> None:
        """The next marker, over x, y from the middle of a crate. It comes to rest in the crate or on
        the floor, or `on` something so far above the rim."""
        dropper = DROPPERS[len(self.drops)]
        self.jump(self.props[crate] @ at(x - dropper[0], y - dropper[1], 0.3 - dropper[2]))
        self.wait(0.2)
        left_x, left_y, left_z = (self.pose @ at(*dropper)).xyz
        rest = self._below(left_x, left_y) if on is None else self.props[crate].xyz[2] + on
        released = self.time
        self.drops.append(lambda t: (left_x, left_y, max(left_z - SINKING * (t - released), rest)))
        self.wait((left_z - rest) / SINKING + 1.3)

    def _below(self, x: float, y: float) -> float:
        half = GAME.props["bins"]["opening"] / 2
        for name, crate in crates_by_name(GAME).items():
            ahead, left, _ = (self.props[name].inverse() @ at(x, y)).xyz
            if max(abs(ahead), abs(left)) < half:
                return self.props[name].xyz[2] - crate.rim + crate.picture + 0.02
        return FLOOR

    def fire(self, y: float, z: float, nose=0.5, reach=1.7, sticks=False) -> None:
        """The next torpedo, square to the board at y, z of its sheet, with the hull's front `nose` [m]
        away. Drag stops it after `reach`."""
        board, i = self.props["torpedo_board"], len(self.shots)
        tube = TUBES[i].xyz
        self.jump(board @ at(-nose - HULL_FRONT, y - tube[1], z - tube[2]))
        self.wait(0.2)
        tail, fired = -nose - HULL_FRONT + tube[0], self.time
        solid = self._is_solid(y, z)

        def flight(t: float) -> Transform:
            x = tail + reach * (1.0 - math.exp(-LAUNCH_SPEED * (t - fired) / reach))
            beyond = x + TORPEDO_LENGTH
            if solid and beyond > 0.0:
                x -= beyond if sticks else beyond + min(0.3 * beyond, 0.05)
            return board @ at(x, y, z)

        self.shots.append(flight)
        self.wait(4.3)

    def _is_solid(self, y: float, z: float) -> bool:
        half = GAME.props["torpedo_board"]["size"] / 2
        in_an_opening = any(
            math.dist((y, z), o.at) < o.diameter / 2 - TORPEDO_RADIUS
            for o in GAME.openings(self.truth.layout)
        )
        return not in_an_opening and max(abs(y), abs(z)) < half + TORPEDO_RADIUS

    def opening(self, role: str, size: str) -> tuple[float, float]:
        return next(
            o.at for o in GAME.openings(self.truth.layout) if (o.role, o.size) == (role, size)
        )

    def surface(self, facing: float, x=0.0, y=0.0, seconds=2.7) -> None:
        """In the octagon, `facing` so many degrees from its x, and down again."""
        yaw = math.radians(facing)
        up, down = (self.props["octagon"] @ at(x, y, z, yaw) for z in (AFLOAT, -1.0))
        self.jump(down)
        self.go(up)
        self.wait(seconds)
        self.go(down)

    def look_at(self, art: str) -> None:
        self.surface(90.0 * GAME.props["octagon"]["pictures"].index(art) + 10.0)

    def go_home(self) -> None:
        self.jump(self.props["gate"] @ at(3.6, 0.0, -1.0, math.pi))
        self.through("gate", 0.7, -1.0, back=True)
