"""Estimates never score, but their errors at each event say why a torpedo missed."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np
from rclpy.node import Node
from std_msgs.msg import Bool, String

from sub_common.node import LATCHED, spin
from sub_control_interfaces.msg import PoseReset
from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_mission_interfaces.msg import MissionStatus
from sub_sim.referee import Event, Referee, clock
from sub_sim.ros import RESET_MARGIN, Sample, listen, seconds, transform
from sub_sim.truth import FLIP, Truth, at, bodies, from_ned
from sub_vision_interfaces.msg import Prop, PropArray

# [s] without mission/status: a mission that hangs is replaced after 10 s
MISSION_TIMEOUT = 30.0
ENDS = {MissionStatus.SUCCEEDED: "mission finished", MissionStatus.FAILED: "mission failed"}
# [s] on the wall, for whoever watches in score.json that the simulator still runs
SAVE_PERIOD = 2.0


class Estimates:
    def __init__(self):
        self.props: dict[str, Prop] = {}
        self._odom: Transform | None = None  # in the pool frame
        self._reset_at = -math.inf
        self._truth: deque[tuple[float, Transform]] = deque(maxlen=100)
        self._estimate: tuple[float, Transform] | None = None

    def reset(self, t: float, origin: Transform | None) -> None:
        """odom was zeroed: at `origin` in it, or, for a new run, at the vehicle."""
        self._odom = None if origin is None or self._odom is None else self._odom @ origin
        self._reset_at, self._estimate, self.props = t, None, {}

    def truth(self, t: float, pose: Transform) -> None:
        self._truth.append((t, pose))

    def estimate(self, t: float, pose: Transform) -> None:
        if t < self._reset_at + RESET_MARGIN:
            return
        self._estimate = t, pose
        # Right after a run's zero the estimate is as good as it gets
        if self._odom is None and (true := self._true_pose_at_estimate()) is not None:
            x, y, _ = true.xyz
            here = at(x, y, 0.0, true.rpy[2])
            x, y, _ = pose.xyz
            self._odom = here @ at(x, y, 0.0, pose.rpy[2]).inverse()

    def _true_pose_at_estimate(self) -> Transform | None:
        when = self._estimate[0]
        t, pose = min(self._truth, key=lambda s: abs(s[0] - when), default=(math.inf, None))
        return level(pose) if abs(t - when) < 0.05 else None

    def errors(self, prop: str | None, place: Transform | None) -> dict:
        """[m] ahead, left, up and [deg]: how far off it has itself, and the prop from itself."""
        if (
            self._odom is None
            or self._estimate is None
            or (true := self._true_pose_at_estimate()) is None
        ):
            return {}
        own = level(self._estimate[1])
        off = true.inverse() @ self._odom @ own
        errors = {
            "position": [round(v, 3) for v in off.xyz],
            "heading": round(math.degrees(off.rpy[2]), 2),
        }
        if prop is None or place is None:
            return errors
        # Which of a role's crates is 1 only a map can tell
        names = (f"{prop[:-1]}1", f"{prop[:-1]}2") if prop.startswith("bin_") else (prop,)
        where = (true.inverse() @ place).xyz
        misses = [
            (np.subtract((own.inverse() @ transform(p.pose.pose)).xyz, where), p.times_seen)
            for p in (self.props[name] for name in names if name in self.props)
        ]
        if misses:
            miss, seen = min(misses, key=lambda m: np.linalg.norm(m[0]))
            errors |= {"prop": [round(float(v), 3) for v in miss], "seen": seen}
        return errors


def level(pose: Transform) -> Transform:
    return at(*pose.xyz, pose.rpy[2])


class SimReferee(Node):
    def __init__(self):
        super().__init__("sim_referee")
        truth = Truth.load(self.declare_parameter("truth_file", "").value)
        role = self.declare_parameter("role", "SURVEY").value
        gate_passed = self.declare_parameter("gate_passed", False).value
        output = self.declare_parameter("output_dir", "").value
        vehicle, game = load_vehicle(), load_game(truth.game)
        if role not in game.roles:
            raise ValueError(f"role must be one of {', '.join(game.roles)}, not {role!r}")
        self._base_link = vehicle.pose("base_link", "base_link_ned").M
        self._referee = Referee(truth, game, vehicle, role, gate_passed)
        self._bodies = bodies(truth)
        self._file = Path(output).expanduser() / "score.json" if output else None

        self._places = {k: v for k, v in truth.named(game).items() if not k.startswith("object_")}
        self._estimates = Estimates()
        self._now = 0.0
        self._killed: bool | None = None
        self._kills: list[bool] = []  # since the vehicle's last sample
        self._role = role  # of the next release
        self._mission_heard_at: float | None = None
        self._task = ""
        self._events: list[dict] = []
        self._last: dict = {}
        self._shown: tuple[int, str] | None = None  # run, state
        self._saved_at = -math.inf

        self._score_pub = self.create_publisher(String, "sim/score", LATCHED)
        self._subscribe(truth)

    def _subscribe(self, truth: Truth) -> None:
        listen(self, "sim/odometry", self._on_vehicle, 100)
        for i in range(2):
            listen(self, f"sim/torpedo_{i}/odometry", partial(self._on_torpedo, i), 200)
            listen(
                self,
                f"sim/dropper_ball_{i}/odometry",
                lambda ball, i=i: self._referee.marker(i, *_position(ball)),
                100,
            )
        for prop in truth.of("object"):
            listen(
                self,
                f"/sim/objects/{prop.name}/odometry",
                lambda thing, name=prop.name: self._referee.object(name, *_position(thing)),
                20,
            )
        self.create_subscription(String, "sim/contacts", self._on_contacts, LATCHED)
        self.create_subscription(Bool, "kill_switch", self._on_kill, LATCHED)
        self.create_subscription(MissionStatus, "mission/status", self._on_status, LATCHED)
        self.create_subscription(PoseReset, "control/pose_reset", self._on_pose_reset, LATCHED)
        listen(self, "odometry/filtered", lambda own: self._estimates.estimate(own.t, own.pose), 10)
        self.create_subscription(PropArray, "vision/props", self._on_props, 10)

    def _on_pose_reset(self, msg: PoseReset) -> None:
        origin = None if msg.new_run else at(msg.x, msg.y, 0.0, msg.yaw)
        self._estimates.reset(seconds(msg.header.stamp), origin)

    def _on_vehicle(self, vehicle: Sample) -> None:
        self._now = vehicle.t
        for killed in self._kills:
            if not killed:
                self._referee.role = self._role
            self._referee.kill_switch(self._now, killed)
            self._report()
        self._kills.clear()
        pose = Transform(FLIP @ vehicle.pose.M @ self._base_link)
        self._estimates.truth(self._now, pose)
        self._referee.vehicle(self._now, pose)
        if (
            self._mission_heard_at is not None
            and self._now - self._mission_heard_at > MISSION_TIMEOUT
        ):
            self._mission_heard_at = None
            self._referee.mission_over(self._now, "the mission fell silent")
        self._report()

    def _on_torpedo(self, i: int, torpedo: Sample) -> None:
        self._referee.torpedo(i, torpedo.t, from_ned(torpedo.pose))

    def _on_contacts(self, msg: String) -> None:
        names = msg.data.splitlines()
        self._referee.touches({self._bodies[name] for name in names if name in self._bodies})

    def _on_kill(self, msg: Bool) -> None:
        """For the time of the vehicle's next sample: a release may precede the first."""
        if msg.data == self._killed:
            return
        self._killed = msg.data
        self._kills.append(msg.data)
        self._mission_heard_at = None

    def _on_status(self, msg: MissionStatus) -> None:
        """One that was stopped may be started again: until then it is silent."""
        if msg.state == MissionStatus.WAITING:
            if msg.role in self._referee.game.roles:
                self._role = msg.role
            return
        if self._referee.state == "running":
            self._task = msg.task
        if msg.state == MissionStatus.RUNNING:
            self._mission_heard_at = self._now
        elif msg.state in ENDS and self._mission_heard_at is not None:
            self._mission_heard_at = None
            self._referee.mission_over(self._now, ENDS[msg.state])

    def _on_props(self, msg: PropArray) -> None:
        self._estimates.props = {prop.name: prop for prop in msg.props}

    def _report(self) -> None:
        events = [*self._referee.events]
        self._referee.events.clear()
        shown = self._referee.runs, self._referee.state
        changed = bool(events) or shown != self._shown
        if not changed and not (self._file and time.monotonic() - self._saved_at > SAVE_PERIOD):
            return
        if self._shown and shown[0] > self._shown[0] > 0:
            self._events, self._task = [], ""
        self._shown = shown
        self._events += [self._explain(event) for event in events]
        self._last = {**self._referee.report(), "events": self._events}
        if self._last["ended"] and self._task:
            self._last["ended"] += f" during {self._task}"
        if changed:
            self._score_pub.publish(String(data=json.dumps(self._last)))
            if self._last["state"] == "over":
                self.get_logger().info(table(self._last))
        if self._file:
            self._save()

    def _save(self) -> None:
        self._saved_at = time.monotonic()
        self._file.parent.mkdir(parents=True, exist_ok=True)
        new = self._file.with_suffix(".new")
        new.write_text(json.dumps({**self._last, "clock": self._now}))
        new.replace(self._file)

    def _explain(self, event: Event) -> dict:
        errors = self._estimates.errors(event.prop, self._places.get(event.prop))
        points = f"+{event.points:g} " if event.points else ""
        said = f"{clock(event.time)} {points}{event.text}"
        if errors:
            said += f" ({_what_was_believed(errors, event.prop)})"
        # rclpy raises if one line logs at two levels.
        if event.loud:
            self.get_logger().warning(said)
        else:
            self.get_logger().info(said)
        found = {"time": round(event.time, 2), "what": event.text, "points": event.points}
        return found | ({"prop": event.prop} if event.prop else {}) | {"off": errors}


def _what_was_believed(errors: dict, prop: str | None) -> str:
    off = math.hypot(*errors["position"][:2])
    about = f"odometry off by {off:.2f} m and {errors['heading']:.1f} deg"
    if "prop" in errors:
        ahead, left, up = errors["prop"]
        about += (
            f"; {prop} believed {ahead:+.2f} m ahead, {left:+.2f} m left and {up:+.2f} m up of"
            f" where it is, seen {errors['seen']} times"
        )
    return about


def _position(thing: Sample) -> tuple[float, np.ndarray]:
    return thing.t, thing.pose.M[:3, 3] * (1.0, -1.0, -1.0)


def table(report: dict) -> str:
    lines = [
        f"run {report['run']}: {report['score']:g} points as {report['role']}, {report['ended']}"
        f" after {clock(report['time'])}"
    ]
    for award in report["awards"]:
        lines.append(f"{clock(award['time']):>6} {award['points']:>7g}  {award['what']}")
    if touched := report["touched"]:
        lines.append("touched " + ", ".join(f"{name} {s:g} s" for name, s in touched.items()))
    for name, longest in report["held"].items():
        lines.append(f"HELD by {name} for {longest:g} s")
    if off := {name: error for name, error in report["errors"].items() if error}:
        lines.append(f"{report['conditions']}: {', '.join(f'{k} {v:g}' for k, v in off.items())}")
    return "\n".join(lines)


def main():
    spin(SimReferee)


if __name__ == "__main__":
    main()
