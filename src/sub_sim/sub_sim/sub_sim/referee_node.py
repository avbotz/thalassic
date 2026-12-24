"""sim_referee: scores each run from the simulator's ground truth and says what for (referee.py).

It also notes how wrong the vehicle was at each of those moments, about itself and about the prop.
Estimates never score, but they say why a torpedo missed.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Bool, String

from sub_control_interfaces.msg import PoseReset
from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_mission_interfaces.msg import MissionStatus
from sub_sim.contacts import Contacts
from sub_sim.referee import Event, Referee
from sub_sim.ros import LATCHED, seconds, spin, transform
from sub_sim.truth import FLIP, PINGER_TASKS, Truth, at, vehicle_pose
from sub_vision_interfaces.msg import Prop, PropArray

LAUNCH_AXIS = at(0.0, 0.0, yaw=-math.pi / 2)  # a torpedo's mesh points along -y
# [s] without mission/status: the mission died and nothing brought it back. One that hangs is only replaced after 10 s
SILENCE = 30.0
ENDS = {MissionStatus.SUCCEEDED: "mission finished", MissionStatus.FAILED: "mission failed"}
RESET_MARGIN = 0.1  # [s] the odometry around a pose reset means nothing
# [s], on the wall: whoever waits for score.json sees by its clock that the simulator still runs
SAVE_PERIOD = 2.0


class Estimates:
    """What the vehicle believed: where it was, and where props were from there."""

    def __init__(self):
        self.props: dict[str, Prop] = {}  # the last message's
        self._odom: Transform | None = None  # its place in the pool frame
        self._reset_at = -math.inf
        self._truth: deque[tuple[float, Transform]] = deque(maxlen=100)  # 2 s
        self._estimate: tuple[float, Transform] | None = None

    def reset(self, t: float, origin: Transform | None) -> None:
        """odom was zeroed: during a run at `origin` in the old one, and at a new one's start (None)
        where the vehicle was."""
        self._odom = None if origin is None or self._odom is None else self._odom @ origin
        self._reset_at, self._estimate, self.props = t, None, {}

    def truth(self, t: float, pose: Transform) -> None:
        self._truth.append((t, level(pose)))

    def estimate(self, t: float, pose: Transform) -> None:
        if t < self._reset_at + RESET_MARGIN:
            return
        self._estimate = t, level(pose)
        # Right after a run's zero the estimate is as good as it gets: that says where odom is
        if self._odom is None and (true := self._true()) is not None:
            x, y, _ = true.xyz
            here = at(x, y, 0.0, true.rpy[2])
            x, y, _ = self._estimate[1].xyz
            self._odom = here @ at(x, y, 0.0, self._estimate[1].rpy[2]).inverse()

    def _true(self) -> Transform | None:
        """The vehicle when it was last estimated."""
        when = self._estimate[0]
        t, pose = min(self._truth, key=lambda s: abs(s[0] - when), default=(math.inf, None))
        return pose if abs(t - when) < 0.05 else None

    def errors(self, prop: str | None, place: Transform | None) -> dict:
        """[m] ahead, left and up of the truth, and [deg]: the vehicle's own position and heading,
        and where it had the prop from itself."""
        if self._odom is None or self._estimate is None or (true := self._true()) is None:
            return {}
        own = self._estimate[1]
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
    """Keeps time by the stamps of the ground truth, which saves it from following /clock."""

    def __init__(self):
        super().__init__("sim_referee")
        truth = Truth.load(self.declare_parameter("truth_file", "").value)
        self._vehicle = load_vehicle(self.declare_parameter("robot_name", "marlin_v3").value)
        game = load_game(truth.game)
        role = self.declare_parameter("role", "SURVEY").value  # may change from run to run
        if role not in game.roles:
            raise ValueError(f"role must be one of {', '.join(game.roles)}, not {role!r}")
        # Whether the role was drawn by lot, as a team may ask
        random_role = self.declare_parameter("random_role", False).value
        gate_passed = self.declare_parameter("gate_passed", False).value
        contacts = Contacts(truth, self._vehicle)
        self._referee = Referee(
            truth, game, self._vehicle, role, random_role, gate_passed, contacts
        )
        output = self.declare_parameter("output_dir", "").value  # empty: no score.json
        self._file = Path(output).expanduser() / "score.json" if output else None
        # Which one is on: the team lead may have it switched at any time
        self.declare_parameter("pinger", truth.pinger)
        self.add_on_set_parameters_callback(self._on_parameters)

        self._places = {k: v for k, v in truth.named(game).items() if not k.startswith("object_")}
        self._estimates = Estimates()
        self._now = 0.0
        self._kills: list[bool] = []  # what kill_switch said since the last sample of the vehicle
        self._role = role  # what the next release is flown as
        self._status_at: float | None = None  # while a mission runs
        self._task = ""  # the mission's, until the run ended
        self._events: list[dict] = []  # of this run, with the vehicle's errors
        self._last: dict = {}  # this run's report
        self._earlier: list[dict] = []  # those of the runs before
        self._shown: tuple[int, str, str] | None = None  # the run, state and pinger last published
        self._saved_at = -math.inf

        self._score_pub = self.create_publisher(String, "sim/score", LATCHED)
        self._pinger_pub = self.create_publisher(String, "sim/pinger", LATCHED)
        self._pinger = ""
        self._publish_pinger()
        self.create_subscription(Odometry, "sim/odometry", self._on_vehicle, 100)
        for i in range(2):
            self.create_subscription(
                Odometry,
                f"sim/torpedo_{i}/odometry",
                lambda msg, i=i: self._on_torpedo(i, msg),
                200,
            )
            self.create_subscription(
                Odometry,
                f"sim/dropper_ball_{i}/odometry",
                lambda msg, i=i: self._referee.marker(i, *_position(msg)),
                100,
            )
        for prop in truth.of("object"):
            self.create_subscription(
                Odometry,
                f"/sim/objects/{prop.name}/odometry",
                lambda msg, name=prop.name: self._referee.object(name, *_position(msg)),
                20,
            )
        self.create_subscription(Bool, "kill_switch", self._on_kill, LATCHED)
        self.create_subscription(MissionStatus, "mission/status", self._on_status, LATCHED)
        # Only for Estimates
        self.create_subscription(PoseReset, "control/pose_reset", self._on_pose_reset, LATCHED)
        self.create_subscription(
            Odometry,
            "odometry/filtered",
            lambda msg: self._estimates.estimate(
                seconds(msg.header.stamp), transform(msg.pose.pose)
            ),
            10,
        )
        self.create_subscription(PropArray, "vision/props", self._on_props, 10)

    def _on_parameters(self, parameters: list[Parameter]) -> SetParametersResult:
        choices = {"pinger": ("off", *PINGER_TASKS), "role": tuple(self._referee.game.roles)}
        told = {p.name: p.value for p in parameters if p.name in choices}
        for name, value in told.items():
            if value not in choices[name]:
                reason = f"{name} must be one of {', '.join(choices[name])}, not {value!r}"
                return SetParametersResult(successful=False, reason=reason)
        if "pinger" in told:
            self._referee.switch_pinger(self._now, told["pinger"])
        if "role" in told:
            self._referee.role = self._role = told["role"]
        return SetParametersResult(successful=True)

    def _publish_pinger(self) -> None:
        if self._referee.pinger != self._pinger:
            self._pinger = self._referee.pinger
            self._pinger_pub.publish(String(data=self._pinger))
            self.set_parameters([Parameter("pinger", value=self._pinger)])

    def _on_pose_reset(self, msg: PoseReset) -> None:
        origin = None if msg.new_run else at(msg.x, msg.y, 0.0, msg.yaw)
        self._estimates.reset(seconds(msg.header.stamp), origin)

    def _on_vehicle(self, msg: Odometry) -> None:
        self._now = seconds(msg.header.stamp)
        for killed in self._kills:
            if not killed:
                self._referee.role = self._role
            self._referee.kill_switch(self._now, killed)
            self._report()
        self._kills.clear()
        pose = vehicle_pose(self._vehicle, transform(msg.pose.pose))
        self._estimates.truth(self._now, pose)
        self._referee.vehicle(self._now, pose)
        if self._status_at is not None and self._now - self._status_at > SILENCE:
            self._status_at = None
            self._referee.mission_over(self._now, "the mission fell silent")
        self._report()

    def _on_torpedo(self, i: int, msg: Odometry) -> None:
        pose = Transform(FLIP @ (transform(msg.pose.pose) @ LAUNCH_AXIS).M @ FLIP)
        self._referee.torpedo(i, seconds(msg.header.stamp), pose)

    def _on_kill(self, msg: Bool) -> None:
        """Counts with the vehicle's next sample, whose time it gets: a release may come before the
        first."""
        self._kills.append(msg.data)
        self._status_at = None  # the mission of the run that ends says nothing about the next

    def _on_status(self, msg: MissionStatus) -> None:
        """One that was stopped, but not by a kill, may be started again: until then it is silent."""
        if self._referee.state == "running":
            self._task = msg.task
        if msg.state == MissionStatus.RUNNING:
            self._status_at = self._now
        elif msg.state == MissionStatus.WAITING and msg.role in self._referee.game.roles:
            self._role = msg.role  # run_config may have changed it since the launch
        elif msg.state in ENDS and self._status_at is not None:
            self._status_at = None
            self._referee.mission_over(self._now, ENDS[msg.state])

    def _on_props(self, msg: PropArray) -> None:
        self._estimates.props = {prop.name: prop for prop in msg.props}

    def _report(self) -> None:
        """Logs what happened, and keeps sim/score and score.json up to date."""
        events, self._referee.events = self._referee.events, []
        shown = self._referee.runs, self._referee.state, self._referee.pinger
        changed = bool(events) or shown != self._shown
        if not changed and not (self._file and time.monotonic() - self._saved_at > SAVE_PERIOD):
            return
        if self._shown and shown[0] > self._shown[0] > 0:
            self._earlier.append(self._last)
            self._events, self._task = [], ""
        self._shown = shown
        self._events += [self._explain(event) for event in events]
        self._last = {**self._referee.report(), "events": self._events}
        if self._last["ended"] and self._task:  # surfacing after the last one is meant
            self._last["ended"] += f" during {self._task}"
        if changed:
            self._publish_pinger()
            self._score_pub.publish(String(data=json.dumps(self._last)))
            if self._last["state"] == "over":
                self.get_logger().info(table(self._last))
        if self._file:
            self._save()

    def _save(self) -> None:
        """Whole or not at all, for whoever is waiting for it."""
        self._saved_at = time.monotonic()
        self._file.parent.mkdir(parents=True, exist_ok=True)
        new = self._file.with_suffix(".new")
        new.write_text(json.dumps({**self._last, "clock": self._now, "earlier": self._earlier}))
        new.replace(self._file)

    def _explain(self, event: Event) -> dict:
        errors = self._estimates.errors(event.prop, self._places.get(event.prop))
        about = []
        if "position" in errors:
            off = math.hypot(*errors["position"][:2])
            about.append(f"odometry off by {off:.2f} m and {errors['heading']:.1f} deg")
        if "prop" in errors:
            ahead, left, up = errors["prop"]
            about.append(
                f"{event.prop} believed {ahead:+.2f} m ahead, {left:+.2f} m left and {up:+.2f} m up of"
                f" where it is, seen {errors['seen']} times"
            )
        points = f"+{event.points:g} " if event.points else ""
        said = f"{clock(event.time)} {points}{event.text}"
        said += f" ({'; '.join(about)})" if about else ""
        # On two lines: rclpy raises if one line logs at two levels
        if event.loud:
            self.get_logger().warning(said)
        else:
            self.get_logger().info(said)
        found = {"time": round(event.time, 2), "what": event.text, "points": event.points}
        return found | ({"prop": event.prop} if event.prop else {}) | {"off": errors}


def _position(msg: Odometry) -> tuple[float, np.ndarray]:
    """When, and where in the pool frame."""
    p = msg.pose.pose.position
    return seconds(msg.header.stamp), np.array([p.x, -p.y, -p.z])


def clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def table(report: dict) -> str:
    """A finished run for people to read."""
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
