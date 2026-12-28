from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sub_description.game import Game
from sub_sim.judges.hull import Crossing, Passage, section
from sub_sim.judges.motion import QuarterTurns, Step
from sub_sim.judges.scoresheet import Scoresheet, side
from sub_sim.truth import Truth

NEAR = 3.0  # [m] a task's buffer: leaving it ends the attempt (4.2.1)


@dataclass(frozen=True)
class Lane:
    role: str
    left: bool

    @classmethod
    def of(cls, truth: Truth, left: bool) -> Lane:
        return cls(truth.gate[1]["left" if left else "right"], left)


class Style:
    def __init__(self, values: dict[str, float]):
        self._values = values
        self._faced_the_gate = False
        self._axes: tuple[QuarterTurns, ...] | None = None

    def turn(self, step: Step, in_gate: np.ndarray, near: bool) -> None:
        # By eye: turning to the gate after the coin flip is no style
        self._faced_the_gate |= step.submerged and in_gate[0, 0] > math.cos(math.pi / 4)
        if not (self._faced_the_gate and near):
            self._axes = None
            return
        if self._axes is None:
            self._axes = QuarterTurns(), QuarterTurns(), QuarterTurns()
        for axis, by in zip(self._axes, step.turned, strict=True):
            axis.turn(by)

    @property
    def worth(self) -> tuple[float, str]:
        if self._axes is None:
            return 0.0, ""
        roll, pitch, yaw = (axis.count for axis in self._axes)
        most = int(self._values["style_max_turns"])
        tilts = min(roll + pitch, most)
        yaws = min(yaw, most - tilts)
        counts = ((tilts, "roll or pitch"), (yaws, "yaw"))
        what = " and ".join(f"{n} quarter turns of {axis}" for n, axis in counts if n)
        return tilts * self._values["style_roll_pitch"] + yaws * self._values["style_yaw"], what


class Gate:
    def __init__(
        self,
        sheet: Scoresheet,
        game: Game,
        truth: Truth,
        to_gate: np.ndarray,
        role: str,
        lane: Lane | None,
    ):
        self.lane = lane
        self._sheet = sheet
        self._truth = truth
        self._to_gate = to_gate
        self._role = role
        self._half_width = game.props["gate"]["half_width"]
        self._style = Style(game.points)
        self._passage = Passage()
        self._touched = False
        self._been_away = False

    def look(self, step: Step) -> None:
        before, now = self._to_gate @ step.before, self._to_gate @ step.now
        near = self._distance(now) <= NEAR
        self._been_away |= self.lane is not None and not near
        touched = self._touched
        self._feel(now)
        if crossing := self._passage(before, now):
            self._cross(step, crossing, touched)
        self._style.turn(step, now, near)
        self._award_style(step.t)

    def _distance(self, now: np.ndarray) -> float:
        return math.hypot(now[0, 3], max(abs(now[1, 3]) - self._half_width, 0.0))

    def _feel(self, now: np.ndarray) -> None:
        if (points := section(now)) is None:
            self._touched = False
        elif np.abs(points[:, 0]).max() > self._half_width or points[:, 1].max() > -0.01:
            self._touched = True

    def _cross(self, step: Step, crossing: Crossing, touched: bool) -> None:
        way, y, z, *_ = crossing
        outside = abs(y) - self._half_width
        between = outside < 0 and z < 0
        if self.lane:
            if between and way < 0 and self._been_away and step.submerged:
                self._sheet.give(
                    step.t, "home", "home", "return_home", "back through the gate", "gate"
                )
        elif between and way > 0:
            self._pass(step.t, y > 0, touched)
        elif between:
            self._sheet.note(step.t, "went through the gate the wrong way", "gate")
        elif 0.0 < outside < 2.0:
            self._sheet.note(step.t, f"went {side(math.copysign(outside, y))} of the gate", "gate")

    def _pass(self, t: float, left: bool, touched: bool) -> None:
        self.lane = Lane.of(self._truth, left)
        what = f"through the gate's {'left' if left else 'right'} side, {self.lane.role}'s"
        self._sheet.give(t, "gate", "gate", "gate", what, "gate")
        if touched:
            self._sheet.note(t, "touched a leg or the bar on the way through the gate", "gate")
        else:  # by eye: a clean pass is a controlled one
            what = "in control through the gate"
            self._sheet.give(t, "control", "gate", "maintain_control", what)
        if self._truth.coin_flip != "none":
            what = f"coin flip: {self._truth.coin_flip}"
            self._sheet.give(t, "coin", "gate", "coin_flip", what)
        if self.lane.role != self._role:
            self._sheet.note(t, f"took {self.lane.role}'s side, not {self._role}'s", "gate")

    def _award_style(self, t: float) -> None:
        if self.lane:
            points, what = self._style.worth
            self._sheet.give(t, "style", "gate", points, f"style: {what}", "gate")
