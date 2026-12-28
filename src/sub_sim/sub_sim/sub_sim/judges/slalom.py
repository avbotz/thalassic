from __future__ import annotations

import math

import numpy as np

from sub_description.game import Game
from sub_sim.judges.hull import Crossing, Passage
from sub_sim.judges.motion import Step
from sub_sim.judges.scoresheet import Scoresheet, side


class Slalom:
    def __init__(self, sheet: Scoresheet, game: Game, to_prop: dict[str, np.ndarray]):
        self._sheet = sheet
        self._size = game.props["slalom"]
        self._to_row = {k: to for k, to in to_prop.items() if k.startswith("slalom_")}
        self._passages = {name: Passage() for name in self._to_row}

    @property
    def scored(self) -> bool:
        return any(row in self._sheet.awards for row in self._to_row)

    def look(self, step: Step, left_lane: bool) -> None:
        for name, to_row in self._to_row.items():
            now = to_row @ step.now
            if crossing := self._passages[name](to_row @ step.before, now):
                self._cross(step.t, name, crossing, now[0, 0] < 0, left_lane)

    def _cross(
        self, t: float, name: str, crossing: Crossing, turned_round: bool, left_lane: bool
    ) -> None:
        y = -crossing.y if turned_round else crossing.y  # left is the vehicle's
        row = name.replace("_", " row ")
        outside = abs(y) - self._size["spacing"]
        if outside >= 0:
            if name not in self._sheet.awards and outside < 1.5:
                what = f"went {side(math.copysign(outside, y))} of {row}'s poles"
                self._sheet.note(t, what, name)
            return
        correct = (y > 0) == left_lane
        what = f"{row}, {side(y)} of the red pole" + ("" if correct else ": the wrong side")
        points = "slalom_correct" if correct else "slalom_any"
        self._sheet.give(t, name, "slalom", points, what, name)
        end = self._size["pole_height"] / 2
        if crossing.lowest < end and crossing.highest > -end:
            what = f"{row}, between the poles' ends"
            self._sheet.give(t, f"{name} depth", "slalom", "slalom_depth", what, name)
