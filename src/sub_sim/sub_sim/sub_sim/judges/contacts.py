from __future__ import annotations

import math
from dataclasses import dataclass

from sub_sim.judges.scoresheet import Scoresheet

LOOK_PERIOD = 0.1  # [s]
RELEASE_TIME = 1.0  # [s]
ENTANGLED_TIME = 10.0  # [s] after which the handbook has an entangled vehicle's run end


@dataclass
class Touch:
    since: float
    last: float
    holds: bool = False


class Contacts:
    def __init__(self, sheet: Scoresheet, touching: set[str]):
        self.touched: dict[str, float] = {}  # [s]
        self.held: dict[str, float] = {}  # [s]
        self._sheet = sheet
        self._touching = touching
        self._touched_since = set(touching)
        self._looked_at = -math.inf
        self._touches: dict[str, Touch] = {}

    def change(self, touching: set[str]) -> None:
        self._touching = touching
        self._touched_since |= touching

    def look(self, t: float) -> None:
        if t < self._looked_at + LOOK_PERIOD:
            return
        self._looked_at = t
        for name in self._touched_since:
            touch = self._touches.setdefault(name, Touch(t, t))
            touch.last = t
            if not touch.holds and t - touch.since >= ENTANGLED_TIME:
                touch.holds = True
                self._sheet.note(
                    t, f"HELD by {name} for {ENTANGLED_TIME:.0f} s now", name, loud=True
                )
        self._touched_since = set(self._touching)
        for name in [n for n, touch in self._touches.items() if t - touch.last > RELEASE_TIME]:
            self._let_go(name)

    def end(self) -> None:
        for name in list(self._touches):
            self._let_go(name)

    def _let_go(self, name: str) -> None:
        touch = self._touches.pop(name)
        lasted = round(touch.last - touch.since + LOOK_PERIOD, 1)
        self.touched[name] = round(self.touched.get(name, 0.0) + lasted, 1)
        what = f"touched {name} for {lasted:.1f} s"
        if touch.holds:
            self.held[name] = max(lasted, self.held.get(name, 0.0))
            what = f"was HELD by {name} for {lasted:.0f} s"
        self._sheet.note(touch.last, what, name, loud=touch.holds)
