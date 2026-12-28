from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

# The prop that each task's pinger is beside
PINGERS = {"torpedoes": "torpedo_board", "octagon": "octagon"}


@dataclass(frozen=True)
class Award:
    task: str
    what: str
    points: float
    time: float  # [s]


@dataclass(frozen=True)
class Event:
    time: float  # [s]
    text: str
    points: float = 0.0
    prop: str | None = None  # by the name missions use
    loud: bool = False


class Scoresheet:
    """`pinger_first` has to score first for the random pinger's points."""

    def __init__(
        self,
        released: float,
        values: Mapping[str, float],
        events: list[Event],
        pinger_first: str | None,
    ):
        self.awards: dict[str, Award] = {}
        self._released = released
        self._values = values
        self._events = events
        self._pinger_first = pinger_first

    def give(
        self,
        t: float,
        key: str,
        task: str,
        points: str | float,
        what: str,
        prop: str | None = None,
    ) -> None:
        """Done again, the higher value stands (4.2.1)."""
        value = self._values[points] if isinstance(points, str) else points
        had = self.awards[key].points if key in self.awards else 0.0
        if value <= had:
            return
        elapsed = t - self._released
        self.awards[key] = Award(task, what, round(value, 1), round(elapsed, 2))
        self._events.append(Event(elapsed, what, value - had, prop))
        if task in PINGERS:
            self._score_pinger(t, PINGERS[task])

    def note(self, t: float, text: str, prop: str | None = None, loud: bool = False) -> None:
        self._events.append(Event(t - self._released, text, 0.0, prop, loud))

    def _score_pinger(self, t: float, scored: str) -> None:
        if self._pinger_first is None:
            return
        what = f"random pinger: the {scored}"
        if "random_pinger_first" in self.awards:
            if scored != self._pinger_first:
                self.give(t, "random_pinger_second", "pinger", "random_pinger_second", what)
        elif scored == self._pinger_first:
            self.give(t, "random_pinger_first", "pinger", "random_pinger_first", what)
        else:
            other = f"the {scored} scored before the {self._pinger_first}, whose pinger was on"
            self._pinger_first = None
            self.note(t, f"{other}: no points for a random one")


def side(distance: float, positive: str = "left", negative: str = "right") -> str:
    """6 cm left"""
    return f"{abs(distance) * 100:.0f} cm {positive if distance > 0 else negative}"


def beside(miss: np.ndarray) -> str:
    """6 cm left and 2 cm below"""
    return f"{side(miss[0])} and {side(miss[1], 'above', 'below')}"
