from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sub_description.game import Game
from sub_sim.judges.motion import Still, in_frame
from sub_sim.judges.scoresheet import Scoresheet
from sub_sim.truth import crates_by_name


@dataclass
class Marker:
    still: Still = field(default_factory=Still)
    crate: str | None = None


class Bins:
    def __init__(self, sheet: Scoresheet, game: Game, to_prop: dict[str, np.ndarray]):
        self._sheet = sheet
        self._roles = game.roles
        self._half_opening = game.props["bins"]["opening"] / 2
        self._crates = crates_by_name(game)
        self._to_prop = to_prop
        self._dropped: dict[int, Marker] = {}

    @property
    def scored(self) -> bool:
        return any(marker.crate for marker in self._dropped.values())

    def let_go(self, i: int, t: float, position: np.ndarray) -> None:
        self._dropped[i] = Marker()
        away = {name: np.hypot(*self._in_crate(name, position)[:2]) for name in self._crates}
        name = min(away, key=away.get)
        what = f"marker {i} let go {away[name] * 100:.0f} cm from the middle of {name}"
        self._sheet.note(t, what, name)

    def follow(self, i: int, t: float, position: np.ndarray, role: str) -> None:
        marker = self._dropped.get(i)
        if marker is None or not marker.still(t, position):
            return
        off = {name: self._off(name, position) for name in self._crates}
        name = min(off, key=off.get)
        if self._is_in(name, position):
            if marker.crate != name:
                marker.crate = name
                self._award(i, t, name, role)
        elif marker.crate is None:
            miss = f"{off[name] * 100:.0f} cm beside" if off[name] > 0 else "on top of"
            self._sheet.note(t, f"marker {i} came to rest {miss} {name}", name)
            del self._dropped[i]

    def _award(self, i: int, t: float, name: str, role: str) -> None:
        others = {marker.crate for j, marker in self._dropped.items() if j != i}
        correct = self._crates[name].art == self._roles[role].bin
        what = f"marker {i} in {name}"
        if not correct:
            what += ": the wrong one"
        elif name in others:
            what += ", which had one"
        points = "bin_correct" if correct and name not in others else "bin_any"
        self._sheet.give(t, f"marker {i}", "bins", points, what, name)

    def _in_crate(self, name: str, position: np.ndarray) -> np.ndarray:
        return in_frame(self._to_prop[name], position)

    def _off(self, name: str, position: np.ndarray) -> float:
        """[m] from the crate's opening, less than 0 inside."""
        return np.abs(self._in_crate(name, position)[:2]).max() - self._half_opening

    def _is_in(self, name: str, position: np.ndarray) -> bool:
        crate, z = self._crates[name], self._in_crate(name, position)[2]
        return self._off(name, position) < 0 and crate.picture - crate.rim < z < 0.02
