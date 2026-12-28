from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sub_description.game import Game, Opening
from sub_sim.judges.hull import CORNERS
from sub_sim.judges.scoresheet import Scoresheet, beside

LENGTH = 0.106  # [m]
RADIUS = 0.008  # [m] at its middle: the fins, 5 mm wider, may brush an opening's rim
FLIGHT_TIME = 4.0  # [s]


@dataclass
class Torpedo:
    """In the board's frame, whose sheet is the plane x = 0."""

    launched_at: float
    distance: float  # [m]
    nose: np.ndarray
    step: np.ndarray = field(default_factory=lambda: np.zeros(3))
    touched: np.ndarray | None = None  # y, z on the sheet
    crossed: np.ndarray | None = None  # y, z where its middle went through the sheet
    opening: str | None = None
    landed: bool = False

    def move(self, axis: np.ndarray, tail: np.ndarray, edge: float) -> None:
        nose = tail + axis * LENGTH
        was, step = self.nose, nose - self.nose
        if self.touched is None and was[0] < 0:
            # It may hit the sheet and bounce off between two samples
            due = was[0] + self.step[0] > 0
            at_sheet = was - self.step * was[0] / self.step[0] if due else nose
            if (due or nose[0] > -0.015) and np.abs(at_sheet[1:]).max() < edge:
                self.touched = at_sheet[1:]
        middle = nose - axis * LENGTH / 2
        before = middle - step
        if before[0] < 0 <= middle[0]:
            self.crossed = (before + step * before[0] / (before[0] - middle[0]))[1:]
        self.nose, self.step = nose, step


class Torpedoes:
    """`tubes` are in base_link, `to_board` is from the pool frame."""

    def __init__(
        self,
        sheet: Scoresheet,
        game: Game,
        layout: str,
        to_board: np.ndarray,
        tubes: list[np.ndarray],
    ):
        self._sheet = sheet
        self._points = game.points
        self._limits = game.limits
        self._edge = game.props["torpedo_board"]["size"] / 2 + RADIUS
        self._openings = {f"opening_{o.role}_{o.size}": o for o in game.openings(layout)}
        self._to_board = to_board
        self._tubes = tubes
        self._launched: dict[int, Torpedo] = {}

    @property
    def scored(self) -> bool:
        return any(torpedo.opening for torpedo in self._launched.values())

    def launch(self, i: int, t: float, vehicle: np.ndarray) -> None:
        in_board = self._to_board @ vehicle
        tube = in_board @ self._tubes[i]
        axis, tail = tube[:3, 0], tube[:3, 3]
        distance = -(in_board @ CORNERS)[0].max()
        self._launched[i] = Torpedo(t, distance, nose=tail + axis * LENGTH)
        what, name = f"torpedo {i} launched from {distance:.2f} m", "torpedo_board"
        if tail[0] < 0 < axis[0]:
            name, miss, _ = self._nearest_opening((tail - axis * tail[0] / axis[0])[1:])
            what += f", aimed {beside(miss)} the middle of {name}"
        self._sheet.note(t, what, name)

    def follow(self, i: int, t: float, pose: np.ndarray, role: str) -> None:
        """`pose` is its tail's, x ahead."""
        torpedo = self._launched.get(i)
        if torpedo is None or torpedo.landed:
            return
        in_board = self._to_board @ pose
        tail = in_board[:3, 3]
        torpedo.move(in_board[:3, 0], tail, self._edge)
        if torpedo.crossed is not None and tail[0] > 0:
            name, miss, opening = self._nearest_opening(torpedo.crossed)
            if np.linalg.norm(miss) <= opening.diameter / 2 - RADIUS:
                torpedo.opening, torpedo.landed = name, True
                self._award(i, t, torpedo, role)
                return
        if t - torpedo.launched_at >= FLIGHT_TIME:
            torpedo.landed = True
            self._explain_miss(i, t, torpedo)

    def _nearest_opening(self, where: np.ndarray) -> tuple[str, np.ndarray, Opening]:
        name, opening = min(self._openings.items(), key=lambda item: math.dist(item[1].at, where))
        return name, where - np.array(opening.at), opening

    def _award(self, i: int, t: float, torpedo: Torpedo, role: str) -> None:
        name = f"torpedo {i}"
        what = f"{name} through {torpedo.opening}"
        self._sheet.give(t, name, "torpedoes", "torpedo_any", what, torpedo.opening)
        if torpedo.distance >= self._limits["far"]:
            farther = torpedo.distance >= self._limits["farther"]
            points = "torpedo_farther" if farther else "torpedo_far"
            what = f"{name} from {torpedo.distance:.2f} m"
            self._sheet.give(t, f"{name} far", "torpedoes", points, what)
        through = [shot.opening for shot in self._launched.values() if shot.opening]
        if through == [f"opening_{role}_{size}" for size in ("large", "small")]:
            extra = self._points["torpedo_sequence"] - 2 * self._points["torpedo_any"]
            what = "the large opening, then the small one"
            self._sheet.give(t, "sequence", "torpedoes", extra, what)

    def _explain_miss(self, i: int, t: float, torpedo: Torpedo) -> None:
        where = torpedo.touched if torpedo.touched is not None else torpedo.crossed
        if where is None:
            short = f"torpedo {i} stopped {-torpedo.nose[0]:.2f} m short of the board"
            self._sheet.note(t, short, "torpedo_board")
            return
        name, miss, _ = self._nearest_opening(where)
        off = f"{beside(miss)} the middle of {name}"
        if torpedo.touched is None:
            self._sheet.note(t, f"torpedo {i} missed the board, {off}", name)
        else:  # partial points: the judges gave half in 2026
            half = self._points["torpedo_any"] / 2
            what = f"torpedo {i} only touched the board, {off}"
            self._sheet.give(t, f"torpedo {i}", "torpedoes", half, what, name)
