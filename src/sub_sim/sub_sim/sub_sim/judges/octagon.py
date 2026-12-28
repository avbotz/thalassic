from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from sub_description.game import Game
from sub_sim.judges.hull import CORNERS
from sub_sim.judges.motion import FullTurns, Lasting, Step, in_frame
from sub_sim.judges.scoresheet import Scoresheet
from sub_sim.truth import object_height, octagon_pictures

MAX_FACING_TURN_RATE = 0.1  # [rad/s] by eye: slower is facing something
BETWEEN_THE_JAWS = 0.1  # [m]
OUT_OF_THE_JAWS = 0.2  # [m]
SIDES = np.array([[math.cos(a), math.sin(a)] for a in np.arange(8) * math.tau / 8])


@dataclass
class Object:
    held: bool = False
    lifted: bool = False
    carried: bool = False
    basket: str | None = None
    surfaced: Lasting = field(default_factory=lambda: Lasting(1.0))


class Octagon:
    def __init__(self, sheet: Scoresheet, game: Game, to_prop: dict[str, np.ndarray]):
        self.inside = False
        self.wholly_surfaced = False
        self._sheet = sheet
        self._game = game
        self._to_prop = to_prop
        self._radius = game.props["octagon"]["radius"]
        self._pictures = octagon_pictures(game)
        self._surfaced = Lasting(1.0)
        self._facing: defaultdict[str, Lasting] = defaultdict(lambda: Lasting(1.5))
        self._spin = FullTurns()
        self._stopped = Lasting(1.5)
        self._objects = {name: Object() for role in game.roles.values() for name in role.objects}

    def look(self, step: Step, role: str) -> None:
        now = self._to_prop["octagon"] @ step.now
        *_, yaw = step.turned
        steady = abs(yaw / step.elapsed) < MAX_FACING_TURN_RATE
        self.inside = bool(self._reach(now[:2, 3]) < self._radius)
        if self.inside:
            self._spin.turn(yaw)
        else:
            self._spin = FullTurns()
        surfaced = self._surfaced(step.t, step.top > 0 and self.inside)
        if surfaced:
            self._surface(step.t, now)
            self._face(step.t, now, steady, role)
        else:
            self._facing.clear()
        for name, thing in self._objects.items():
            if thing.surfaced(step.t, surfaced and thing.lifted):
                what = f"surfaced with {name}"
                self._sheet.give(step.t, f"surface {name}", "octagon", "octagon_with_object", what)
        if self._stopped(step.t, self.inside and steady):
            self._count_turns(step.t)

    def move_object(
        self,
        name: str,
        t: float,
        position: np.ndarray,
        still: bool,
        table_height: float,
        from_grasp: float,
    ) -> None:
        thing = self._objects[name]
        thing.held = from_grasp < (OUT_OF_THE_JAWS if thing.held else BETWEEN_THE_JAWS)
        if thing.held:
            if thing.lifted or position[2] > table_height + 0.05:
                thing.lifted = thing.carried = True
                thing.basket = None
            return
        if thing.lifted:
            thing.lifted = False
            self._spin = FullTurns()
            if np.hypot(*in_frame(self._to_prop["octagon"], position)[:2]) < self._radius:
                what = f"let go of {name}"
                self._sheet.give(t, f"drop {name}", "octagon", "octagon_drop_object", what)
        if thing.carried and still:
            thing.basket = self._basket_with(name, position)
            if thing.basket:
                self._award_basket(t, name, thing.basket)

    @property
    def _filled(self) -> int:
        return sum(thing.basket is not None for thing in self._objects.values())

    def _reach(self, points: np.ndarray) -> float:
        return (SIDES @ points).max()

    def _surface(self, t: float, now: np.ndarray) -> None:
        """Half the points if partly outside, as the judges gave in 2026."""
        whole = bool(self._reach((now @ CORNERS)[:2]) < self._radius)
        self.wholly_surfaced |= whole
        what = "surfaced in the octagon" + ("" if whole else ", partly outside it")
        points = self._game.points["octagon_surface"] / (1 if whole else 2)
        self._sheet.give(t, "surface", "octagon", points, what, "octagon")

    def _face(self, t: float, now: np.ndarray, steady: bool, role: str) -> None:
        """The picture for the objects in the baskets, the role's other one, or any."""
        filled = self._filled
        images = self._game.roles[role].images
        wanted = images[min(filled, 2) - 1] if filled else None
        heading = math.atan2(now[1, 0], now[0, 0])
        for owner in self._game.roles.values():
            for i, art in enumerate(owner.images):
                x, y = self._pictures[art].M[:2, 3] - now[:2, 3]
                off = math.remainder(math.atan2(y, x) - heading, math.tau)
                if self._facing[art](t, steady and abs(off) < math.pi / 8):
                    kind = "correct" if art == wanted else "role" if owner.name == role else "any"
                    what = f"surfaced facing the {art} with {filled} objects in the baskets"
                    points, prop = f"octagon_image_{kind}", f"image_{owner.name}_{i + 1}"
                    self._sheet.give(t, "image", "octagon", points, what, prop)

    def _count_turns(self, t: float) -> None:
        turns, filled = self._spin.count, self._filled
        if turns and filled and abs(turns - filled) <= 1:
            points = "basket_turns" if turns == filled else "basket_turns_close"
            what = f"{turns} turns for {filled} objects in the baskets"
            self._sheet.give(t, "turns", "octagon", points, what)

    def _basket_with(self, name: str, position: np.ndarray) -> str | None:
        baskets = self._game.props["table"]["baskets"]
        length, width = baskets["size"]
        top = object_height(self._game, name) / 2
        for role in self._game.roles:
            x, y, z = in_frame(self._to_prop[f"basket_{role}"], position)
            if abs(x) < length / 2 and abs(y) < width / 2 and -baskets["depth"] < z < top:
                return role
        return None

    def _award_basket(self, t: float, name: str, role: str) -> None:
        correct = self._game.role_of[name] == role
        what = f"{name} in {role}'s basket" + ("" if correct else ": the wrong one")
        points = "basket_correct" if correct else "basket_any"
        self._sheet.give(t, f"basket {name}", "octagon", points, what, f"basket_{role}")
