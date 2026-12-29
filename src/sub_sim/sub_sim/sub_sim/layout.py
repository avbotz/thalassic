"""Where a course's props are, in the simulator's world (NED)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple


class Spot(NamedTuple):
    x: float  # [m]
    y: float
    yaw: float = 0.0  # [rad], clockwise, seen from above

    def moved(self, ahead: float, left: float) -> Spot:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Spot(self.x + c * ahead + s * left, self.y + s * ahead - c * left, self.yaw)

    def facing(self, other: Spot) -> Spot:
        return self._replace(yaw=math.atan2(other.y - self.y, other.x - self.x))


@dataclass(frozen=True)
class Area:
    gate: Spot
    paths: Sequence[Spot]
    slalom: Spot
    slalom_sets: Sequence[tuple[float, float]]  # [m] ahead and to the left of `slalom`
    bin: Spot
    torpedo: Spot | None = None
    octagon: Spot | None = None
    table_yaw: float = 0.0

    def __post_init__(self):
        if (self.torpedo is None) != (self.octagon is None):
            raise ValueError("an area has both a torpedo board and an octagon, or neither")


@dataclass(frozen=True)
class Course:
    start: Spot  # base_link_ned's, whose x is to the vehicle's right
    area: str
    areas: dict[str, Area]
    before_finals: bool
    measured: bool


def path_spots(
    gate: Spot,
    slalom: Spot,
    slalom_sets: Sequence[tuple[float, float]],
    bins: Spot,
    after_gate: float = 1.8,
    after_slalom: float = 1.0,
) -> list[Spot]:
    past_the_slalom = slalom.moved(*slalom_sets[-1]).moved(after_slalom, 0.0)
    return [gate.facing(slalom).moved(after_gate, 0.0), past_the_slalom.facing(bins)]
