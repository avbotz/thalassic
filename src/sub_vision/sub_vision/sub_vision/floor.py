"""The pool's floor by the DVL, which for minutes measures the bins and the table."""

import math
from collections import deque
from collections.abc import Sequence

import numpy as np

MIN_SAMPLE_DISTANCE = 0.1  # [m]
FEWEST_SAMPLES = 10
MOST_SAMPLES = 300
PERCENTILE = 20
# [m], more than the vehicle moves in the octagon, or a node started there takes the table for it
LEAST_EXTENT = 2.5


class Floor:
    def __init__(self):
        self.z: float | None = None  # [m]
        self._samples: deque[tuple[float, float, float]] = deque(maxlen=MOST_SAMPLES)

    def measure(self, dvl: Sequence[float], upright: float, altitude: float) -> None:
        """``dvl`` is its place in odom, ``altitude`` [m] along its axis, ``upright`` that one's
        cosine to the vertical."""
        x, y, z = map(float, dvl)
        if any(math.dist((x, y), there[:2]) < MIN_SAMPLE_DISTANCE for there in self._samples):
            return
        self._samples.append((x, y, z - abs(upright) * altitude))
        ahead, aside, floors = zip(*self._samples, strict=True)
        wide = max(max(ahead) - min(ahead), max(aside) - min(aside)) > LEAST_EXTENT
        if wide and len(floors) >= FEWEST_SAMPLES:
            self.z = float(np.percentile(floors, PERCENTILE))
