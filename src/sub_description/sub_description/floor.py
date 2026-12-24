"""Where the pool's floor is, from the DVL's altitudes. Over the bins or the table it measures those,
and the vehicle hovers there for minutes."""

import math
from collections import deque
from collections.abc import Sequence

import numpy as np

# One altitude counts for each step of so many metres. The floor is what most of the last ones say,
# counting from the deep end, once there are so many
STEP, PERCENTILE, FEWEST, MOST = 0.1, 20, 10, 300


class Floor:
    """``z`` [m] is the floor's in the frame that the DVL's places are given in; None until the
    vehicle has gone far enough to tell."""

    def __init__(self):
        self.z: float | None = None
        self._samples: deque[tuple[float, float, float]] = deque(maxlen=MOST)  # x, y, z

    def measure(self, dvl: Sequence[float], upright: float, altitude: float) -> None:
        """``dvl`` is where that is, x, y, z; ``altitude`` [m] is along its own axis, and
        ``upright`` the cosine between that and the vertical."""
        x, y, z = map(float, dvl)
        if self._samples and math.dist((x, y), self._samples[-1][:2]) < STEP:
            return
        self._samples.append((x, y, z - abs(upright) * altitude))
        if len(self._samples) >= FEWEST:
            self.z = float(np.percentile([z for *_, z in self._samples], PERCENTILE))
