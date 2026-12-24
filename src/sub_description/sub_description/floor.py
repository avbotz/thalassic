"""Where the pool's floor is, from the DVL's altitudes. Over the bins or the table it measures those,
and the vehicle works there for minutes."""

import math
from collections import deque
from collections.abc import Sequence

import numpy as np

# One altitude counts for each place, so many metres from every other. The floor is what most of the
# last ones say, counting from the deep end, once there are so many
STEP, PERCENTILE, FEWEST, MOST = 0.1, 20, 10, 300
# And only once they are from farther apart [m] than the vehicle ever goes inside the octagon: a node
# that died there and came back would take the table for the floor
WIDE = 2.5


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
        if any(math.dist((x, y), there[:2]) < STEP for there in self._samples):
            return
        self._samples.append((x, y, z - abs(upright) * altitude))
        ahead, aside, floors = zip(*self._samples, strict=True)
        wide = max(max(ahead) - min(ahead), max(aside) - min(aside)) > WIDE
        if wide and len(floors) >= FEWEST:
            self.z = float(np.percentile(floors, PERCENTILE))
