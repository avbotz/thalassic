"""When a run's map is kept: once, as what comes after may be the way to the dock."""

from __future__ import annotations

import math
import time

SILENT_AFTER = 3.0  # [s]


class Runs:
    """Methods return whether a run is over."""

    def __init__(self):
        self._heard = -math.inf
        self._is_killed = False
        self._is_map_kept = False

    @property
    def is_mission_running(self) -> bool:
        return time.monotonic() - self._heard < SILENT_AFTER

    def hear_mission(self, is_running: bool) -> bool:
        if not is_running:
            return self.end()
        if not self._is_killed:
            self._heard = time.monotonic()
        return False

    def hear_kill_switch(self, is_killed: bool, has_driven: bool) -> bool:
        was_killed, self._is_killed = self._is_killed, is_killed
        if was_killed and not is_killed:
            self._is_map_kept = False
        return is_killed and not was_killed and self.end(has_driven and not self._is_map_kept)

    def end(self, was_by_hand: bool = False) -> bool:
        if self._heard == -math.inf and not was_by_hand:
            return False
        self._heard, self._is_map_kept = -math.inf, True
        return True
