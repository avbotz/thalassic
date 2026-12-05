"""A static prop's pose in odom, averaged over measurements. Each prop may have several tracks (another
course's gate, a false positive); the nearest confirmed one is the prop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sub_vision.pose import wrap

# Odometry drift: variance growth of x, y, z [m²/s] and yaw [rad²/s]
DRIFT = np.array([0.05**2, 0.05**2, 0.02**2, np.radians(0.5) ** 2])
# Smallest measurement standard deviations: x, y, z [m], yaw [rad]
MEASUREMENT_FLOOR = np.array([0.05, 0.05, 0.05, np.radians(2.0)])
# Mahalanobis² gate, chi² at 99.9% by degrees of freedom
GATE = {3: 16.27, 4: 18.47}
MAX_TRACKS = 4
# Sightings that confirm a track
CONFIRMED = 5


@dataclass(eq=False)
class Track:
    """``mean`` is ``[x, y, z, yaw]`` in odom; ``stamp`` [s] of the newest measurement."""

    mean: np.ndarray
    covariance: np.ndarray
    stamp: float
    times_seen: int = 1
    role_votes: float = 0.0

    def predicted(self, stamp: float) -> np.ndarray:
        return self.covariance + np.diag(DRIFT * max(0.0, stamp - self.stamp))


class PropTracker:
    def __init__(self):
        self.tracks: list[Track] = []

    def best(self, position: np.ndarray) -> Track | None:
        """The confirmed track nearest ``position``; else the most seen."""
        confirmed = [t for t in self.tracks if t.times_seen >= CONFIRMED]
        if confirmed:
            return min(confirmed, key=lambda t: np.linalg.norm(t.mean[:3] - position))
        return max(self.tracks, key=lambda t: (t.times_seen, t.stamp), default=None)

    def update(
        self, state: np.ndarray, covariance: np.ndarray, stamp: float, role_vote: float = 0.0
    ) -> Track | None:
        """Adds a measurement of ``[x, y, z, yaw]``, or of ``[x, y, z]`` (a 3x3 ``covariance``)
        when yaw was held at the track's. Returns its track; None if it starts none."""
        n = len(covariance)
        measured = covariance + np.diag(MEASUREMENT_FLOOR[:n] ** 2)
        best, best_distance = None, GATE[n]
        for track in self.tracks:
            innovation = self._innovation(state, track, n)
            distance = innovation @ np.linalg.solve(
                track.predicted(stamp)[:n, :n] + measured, innovation
            )
            if distance < best_distance:
                best, best_distance = track, distance
        if best is None:
            if n < 4:
                return None
            if len(self.tracks) == MAX_TRACKS:
                self.tracks.remove(min(self.tracks, key=lambda t: (t.times_seen, t.stamp)))
            self.tracks.append(Track(state.copy(), measured, stamp, role_votes=role_vote))
            return self.tracks[-1]

        prior = best.predicted(stamp)
        h = np.eye(4)[:n]
        gain = prior @ h.T @ np.linalg.inv(prior[:n, :n] + measured)
        best.mean = best.mean + gain @ self._innovation(state, best, n)
        best.mean[3] = wrap(best.mean[3])
        best.covariance = (np.eye(4) - gain @ h) @ prior
        best.stamp = max(best.stamp, stamp)
        best.times_seen += 1
        best.role_votes += role_vote
        return best

    @staticmethod
    def _innovation(state: np.ndarray, track: Track, n: int) -> np.ndarray:
        innovation = state[:n] - track.mean[:n]
        if n == 4:
            innovation[3] = wrap(innovation[3])
        return innovation
