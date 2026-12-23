"""A hydrophone array: which direction explains the phases of a ping, how well that is known, and
whether the array can tell directions apart at all. No ROS here."""

from __future__ import annotations

import numpy as np

SOUND_SPEED = 1500.0  # [m/s] fresh water at 26 C. Spoils elevation if wrong, not azimuth.

# Directions at least this far apart must look different: the correlation of what they give the
# channels stays under ALIKE
APART = np.radians(40.0)
ALIKE = 0.99

WIDEST = 0.1  # [m] of an array: directions are searched in steps too coarse for a wider one

# Reflections off the floor and the surface arrive with the direct sound and spoil the elevation:
# the least error of the horizontal part's length, and the most the elevation can be off [rad]
RADIAL_FLOOR = 0.08
ELEVATION_LIMIT = 0.5


class Array:
    """``positions`` [m] of the hydrophones, ``(N, 3)`` in channel order, in a frame with z up.
    ``offsets`` [rad] are the channels' own phases, as `calibrate` measures them.

    A flat array hears the same from above and from below, so it must lie level and takes the pinger
    to be below it.
    """

    def __init__(self, positions, offsets=None, sound_speed: float = SOUND_SPEED):
        self.positions = np.asarray(positions, dtype=float)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("hydrophone positions must be x, y, z for each channel")
        if not np.isfinite(self.positions).all():
            raise ValueError("hydrophone positions must be finite")
        if len(self.positions) < 3:
            raise ValueError(f"a direction takes 3 hydrophones, not {len(self.positions)}")
        widest = np.linalg.norm(self.positions[:, None] - self.positions, axis=2).max()
        if widest > WIDEST:
            raise ValueError(
                f"hydrophones {widest:g} m apart, over {WIDEST:g} m: are these metres?"
            )
        if not sound_speed > 0.0:
            raise ValueError("the speed of sound must be positive")
        self.offsets = np.zeros(len(self.positions)) if offsets is None else np.asarray(offsets)
        if self.offsets.shape != (len(self.positions),):
            raise ValueError(f"{len(self.positions)} hydrophones but {self.offsets.size} offsets")
        self.sound_speed = sound_speed

        self._centred = self.positions - self.positions.mean(axis=0)
        _, extent, axes = np.linalg.svd(self._centred, full_matrices=False)
        if extent[1] < 0.1 * extent[0]:
            raise ValueError("the hydrophones are in one line, which leaves the direction open")
        flat = extent[2] < 0.1 * extent[0]
        if flat and abs(axes[2, 2]) < 0.9:
            raise ValueError("a flat array must lie level: it cannot tell its two sides apart")
        # What it measures of a direction is the part along these: in its plane, or all of it
        self._axes = axes[:2] if flat else axes
        self._along = self._centred @ self._axes.T
        self._down = -np.sign(axes[2, 2]) * axes[2] if flat else None
        steps = np.arange(-1.0, 1.01, 0.04)
        length = np.linalg.norm(grid := self._mesh(steps), axis=1)
        self._grid = self._lift(grid[length <= 1.0 if flat else np.abs(length - 1.0) <= 0.02])

    def __len__(self) -> int:
        return len(self.positions)

    def only(self, channels: np.ndarray) -> Array:
        """The array of just these channels (a mask)."""
        return Array(self.positions[channels], self.offsets[channels], self.sound_speed)

    def _lift(self, measured: np.ndarray) -> np.ndarray:
        """The unit vector whose measured part is nearest to ``measured``."""
        length = np.linalg.norm(measured, axis=-1, keepdims=True)
        if self._down is None:
            return measured / length @ self._axes
        measured = measured / np.maximum(length, 1.0)
        below = np.sqrt(np.maximum(1.0 - (measured**2).sum(axis=-1, keepdims=True), 0.0))
        return measured @ self._axes + below * self._down

    def phases(self, direction: np.ndarray, frequency: float) -> np.ndarray:
        """[rad] what a plane wave from ``direction`` (unit vectors) gives each channel, relative to
        the array's middle: nearer hydrophones hear it earlier. Without the offsets."""
        return self._wavenumber(frequency) * (direction @ self._centred.T)

    def _wavenumber(self, frequency: float) -> float:
        return 2.0 * np.pi * frequency / self.sound_speed

    def _mesh(self, steps: np.ndarray) -> np.ndarray:
        """Every combination of ``steps`` along the axes."""
        axes = np.meshgrid(*[steps] * len(self._axes))
        return np.stack(axes, axis=-1).reshape(-1, len(axes))

    def ambiguity(self, frequency: float) -> float:
        """How alike two directions over 40 degrees apart can look: 1 is the same."""
        k = self._wavenumber(frequency)
        widest = np.linalg.norm(self._along[:, None] - self._along, axis=2).max()
        step = min(0.05, 2.0 * np.pi / k / (8.0 * widest))
        # Only the difference of the two matters, which can be any vector up to 2 long
        difference = self._mesh(np.linspace(-2.0, 2.0, 2 * int(np.ceil(2.0 / step)) + 1))
        length = np.linalg.norm(difference, axis=1)
        difference = difference[(length >= 2.0 * np.sin(APART / 2.0)) & (length <= 2.0)]
        return float(np.abs(np.exp(1j * k * difference @ self._along.T).mean(axis=1)).max())

    def check(self, frequency: float) -> None:
        """Raises if the array gives wrong directions at ``frequency``."""
        if self.ambiguity(frequency) >= ALIKE:
            half = self.sound_speed / frequency / 2.0
            raise ValueError(
                f"the array hears the same from different directions at {frequency / 1e3:.1f} kHz: "
                f"its hydrophones must be closer than half a wavelength ({half * 1e3:.1f} mm)"
            )

    def direction(self, covariance: np.ndarray, frequency: float) -> tuple[np.ndarray, float]:
        """The unit vector towards the source of the plane wave that best explains the channels'
        ``covariance`` (``<z z^H>`` of their complex envelopes), and how much of it, 0 to 1."""
        level = np.sqrt(np.diag(covariance).real) * np.exp(1j * self.offsets)
        covariance = covariance / np.outer(level, level.conj())
        steering = np.exp(1j * self.phases(self._grid, frequency))
        power = np.einsum("gi,ij,gj->g", steering.conj(), covariance, steering).real
        best = power.argmax()
        # Near the best of the grid what is left of the phases is linear in the direction
        wave = np.linalg.eigh(covariance)[1][:, -1] * steering[best].conj()
        left = np.angle(wave * wave.sum().conj())
        slope = self._wavenumber(frequency) * self._along
        step = np.linalg.lstsq(slope, left - left.mean(), rcond=None)[0]
        direction = self._lift(self._axes @ self._grid[best] + step)
        steered = np.exp(1j * self.phases(direction, frequency))
        return direction, float((steered.conj() @ covariance @ steered).real / len(self) ** 2)

    def direction_covariance(
        self, direction: np.ndarray, frequency: float, phase_sigma: float, azimuth_floor: float
    ) -> np.ndarray:
        """Of a `direction` whose channels' phases are ``phase_sigma`` [rad] off, claiming no better
        than ``azimuth_floor`` [rad]: sigma_phase / (k d) for a square of side d."""
        across = np.hypot(direction[0], direction[1])
        # Unit vectors along which the azimuth and the elevation change
        sideways = np.array([0.0, 1.0, 0.0])
        if across > 1e-6:
            sideways = np.array([-direction[1], direction[0], 0.0]) / across
        upwards = np.cross(direction, sideways)
        tangent = np.stack([sideways, upwards], axis=1)
        slope = self._wavenumber(frequency) / phase_sigma * self._centred @ tangent
        covariance = np.linalg.inv(slope.T @ slope + np.diag([0.0, ELEVATION_LIMIT**-2]))
        elevation_floor = RADIAL_FLOOR / max(abs(direction[2]), RADIAL_FLOOR / ELEVATION_LIMIT)
        for i, floor in enumerate((azimuth_floor * across, elevation_floor)):
            covariance[i, i] = max(covariance[i, i], floor**2)
        return tangent @ covariance @ tangent.T
