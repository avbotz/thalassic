"""What a hydrophone array hears in a pool, for the tests and the simulator. No ROS here.

The world is the simulator's: x and y from the pool's middle, z down from the surface [m]. An
array's pose is its position there, and the rotation matrix from its own frame (z up) to the world.

`Bearings` makes the pings themselves, with a real array's errors: cheap, for whole missions.
`Hydrophones` makes the samples, for `Detector`: echoes, reverberation, noise and all. Both take the
time now and the array's pose, as often as is convenient (20 to 50 ms for samples), and return what
was heard since the last call; the first only starts the clock.

    from sub_acoustics.ros import block_message, ping_message
    from sub_acoustics.simulate import SECTIONS, SQUARE, Bearings, Hydrophones, Pinger

    ours = Pinger((17.4, 5.3, 1.9), *SECTIONS["D"])  # at the torpedo board, 35 kHz
    bearings = Bearings(ours)
    for ping in bearings.hear(now, position, rotation):
        ping_publisher.publish(ping_message(ping, frame_id))

    theirs = Pinger((10.2, 8.3, 1.9), *SECTIONS["C"])
    hydrophones = Hydrophones(SQUARE, [ours, theirs])
    if (block := hydrophones.record(now, position, rotation)) is not None:
        block_publisher.publish(block_message(block, frame_id))

A `Pinger` may be changed at any time: ``ours.position = (21.6, 8.3, 1.9)`` switches it to the
octagon, ``ours.position = None`` off.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sub_acoustics.array import SOUND_SPEED, Array
from sub_acoustics.detector import UNCALIBRATED, Block, Ping
from sub_acoustics.locator import MIN_DEPTH

# [m] four hydrophones in a level square of 15 mm: under half a wavelength at 40 kHz
SQUARE = (
    (0.0075, 0.0075, 0.0),
    (0.0075, -0.0075, 0.0),
    (-0.0075, -0.0075, 0.0),
    (-0.0075, 0.0075, 0.0),
)
# The 2026 handbook's sections: frequency [Hz] and when they ping in the cycle of 2 s [s]
SECTIONS = {"A": (30000.0, 0.0), "B": (40000.0, 1.0), "C": (25000.0, 0.5), "D": (35000.0, 1.4)}

LENGTH = 4e-3  # [s] of a ping
JITTER = 0.02  # [s] a ping may be early or late
DRIFT = 80.0  # [Hz] a carrier may be above its nominal frequency


@dataclass
class Pinger:
    """``position`` is x, y, z in the pool, locator.PINGER_HEIGHT above its floor. None: off."""

    position: Sequence[float] | None
    frequency: float  # [Hz]
    offset: float = 0.0  # [s] from the start of each period to the ping
    period: float = 2.0  # [s]
    # [counts] at 1 m: 168 dB re 1 uPa into -211 dB re 1 V/uPa, 40 dB of gain and 16 bits for +-5 V
    amplitude: float = 6500.0


@dataclass(frozen=True)
class Pool:
    """A box of water; what its boundaries reflect, and how long sound takes to fade by 60 dB."""

    length: float = 50.0  # [m] in x
    width: float = 22.86  # in y
    depth: float = 2.146
    sound_speed: float = SOUND_SPEED
    surface: float = -0.97
    floor: float = 0.8
    walls: float = 0.7
    reverberation: float = 0.8  # [s]

    def images(self, source, further: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the reflections of ``source`` seem to come from, and how much is left of each: all
        with paths up to ``further`` [m] longer than the direct one, and some more."""
        layers = int(np.ceil(np.sqrt(further * (2.0 * self.length + further)) / self.depth)) + 1
        x, y, z = (np.arange(-n, n + 1) for n in (1, 1, layers))
        x, y, z = (i.ravel() for i in np.meshgrid(x, y, z, indexing="ij"))
        size = np.array([self.length, self.width, self.depth])
        middle = np.array([0.0, 0.0, self.depth / 2.0])
        order = np.stack([x, y, z], axis=1)
        images = (
            np.where(order % 2, -1.0, 1.0) * (np.asarray(source) - middle) + order * size + middle
        )
        # Below, the first bounce is off the floor; above, off the surface
        first, second = (np.abs(z) + 1) // 2, np.abs(z) // 2
        off_floor, off_surface = np.where(z > 0, (first, second), (second, first))
        left = (
            self.floor**off_floor
            * self.surface**off_surface
            * self.walls ** (np.abs(x) + np.abs(y))
        )
        return images, left


class _Schedule:
    """When the pings of one pinger are sent. ``rng`` is for whatever is random about them, so that
    a seed gives the same ones however often it is asked."""

    def __init__(self, pinger: Pinger, start: float, rng: np.random.Generator):
        self.pinger, self.rng = pinger, rng
        self._next = int(np.ceil((start - pinger.offset) / pinger.period))
        self._late = rng.uniform(-JITTER, JITTER)

    def arrivals(self, until: float, position: np.ndarray, sound_speed: float) -> list[float]:
        """Times [s] of the pings that reach ``position`` before ``until``, each given once."""
        times = []
        while True:
            sent = self.pinger.offset + self._next * self.pinger.period + self._late
            there = self.pinger.position
            distance = 0.0 if there is None else float(np.linalg.norm(np.asarray(there) - position))
            if sent + distance / sound_speed >= until:
                return times
            if there is not None:
                times.append(sent + distance / sound_speed)
            self._next += 1
            self._late = self.rng.uniform(-JITTER, JITTER)


class Bearings:
    """The pings a detector would report from ``pinger``. Azimuths are off by a scatter from ping to
    ping, by a constant and by a part that turns with the pinger's bearing on the vehicle, as those
    of an array that was not calibrated; elevations by the pool's reflections. Some are far out and
    some missing."""

    def __init__(
        self,
        pinger: Pinger,
        pool: Pool = Pool(),
        noise: float = np.radians(3.0),
        bias: float = np.radians(3.0),
        turning: float = np.radians(3.0),
        elevation_noise: float = np.radians(8.0),
        outliers: float = 0.05,
        missed: float = 0.05,
        seed: int = 0,
    ):
        self._rng = np.random.default_rng(seed)
        self._pinger, self._pool = pinger, pool
        self._noise, self._elevation_noise = noise, elevation_noise
        self._outliers, self._missed = outliers, missed
        self._bias = bias * self._rng.choice([-1.0, 1.0])
        self._turning, self._phase = turning, self._rng.uniform(-np.pi, np.pi)
        self._array = Array(SQUARE)
        self._schedule: _Schedule | None = None

    def hear(self, now: float, position, rotation) -> list[Ping]:
        position = np.asarray(position, dtype=float)
        if self._schedule is None:
            self._schedule = _Schedule(self._pinger, now, self._rng)
        arrivals = self._schedule.arrivals(now, position, self._pool.sound_speed)
        pings = [self._ping(stamp, position, np.asarray(rotation)) for stamp in arrivals]
        kept = self._rng.random(len(pings)) >= self._missed
        return [p for p, keep in zip(pings, kept, strict=True) if keep and position[2] > MIN_DEPTH]

    def _ping(self, stamp: float, position: np.ndarray, rotation: np.ndarray) -> Ping:
        rng = self._rng
        there = rotation.T @ (np.asarray(self._pinger.position) - position)
        distance = max(float(np.linalg.norm(there)), 0.1)
        azimuth = np.arctan2(there[1], there[0])
        azimuth += self._bias + self._turning * np.sin(2.0 * azimuth + self._phase)
        azimuth += self._noise * rng.standard_normal()
        elevation = np.arcsin(there[2] / distance) + self._elevation_noise * rng.standard_normal()
        if rng.random() < self._outliers:
            azimuth, elevation = rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi / 2.0, 0.0)
        elevation = np.clip(elevation, -np.pi / 2.0, 0.0)
        level = np.cos(elevation)
        direction = np.array([level * np.cos(azimuth), level * np.sin(azimuth), np.sin(elevation)])
        frequency = self._pinger.frequency + rng.uniform(0.0, DRIFT)
        phases = self._array.phases(direction, frequency)
        return Ping(
            stamp=stamp,
            frequency=frequency,
            snr=20.0 * float(np.log10(self._pinger.amplitude / distance / 4.0)),
            direction=direction,
            covariance=self._array.direction_covariance(direction, frequency, *UNCALIBRATED),
            fit=0.98,
            phases=np.angle(np.exp(1j * (phases - phases[0]))),
        )


class Hydrophones:
    """The samples of hydrophones at ``positions`` [m] in the array's frame.

    ``noise`` [counts] is each sample's and ``phase_error`` [rad] each channel's own, which
    `calibrate` finds; ``line`` [counts] is the amplitude of the running ESCs' hum at 24 kHz, and
    ``lost`` the part of the blocks that goes missing. What does not fit in 16 bits is clipped."""

    def __init__(
        self,
        positions,
        pingers: Sequence[Pinger],
        pool: Pool = Pool(),
        sample_rate: float = 200e3,
        noise: float = 4.0,
        phase_error: float = 0.15,
        line: float = 0.0,
        lost: float = 0.0,
        seed: int = 0,
    ):
        self._rng = np.random.default_rng(seed)
        self._positions = np.asarray(positions, dtype=float)
        self._pingers, self._pool = pingers, pool
        self._rate, self._noise, self._line, self._lost = sample_rate, noise, line, lost
        channels = len(self._positions)
        self.phase_errors = self._rng.normal(0.0, phase_error, channels)
        self._line_phases = self._rng.uniform(-np.pi, np.pi, channels)
        self._start: float | None = None
        self._next = 0
        self._heard: list[_Arrival] = []

    def record(self, now: float, position, rotation) -> Block | None:
        """The samples up to ``now``, or None if they were lost."""
        position = np.asarray(position, dtype=float)
        if self._start is None:
            self._start = now
            streams = self._rng.spawn(len(self._pingers))
            self._schedules = [
                _Schedule(pinger, now, rng)
                for pinger, rng in zip(self._pingers, streams, strict=True)
            ]
        first, end = self._next, max(self._next, round((now - self._start) * self._rate))
        self._next = end
        hydrophones = position + self._positions @ np.asarray(rotation).T
        for schedule in self._schedules:
            for stamp in schedule.arrivals(now, position, self._pool.sound_speed):
                self._heard.append(_Arrival(stamp - self._start, schedule, self._pool, hydrophones))
        times = np.arange(first, end) / self._rate
        if end == first or self._rng.random() < self._lost:
            return None

        channels = len(self._positions)
        signal = self._noise * self._rng.standard_normal((len(times), channels), dtype=np.float32)
        if self._line:
            hum = 2.0 * np.pi * 24e3 * times[:, None] + self._line_phases
            signal += self._line * np.cos(hum).astype(np.float32)
        self._heard = [arrival for arrival in self._heard if arrival.end > times[0]]
        for arrival in self._heard:
            arrival.add_to(signal, times, self.phase_errors)
        samples = np.clip(np.rint(signal), -32767, 32767).astype(np.int16)
        return Block(first, self._start + first / self._rate, self._rate, samples)


class _Arrival:
    """One ping at every hydrophone. Its envelopes change slowly, so they are worked out at a low
    rate: by way of each reflection to begin with, then as sound from all around that fades."""

    FURTHER = 6.0  # [m] than the direct path at most, for the reflections followed one by one
    EARLY_RATE, LATE_RATE = 50e3, 2e3  # [1/s]
    AROUND = 6.0  # [m] from the pinger the direct sound is as loud as what goes round the pool
    WAVES, SPREAD = 12, 120.0  # of that, and how far off in frequency [Hz]

    def __init__(self, stamp: float, schedule: _Schedule, pool: Pool, hydrophones: np.ndarray):
        pinger, rng = schedule.pinger, schedule.rng
        self.end = stamp + pool.reverberation
        self._stamp = stamp
        self._frequency = pinger.frequency + rng.uniform(0.0, DRIFT)
        middle = hydrophones.mean(axis=0)
        direct = max(float(np.linalg.norm(np.asarray(pinger.position) - middle)), 0.1)
        begins = self.FURTHER / pool.sound_speed  # what goes round the pool, after the direct sound

        images, left = pool.images(pinger.position, self.FURTHER)
        near = np.linalg.norm(images - middle, axis=1) < direct + self.FURTHER
        path = np.maximum(np.linalg.norm(images[near][:, None] - hydrophones, axis=2), 0.1)
        delay = (path - direct) / pool.sound_speed
        early = np.arange(-0.2e-3, LENGTH + begins + 2e-3, 1.0 / self.EARLY_RATE)
        since = np.maximum(early[:, None, None] - delay, 0.0)
        rise = rng.uniform(30e-6, 130e-6)
        shape = (1.0 - np.exp(-since / rise)) * np.exp(-np.maximum(since - LENGTH, 0.0) / rise)
        arriving = left[near][:, None] / path * np.exp(-2j * np.pi * self._frequency * delay)
        reflected = pinger.amplitude * (shape * arriving).sum(axis=1)

        late = np.arange(0.0, pool.reverberation, 1.0 / self.LATE_RATE)
        towards = rng.standard_normal((self.WAVES, 3))
        towards /= np.linalg.norm(towards, axis=1, keepdims=True)
        wavenumber = 2.0 * np.pi * self._frequency / pool.sound_speed
        waves = rng.standard_normal((self.WAVES, 2)) @ [1.0, 1.0j] / np.sqrt(2.0 * self.WAVES)
        waves = waves[:, None] * np.exp(1j * wavenumber * towards @ (hydrophones - middle).T)
        off = rng.uniform(-self.SPREAD, self.SPREAD, self.WAVES)
        fading = 10.0 ** (-3.0 * late / pool.reverberation)
        fading *= np.clip((late - begins) / LENGTH, 0.0, 1.0)
        around = np.exp(2j * np.pi * np.outer(late, off)) @ waves
        around *= pinger.amplitude / self.AROUND * fading[:, None]
        self._parts = ((early, reflected), (late, around))

    def add_to(self, signal: np.ndarray, times: np.ndarray, phase_errors: np.ndarray) -> None:
        since = times - self._stamp
        for at, envelopes in self._parts:
            part = slice(*np.searchsorted(since, (at[0], at[-1])))
            turning = np.exp(2j * np.pi * self._frequency * since[part])
            for channel, error in enumerate(phase_errors):
                envelope = np.interp(since[part], at, envelopes[:, channel] * np.exp(1j * error))
                signal[part, channel] += (envelope * turning).real.astype(np.float32)
