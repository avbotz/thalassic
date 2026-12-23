"""From hydrophone samples to pings: is it our pinger's, when did it arrive and from where. No ROS
here.

Two stages. A spectrum every millisecond says whether it is our ping: it stands out of the noise, it
is most of what changed in the pingers' band (another section's ping, its edges and clicks are not)
and it came suddenly (reverberation fades). A 0.2 ms average then finds the first arrival inside it.
Only that gives the direction: echoes come under a millisecond later, are often louder than the
direct sound, and are tens of degrees off.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sub_acoustics.array import Array

BAND = (20e3, 45e3)  # [Hz] the pingers' (25 to 40 kHz), with room for what is not one
HALF_WIDTH = 750.0  # [Hz] of a tone, either side
APART = 2000.0  # [Hz] at least between two sections' pingers

WINDOW, HOP = 2e-3, 1e-3  # [s] of the spectra
STEP = 1.0 / WINDOW  # [Hz] between their bins
CHUNK = 50  # spectra worked on together, wherever the blocks end
NOISE_FRAMES = 2000  # the noise is the median over these
MIN_NOISE_FRAMES = 100
TONE_CHUNKS = 120  # kept to tell what else is heard
LOUD = 10.0  # times the noise
TONAL = 0.4  # of the band's increase

BEFORE, AFTER = 4e-3, 10e-3  # [s] of samples to have around a spectrum's start
AVERAGE = 0.2e-3  # [s] at least: long averages smear the first arrival into the echoes
FIRST = 1.0 / 16.0  # of the ping's power: -12 dB
QUIET = 6.0  # times the power before the ping
MIN_RISE = 4.0  # from there to the ping: 6 dB
MIN_FIT = 0.85  # of a ping whose direction is of use
CLEAR = 100.0  # times the power before the ping: noise does not spoil the fit of such a one
LEAD, FIRST_ARRIVAL = 0.1e-3, 0.2e-3  # [s] from the onset, and how much of it to use
LOCKOUT = 0.4  # of a period after a ping: what comes sooner is an echo of it
# [s] after one that is of no use: its echoes may look better. No longer, as it may have been none
REFUSED_LOCKOUT = 0.1

# A hydrophone this much quieter or noisier than the others is broken
ODD = 30.0
RATE_TOLERANCE = 1e-3  # a driver may measure its converter's rate
# Phase error of a channel [rad] and the least azimuth error to claim, before and after `calibrate`
UNCALIBRATED = (0.15, np.radians(5.0))
CALIBRATED = (0.05, np.radians(3.0))


@dataclass(frozen=True)
class Block:
    """Consecutive samples of every channel: ``samples`` is ``(n, channels)``, int16."""

    first_sample: int  # its number since the driver started
    stamp: float  # [s] of the first sample
    sample_rate: float
    samples: np.ndarray


@dataclass(frozen=True)
class Ping:
    stamp: float  # [s] of its arrival
    frequency: float  # [Hz]
    snr: float  # [dB]
    direction: np.ndarray  # unit vector towards the pinger, in the array's frame
    covariance: np.ndarray  # of the direction
    fit: float  # 0 to 1: how well one plane wave explains the phases
    phases: np.ndarray  # [rad] of each channel against channel 0, uncorrected; nan if not heard
    samples: Block | None = None  # from 2 ms before it to 8 ms after


@dataclass(frozen=True)
class Tone:
    """Something that pings, ours or not. ``period`` is nan until it was heard twice."""

    frequency: float  # [Hz]
    snr: float  # [dB]
    period: float  # [s]


def averaging_time(frequency: float, others: Sequence[float]) -> float:
    """[s] of the average that finds the first arrival: with whole periods of the nearest other
    section's difference from ours, which it then does not hear."""
    # A nearer one is ours, or from a list that is out of date
    apart = [abs(f - frequency) for f in others if abs(f - frequency) >= APART]
    if not apart:
        return AVERAGE
    return float(np.ceil(AVERAGE * min(apart) - 1e-9) / min(apart))


def decibels(ratio: float) -> float:
    return 10.0 * float(np.log10(max(ratio, 1e-12)))


class Detector:
    """Finds the pings at ``frequency`` [Hz], one every ``period`` [s], in blocks of any size.
    ``others`` are the other sections' frequencies.

    ``lost`` samples in ``gaps`` were missing and ``clipped`` counts each channel's at int16's
    limits. ``rejected`` counts the pings that are of no use by the reason, and ``fits`` are the
    newest clear ones'. ``live`` are the channels in use, ``levels`` the power of their noise in the
    band; ``silent`` is when there is none.
    """

    def __init__(
        self,
        array: Array,
        frequency: float,
        period: float = 2.0,
        others: Sequence[float] = (),
        calibrated: bool = False,
    ):
        for f in (frequency, *others):
            if not BAND[0] + HALF_WIDTH <= f <= BAND[1] - HALF_WIDTH:
                raise ValueError(f"{f:g} Hz is not a pinger's frequency (25 to 40 kHz)")
        if not 0.1 <= period <= 60.0:
            raise ValueError(f"{period:g} s is not a pinger's period (0.5 to 2 s)")
        # An array that is too wide is so at the highest first, and any of them may be ours tomorrow
        array.check(max([frequency, *others]))
        self.frequency = frequency
        self.period = period
        self.gaps = self.lost = 0
        self.clipped = np.zeros(len(array), dtype=int)
        self.rejected: Counter[str] = Counter()
        self._refusal = ""  # of the newest
        self.fits: deque[float] = deque(maxlen=10)
        self.live = np.ones(len(array), dtype=bool)
        self.levels = np.zeros(len(array))
        self.silent = False
        self._array = array
        self._parts: dict[bytes, Array | None] = {self.live.tobytes(): array}
        self._average = averaging_time(frequency, others)
        self._phase_sigma, self._azimuth_floor = CALIBRATED if calibrated else UNCALIBRATED
        self._rate = 0.0
        self._frame, self._newest = 0, -np.inf

    @property
    def refused(self) -> str:
        """Why the newest ping is of no use; empty if it is, or there was none for 5 periods."""
        return self._refusal if self._frame - self._newest < 5.0 * self.period / HOP else ""

    def push(self, block: Block) -> list[Ping]:
        """The pings that ``block`` completes: up to 70 ms after they arrived. Those whose ``fit`` is
        under `MIN_FIT` have no direction to go by, but the phases to `calibrate` with."""
        samples = block.samples
        if samples.ndim != 2 or samples.shape[1] != len(self._array):
            raise ValueError(
                f"a block of {samples.shape[-1]} channels for {len(self._array)} hydrophones"
            )
        if not block.sample_rate > 2.0 * BAND[1]:
            raise ValueError(f"{block.sample_rate:g} samples/s cannot carry {BAND[1] / 1e3:g} kHz")
        if abs(self._rate - block.sample_rate) > RATE_TOLERANCE * block.sample_rate:
            self._start(block)
        elif block.first_sample != self._next:
            # Never bridged: its phase and length are not known
            self.gaps += 1
            self.lost += max(0, block.first_sample - self._next)
            self._start(block)
        if samples.size and (samples.max() == 32767 or samples.min() <= -32767):
            self.clipped += ((samples == 32767) | (samples <= -32767)).sum(axis=0)
        self._stamps.append((block.first_sample, block.stamp))
        self._next = block.first_sample + len(samples)
        self._samples = np.concatenate([self._samples, samples])

        pings = []
        while len(self._samples) >= self._needed:
            pings += self._chunk()
            self._samples = self._samples[CHUNK * self._hop :]
            self._first += CHUNK * self._hop
            self._frame += CHUNK
            while len(self._stamps) > 1 and self._stamps[1][0] <= self._first:
                self._stamps.popleft()
        return pings

    def _start(self, block: Block) -> None:
        """Everything from the first sample on, but for the counters."""
        self._rate = rate = block.sample_rate
        self._length = round(WINDOW * rate)
        self._hop = round(HOP * rate)
        self._before = round(BEFORE * rate)
        self._needed = self._before + CHUNK * self._hop + self._length + round(AFTER * rate)
        self._frequencies = np.arange(BAND[0], BAND[1] + 1.0, STEP)
        ours = np.flatnonzero(np.abs(self._frequencies - self.frequency) <= HALF_WIDTH)
        self._ours = slice(ours[0], ours[-1] + 1)
        # Only the band's bins: a small matrix product is several times faster than an FFT of all
        window = np.hanning(self._length)
        turns = np.outer(np.arange(self._length) / rate, 2.0 * np.pi * self._frequencies)
        parts = window[:, None] * np.concatenate([np.cos(turns), np.sin(turns)], axis=1)
        self._to_bins = parts.astype(np.float32)
        self._tone_gain = 0.375 * window.sum() ** 2  # a steady tone's power in its three bins
        # What rounding to whole counts adds to a bin: silence has no less
        self._rounding = float((window**2).sum()) / 12.0

        channels = len(self._array)
        self._samples = np.empty((0, channels), dtype=np.int16)
        self._first = self._next = block.first_sample
        self._stamps: deque[tuple[int, float]] = deque()
        self._frame = 0  # the chunk's first spectrum
        self._newest, self._deaf = -np.inf, 0.0  # spectrum with a ping, and until when echoes come
        # Power per channel and spectrum, around our frequency and in the band
        self._tone = np.empty((channels, 0), dtype=np.float32)
        self._band = np.empty((channels, 0), dtype=np.float32)
        self._spectra: deque[np.ndarray] = deque(maxlen=TONE_CHUNKS)

    def _chunk(self) -> list[Ping]:
        # One spectrum more than the chunk has: a ping takes two in a row
        size = CHUNK * self._hop + self._length
        samples = self._samples[self._before :][:size].T.astype(np.float32, order="C")
        frames = np.lib.stride_tricks.sliding_window_view(samples, self._length, axis=1)
        spectra = frames[:, :: self._hop].reshape(-1, self._length) @ self._to_bins
        parts = spectra.reshape(len(samples), CHUNK + 1, 2, len(self._frequencies))
        power = (parts**2).sum(axis=2)
        tone, band = power[..., self._ours].sum(axis=2), power.sum(axis=2)

        pings = []
        if self._band.shape[1] >= MIN_NOISE_FRAMES:
            # Every fourth is plenty for a median
            levels = np.median(self._band[:, ::4], axis=1)
            least = self._rounding * len(self._frequencies)
            sounding = levels > 0.1 * least
            self.silent = not sounding.any()
            self.levels = np.maximum(levels, least)
            usual = np.median(self.levels[sounding | self.silent])
            self.live = (self.levels > usual / ODD) & (self.levels < usual * ODD)
            self.live &= sounding | self.silent
            pings = self._pings(tone[self.live].mean(axis=0), band[self.live].mean(axis=0))
        self._spectra.append(power[self.live, :CHUNK].mean(axis=0))
        self._tone = np.concatenate([self._tone, tone[:, :CHUNK]], axis=1)[:, -NOISE_FRAMES:]
        self._band = np.concatenate([self._band, band[:, :CHUNK]], axis=1)[:, -NOISE_FRAMES:]
        return pings

    def _pings(self, tone: np.ndarray, band: np.ndarray) -> list[Ping]:
        """In this chunk's power around our frequency and in the band."""
        earlier = self._tone[self.live].mean(axis=0)
        ours = self._ours.stop - self._ours.start
        tone_noise = max(np.median(earlier[::4]), self._rounding * ours)
        band_noise = np.median(self._band[self.live, ::4].mean(axis=0))
        band_noise = max(band_noise, self._rounding * len(self._frequencies))
        rest = np.maximum(band - band_noise, 0.05 * band_noise)
        heard = (tone >= LOUD * tone_noise) & (tone - tone_noise >= TONAL * rest)
        recent = np.concatenate([earlier[-20:], tone])
        pings = []
        for i in np.flatnonzero(heard[:-1] & heard[1:]).tolist():
            now = self._frame + i
            if now < self._deaf or tone[i] < LOUD * np.median(recent[i : i + 17]):  # 20 to 4 ms ago
                continue
            ping, self._refusal = self._measure(i, tone_noise)
            if ping is not None:
                pings.append(ping)
            if self._refusal:
                self.rejected[self._refusal] += 1
            self._newest = now
            lockout = REFUSED_LOCKOUT if self._refusal else LOCKOUT * self.period
            self._deaf = now + lockout / HOP
        return pings

    def _measure(self, i: int, tone_noise: float) -> tuple[Ping | None, str]:
        """The ping that starts in the chunk's ``i``-th spectrum, and why it is of no use if so."""

        def ms(t: float) -> int:
            return round(t * 1e-3 * self._rate)

        start = i * self._hop  # in self._samples: 4 ms before the spectrum
        length = self._before + self._length + ms(3.0)
        samples = self._samples[start : start + length].astype(float)
        samples -= samples.mean(axis=0)
        turning = np.exp(-2j * np.pi * self.frequency / self._rate * np.arange(length))
        average = round(self._average * self._rate)
        total = np.cumsum(
            np.vstack([np.zeros(len(self._array)), samples * turning[:, None]]), axis=0
        )
        # Each value is over the `average` samples that start there
        envelope = (total[average:] - total[:-average]) * 2.0 / average

        # The spectrum starts at 4 ms and the ping within it, or up to 1 ms earlier if it was weak
        power = (np.abs(envelope[:, self.live]) ** 2).mean(axis=1)
        plateau = np.median(power[ms(5.0) : ms(7.0) - average])
        quiet = np.median(power[ms(1.0) : ms(3.0) - average])
        if plateau < MIN_RISE * quiet:
            return None, "too weak"
        search = ms(3.0) - average
        begun = power[search:] > max(FIRST * plateau, QUIET * quiet)
        if not begun.any():
            return None, "too weak"
        onset = search + int(begun.argmax())

        first = slice(onset + ms(LEAD * 1e3), onset + ms((LEAD + FIRST_ARRIVAL) * 1e3))
        covariance = envelope[first].T @ envelope[first].conj()
        # Later in the ping an echo can cancel the direct sound at one hydrophone, but not here
        level = np.diag(covariance).real
        heard = self.live & (level > np.median(level[self.live]) / ODD)
        array = self._part(heard)
        if array is None:
            return None, "too few hydrophones"
        body = envelope[first.start : first.start + ms(2.5), heard]
        lag = ms(0.5)
        turned = np.angle((body[lag:] * body[:-lag].conj()).sum())
        frequency = self.frequency + turned / (2.0 * np.pi * lag / self._rate)
        direction, fit = array.direction(covariance[np.ix_(heard, heard)], frequency)
        if plateau > CLEAR * quiet:
            self.fits.append(fit)
        useless = "" if fit >= MIN_FIT else "not one wave, as if channels were swapped or inverted"

        phase_variance = self._phase_sigma**2 + quiet / (2.0 * power[first].mean())
        # With more channels than it takes, what one wave leaves unexplained says how far off they are
        if (spare := len(array) - 3) > 0:
            phase_variance = max(phase_variance, len(array) * (1.0 - fit) / spare)
        phases = np.angle(covariance[:, 0])
        phases[~heard] = np.nan
        # The average that crosses the threshold is a quarter full
        arrival = self._first + start + onset + round(0.75 * average)
        ping = Ping(
            stamp=self._stamp(arrival),
            frequency=float(frequency),
            snr=decibels(self._tone_gain * plateau / tone_noise),
            direction=direction,
            covariance=array.direction_covariance(
                direction, frequency, np.sqrt(phase_variance), self._azimuth_floor
            ),
            fit=fit,
            phases=phases if heard[0] else np.full(len(phases), np.nan),
            samples=self._cut(arrival - ms(2.0), ms(10.0)),
        )
        return ping, useless

    def _part(self, heard: np.ndarray) -> Array | None:
        """The array of the channels ``heard``; None if they leave the direction open."""
        key = heard.tobytes()
        if key not in self._parts:
            try:
                part = self._array.only(heard)
                part.check(self.frequency)
            except ValueError:
                part = None
            self._parts[key] = part
        return self._parts[key]

    def _stamp(self, sample: int) -> float:
        """[s] by the stamp of the block it is in: the converter's own clock drifts."""
        first, stamp = next((s for s in reversed(self._stamps) if s[0] <= sample), self._stamps[0])
        return stamp + (sample - first) / self._rate

    def _cut(self, first: int, length: int) -> Block:
        samples = self._samples[first - self._first :][:length].copy()
        return Block(first, self._stamp(first), self._rate, samples)

    def tones(self) -> list[Tone]:
        """Everything that pinged in the last 6 s, loudest first."""
        if not self._rate or len(self._spectra) * CHUNK < MIN_NOISE_FRAMES:
            return []
        power = np.concatenate(self._spectra)
        noise = np.maximum(np.median(power, axis=0), self._rounding)
        more = power - noise
        three = more[:, :-2] + more[:, 1:-1] + more[:, 2:]
        peak = three.argmax(axis=1)
        value = three[np.arange(len(three)), peak]
        rest = np.maximum(more.sum(axis=1), 0.05 * noise.sum())
        loud = value >= LOUD * (noise[:-2] + noise[1:-1] + noise[2:])[peak]
        heard = loud & (value >= TONAL * rest)
        # A click or a ping's edge has no two spectra alike
        heard[1:] &= np.abs(np.diff(peak)) <= 1
        heard = np.flatnonzero(heard)
        tones: list[Tone] = []
        while len(heard):
            best = heard[value[heard].argmax()]
            bins = slice(peak[best], peak[best] + 3)
            weight = np.maximum(more[best, bins], 0.0)
            frequency = float(weight @ self._frequencies[bins] / weight.sum())
            same = np.abs(self._frequencies[peak[heard] + 1] - frequency) < APART / 2.0 + STEP
            times = heard[same] * HOP
            # Reverberation goes on for a while
            starts = times[np.diff(times, prepend=-1.0) > 0.2]
            period = float(np.median(np.diff(starts))) if len(starts) > 1 else np.nan
            tones.append(Tone(frequency, decibels(value[best] / noise[bins].sum()), period))
            heard = heard[~same]
        return tones
