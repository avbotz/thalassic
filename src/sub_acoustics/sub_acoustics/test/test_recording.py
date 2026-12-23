"""The detector on real pings: a public recording of the four sections' pingers in 2019, 21 s of 4
channels at 1.2 MS/s. It states no licence, so it is not in the repository:

    curl -L -o oof.bin https://sylphase.com/files/oof.bin
    SUB_ACOUSTICS_RECORDING=$PWD/oof.bin pytest test/test_recording.py
"""

import os

import numpy as np
import pytest

from sub_acoustics.array import Array
from sub_acoustics.detector import Block, Detector

RECORDING = os.environ.get("SUB_ACOUSTICS_RECORDING", "")
# A middle hydrophone and three 22.86 mm from it, too wide for 35 and 40 kHz as a rule
POSITIONS = 0.02286 * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0]])
SECTIONS = (25e3, 30e3, 35e3, 40e3)
RATE = 200e3

pytestmark = pytest.mark.skipif(not RECORDING, reason="SUB_ACOUSTICS_RECORDING is not set")


@pytest.fixture(scope="module")
def samples() -> np.ndarray:
    """At a sixth of the recording's rate, without what is above 80 kHz."""
    recorded = np.memmap(RECORDING, dtype=">i2", mode="r").reshape(-1, 4)
    taps = np.sinc(np.arange(-36, 37) * 2.0 * 80e3 / 1.2e6) * np.hamming(73)
    taps = (taps / taps.sum()).astype(np.float32)
    kept = []
    for first in range(0, len(recorded) - 72, 120000):  # as a whole it takes gigabytes
        part = recorded[first : first + 120000 + 72].astype(np.float32)
        kept.append(np.lib.stride_tricks.sliding_window_view(part, 73, axis=0)[::6] @ taps)
    return np.rint(np.concatenate(kept)).astype(np.int16)


def listen(samples: np.ndarray, frequency: float, monkeypatch) -> list:
    monkeypatch.setattr(Array, "check", lambda self, frequency: None)
    detector = Detector(Array(POSITIONS), frequency, others=SECTIONS)
    return [
        ping
        for first in range(0, len(samples), 10000)
        for ping in detector.push(Block(first, first / RATE, RATE, samples[first : first + 10000]))
    ]


@pytest.mark.parametrize(
    ("frequency", "first", "count"),
    [(25e3, 0.5917, 11), (30e3, 0.1324, 11), (35e3, 1.5299, 10), (40e3, 1.1083, 10)],
)
def test_every_real_ping_is_heard_from_one_direction(samples, monkeypatch, frequency, first, count):
    pings = listen(samples, frequency, monkeypatch)
    assert len(pings) == count
    assert pings[0].stamp == pytest.approx(first, abs=0.5e-3)
    assert np.diff([ping.stamp for ping in pings]) == pytest.approx(2.0, abs=0.04)
    around = np.array([ping.direction[0] + 1j * ping.direction[1] for ping in pings])
    off = np.degrees(np.angle(around / around.mean()))
    assert off.std() < 1.0 and np.abs(off).max() < 3.0


@pytest.mark.parametrize("frequency", [27.5e3, 32.5e3, 37.5e3])
def test_nothing_is_heard_where_no_pinger_is(samples, monkeypatch, frequency):
    assert listen(samples, frequency, monkeypatch) == []
