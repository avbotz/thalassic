"""How far off bearings are in a pool 2.15 m deep, from samples with its
echoes, its reverberation and the other sections' pingers."""

import numpy as np
import pytest

from sub_acoustics.array import Array
from sub_acoustics.detector import Detector
from sub_acoustics.simulate import SECTIONS, SQUARE, Hydrophones, Pinger, Pool
from sub_description.game import load_game

POOL = Pool()
PINGER_Z = POOL.depth - load_game().pinger["height"]
FREQUENCIES = tuple(frequency for frequency, _ in SECTIONS.values())


def level(yaw: float) -> np.ndarray:
    """The rotation of a level array heading ``yaw`` in the pool, which has z down."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def anywhere(rng, nearest: float, furthest: float) -> tuple[np.ndarray, np.ndarray]:
    """A pinger and an array that far apart, at least a metre from the walls."""
    while True:
        pinger = np.array([rng.uniform(-24.0, 24.0), rng.uniform(-10.4, 10.4), PINGER_Z])
        around, distance = rng.uniform(-np.pi, np.pi), rng.uniform(nearest, furthest)
        x, y = distance * np.cos(around), distance * np.sin(around)
        array = np.array([pinger[0] + x, pinger[1] + y, rng.uniform(0.6, 1.6)])
        if abs(array[0]) < 24.0 and abs(array[1]) < 10.4:
            return pinger, array


def errors(phase_error: float, nearest: float, furthest: float, count: int, seed: int):
    """Azimuth and elevation [deg] off, one ping each from ``count`` places."""
    rng = np.random.default_rng(seed)
    off = []
    for k in range(count):
        frequency = FREQUENCIES[k % 4]
        pinger, position = anywhere(rng, nearest, furthest)
        rotation = level(rng.uniform(-np.pi, np.pi))
        hydrophones = Hydrophones(
            SQUARE,
            [Pinger(tuple(pinger), frequency, offset=0.2, period=10.0)],
            phase_error=phase_error,
            seed=int(rng.integers(1 << 30)),
        )
        detector = Detector(Array(SQUARE), frequency, others=FREQUENCIES)
        blocks = [hydrophones.record(0.05 * i, position, rotation) for i in range(8)]
        (ping,) = [ping for block in blocks if block is not None for ping in detector.push(block)]
        true = rotation.T @ (pinger - position)
        around = np.arctan2(ping.direction[1], ping.direction[0]) - np.arctan2(true[1], true[0])
        below = np.arcsin(ping.direction[2]) - np.arcsin(true[2] / np.linalg.norm(true))
        off.append((np.angle(np.exp(1j * around)), below))
    return np.degrees(np.abs(off)).T


@pytest.mark.parametrize(("nearest", "furthest"), [(1.0, 3.0), (3.0, 8.0), (8.0, 18.0)])
def test_echoes_leave_the_azimuth_alone(nearest, furthest):
    azimuth, elevation = errors(0.0, nearest, furthest, count=24, seed=3)
    assert np.median(azimuth) < 0.1
    assert np.percentile(azimuth, 90) < 0.5
    assert np.percentile(azimuth, 95) < 1.5
    # They do spoil the elevation, which is why nothing relies on it
    assert np.median(elevation) < 6.0


def test_uncalibrated_channels_are_what_puts_it_off():
    azimuth, _ = errors(0.15, 1.0, 18.0, count=32, seed=4)
    assert 1.5 < np.median(azimuth) < 5.0
    assert np.percentile(azimuth, 95) < 12.0
