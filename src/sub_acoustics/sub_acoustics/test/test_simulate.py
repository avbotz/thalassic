import dataclasses

import numpy as np
import pytest

from sub_acoustics.array import SOUND_SPEED
from sub_acoustics.simulate import SQUARE, Bearings, Hydrophones, Pinger, Pool

LEVEL = np.diag([1.0, -1.0, -1.0])  # an array heading along the pool's x
HERE = (0.0, 0.0, 1.0)
EXACT = {"noise": 0.0, "bias": 0.0, "turning": 0.0, "elevation_noise": 0.0}


def test_the_nearest_reflections_are_off_the_surface_the_floor_and_the_walls():
    pool = Pool(length=20.0, width=10.0, depth=2.0, surface=-0.9, floor=0.8, walls=0.5)
    images, left = pool.images((3.0, 1.0, 1.5), further=2.0)
    found = {tuple(at): gain for at, gain in zip(images.round(9).tolist(), left, strict=True)}
    assert found[3.0, 1.0, 1.5] == 1.0
    assert found[3.0, 1.0, -1.5] == -0.9
    assert found[3.0, 1.0, 2.5] == 0.8
    assert found[3.0, 1.0, 5.5] == pytest.approx(-0.72)  # surface, then floor
    assert found[3.0, 1.0, -2.5] == pytest.approx(-0.72)  # floor, then surface
    assert found[17.0, 1.0, 1.5] == found[-23.0, 1.0, 1.5] == 0.5
    assert found[3.0, 9.0, -1.5] == -0.45


@pytest.mark.parametrize("step", [0.02, 0.7, 5.0])
def test_every_ping_is_heard_once_however_often_it_is_asked(step):
    pinger = Pinger((15.0, 0.0, 1.9), 30000.0, offset=0.5)
    bearings = Bearings(pinger, outliers=0.0, missed=0.0)
    pings = [
        ping for k in range(round(20.0 / step) + 1) for ping in bearings.hear(k * step, HERE, LEVEL)
    ]
    stamps = np.array([ping.stamp for ping in pings])
    travel = np.hypot(15.0, 0.9) / SOUND_SPEED
    assert len(stamps) == 10
    assert np.abs(stamps - travel - 0.5 - 2.0 * np.arange(10)).max() <= 0.02
    assert np.ptp(stamps - 2.0 * np.arange(10)) > 0.005


def test_a_pinger_can_be_moved_and_turned_off():
    pinger = Pinger((10.0, 0.0, 1.9), 30000.0, period=1.0)
    bearings = Bearings(pinger, **EXACT, outliers=0.0, missed=0.0)
    bearings.hear(0.5, HERE, LEVEL)
    (ahead,) = bearings.hear(1.5, HERE, LEVEL)
    pinger.position = (0.0, 10.0, 1.9)
    (right,) = bearings.hear(2.5, HERE, LEVEL)
    pinger.position = None
    assert bearings.hear(6.5, HERE, LEVEL) == []
    pinger.position = (0.0, -10.0, 1.9)
    (left,) = bearings.hear(7.5, HERE, LEVEL)
    # y of the array is left, of the pool right
    assert ahead.direction == pytest.approx([0.996, 0.0, -0.09], abs=1e-3)
    assert right.direction == pytest.approx([0.0, -0.996, -0.09], abs=1e-3)
    assert left.direction == pytest.approx([0.0, 0.996, -0.09], abs=1e-3)


def test_bearings_are_as_far_off_as_they_are_told_to_be():
    pinger = Pinger((10.0, 0.0, 1.9), 30000.0, period=0.1)
    bearings = Bearings(pinger, bias=0.1, turning=0.0, missed=0.2, outliers=0.0, seed=2)
    bearings.hear(0.0, HERE, LEVEL)
    pings = bearings.hear(100.0, HERE, LEVEL)
    azimuths = np.array([np.arctan2(p.direction[1], p.direction[0]) for p in pings])
    assert len(pings) == pytest.approx(800, abs=40)
    assert abs(azimuths.mean()) == pytest.approx(0.1, abs=0.01)
    assert azimuths.std() == pytest.approx(np.radians(3.0), rel=0.1)
    assert all(p.direction[2] <= 0.0 for p in pings)
    assert np.allclose([np.linalg.norm(p.direction) for p in pings], 1.0)
    sigma = np.sqrt([p.covariance[1, 1] for p in pings])
    assert np.degrees(np.median(sigma)) == pytest.approx(5.0, abs=0.5)

    bearings = Bearings(pinger, **EXACT, missed=0.0, outliers=0.1, seed=2)
    bearings.hear(0.0, HERE, LEVEL)
    azimuths = [np.arctan2(*p.direction[1::-1]) for p in bearings.hear(100.0, HERE, LEVEL)]
    assert np.mean(np.abs(azimuths) > 0.01) == pytest.approx(0.1, abs=0.04)


def test_nothing_is_heard_right_under_the_surface():
    bearings = Bearings(Pinger((5.0, 0.0, 1.9), 30000.0), missed=0.0)
    bearings.hear(0.0, HERE, LEVEL)
    assert bearings.hear(5.0, (0.0, 0.0, 0.2), LEVEL) == []


def record(hydrophones: Hydrophones, seconds: float, step: float = 0.05, start: float = 100.0):
    blocks = [
        hydrophones.record(start + k * step, HERE, LEVEL) for k in range(round(seconds / step) + 1)
    ]
    return [block for block in blocks if block is not None]


def test_samples_follow_the_clock_whatever_the_blocks():
    pinger = Pinger((6.0, 2.0, 1.9), 35000.0, offset=0.1)
    long, short = (
        record(Hydrophones(SQUARE, [pinger], noise=0.0, seed=5), 0.6, step) for step in (0.05, 0.02)
    )
    assert [block.first_sample for block in long[:3]] == [0, 10000, 20000]
    assert [block.stamp for block in long[:3]] == pytest.approx([100.0, 100.05, 100.1])
    signals = [np.concatenate([block.samples for block in blocks]) for blocks in (long, short)]
    assert np.array_equal(*signals) and signals[0].dtype == np.int16
    # The first sound comes the straight way, as long after the ping as that is
    first = np.flatnonzero(np.abs(signals[0][:, 0]) > 20)[0] / 200e3
    assert 0.1 - 0.02 + 6.4 / SOUND_SPEED < first < 0.1 + 0.02 + 6.5 / SOUND_SPEED


def test_reverberation_fades_by_60_db_in_its_time():
    pinger = Pinger((6.0, 2.0, 1.9), 35000.0, offset=0.1, amplitude=3e5, period=10.0)
    pool = dataclasses.replace(Pool(), reverberation=0.4)
    signal = np.concatenate(
        [b.samples for b in record(Hydrophones(SQUARE, [pinger], pool, noise=0.0), 0.5)]
    ).astype(float)
    power = [np.mean(signal[round(t * 200e3) :][:6000] ** 2) for t in (0.15, 0.35)]
    assert 10.0 * np.log10(power[0] / power[1]) == pytest.approx(30.0, abs=6.0)


def test_noise_hum_clipping_and_lost_blocks():
    quiet = np.concatenate([b.samples for b in record(Hydrophones(SQUARE, [], noise=5.0), 0.5)])
    assert quiet.std(axis=0) == pytest.approx(np.full(4, 5.0), rel=0.05)
    hum = np.concatenate([b.samples for b in record(Hydrophones(SQUARE, [], line=100.0), 0.5)])
    spectrum = np.abs(np.fft.rfft(hum[:, 0]))
    assert np.fft.rfftfreq(len(hum), 1.0 / 200e3)[spectrum.argmax()] == pytest.approx(24e3)

    loud = Pinger((1.0, 0.0, 1.9), 30000.0, offset=0.1, amplitude=1e6)
    samples = np.concatenate([b.samples for b in record(Hydrophones(SQUARE, [loud]), 0.3)])
    assert samples.max() == 32767 and samples.min() == -32767

    blocks = record(Hydrophones(SQUARE, [], lost=0.3, seed=1), 5.0)
    assert len(blocks) == pytest.approx(70, abs=15)
    # They were still counted
    assert blocks[-1].first_sample + len(blocks[-1].samples) == pytest.approx(1e6, abs=60000)
