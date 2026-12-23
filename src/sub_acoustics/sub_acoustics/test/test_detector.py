"""Plane waves and what else comes in at hydrophones; pools and their echoes are in test_pool."""

import numpy as np
import pytest

from sub_acoustics.array import Array
from sub_acoustics.detector import MIN_FIT, Block, Detector, averaging_time
from sub_acoustics.simulate import SQUARE

RATE = 200e3
SECTIONS = (25e3, 30e3, 35e3, 40e3)
ARRAY = Array(SQUARE)


def silence(seconds: float, noise: float = 4.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return noise * rng.standard_normal((round(seconds * RATE), 4))


def add_ping(
    signal: np.ndarray, at: float, azimuth: float, frequency: float, amplitude: float = 1000.0
) -> None:
    """4 ms long from ``at`` [s], a plane wave from ``azimuth`` [deg] 6 degrees below."""
    t = np.arange(round(4.2e-3 * RATE)) / RATE
    shape = (1.0 - np.exp(-t / 80e-6)) * np.exp(-np.maximum(t - 4e-3, 0.0) / 80e-6)
    level = np.cos(np.radians(-6.0))
    around = np.radians(azimuth)
    direction = np.array([level * np.cos(around), level * np.sin(around), np.sin(np.radians(-6.0))])
    phases = 2.0 * np.pi * frequency * t[:, None] + ARRAY.phases(direction, frequency)
    first = round(at * RATE)
    signal[first : first + len(t)] += amplitude * shape[:, None] * np.cos(phases)


def counts(signal: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(signal), -32768, 32767).astype(np.int16)


def blocks(samples: np.ndarray, length: int = 10000) -> list[Block]:
    return [
        Block(first, first / RATE, RATE, samples[first : first + length])
        for first in range(0, len(samples), length)
    ]


def detector(frequency: float = 35e3, others=SECTIONS, **options) -> Detector:
    return Detector(ARRAY, frequency, others=others, **options)


def pings_in(samples: np.ndarray, using: Detector, length: int = 10000):
    return [ping for block in blocks(samples, length) for ping in using.push(block)]


def azimuth(ping) -> float:
    return float(np.degrees(np.arctan2(ping.direction[1], ping.direction[0])))


def off(ping, true: float) -> float:
    return abs((azimuth(ping) - true + 180.0) % 360.0 - 180.0)


def claimed(ping) -> float:
    """[deg] the standard deviation of its azimuth."""
    around = np.radians(azimuth(ping))
    sideways = np.array([-np.sin(around), np.cos(around), 0.0])
    return np.degrees(np.sqrt(sideways @ ping.covariance @ sideways)) / np.hypot(
        *ping.direction[:2]
    )


@pytest.mark.parametrize("frequency", SECTIONS)
def test_pings_from_all_around(frequency):
    around = np.arange(-180.0, 180.0, 15.0)
    signal = silence(0.25 * len(around) + 0.5)
    for k, from_ in enumerate(around):
        add_ping(signal, 0.3 + 0.25 * k, from_, frequency + 40.0)
    pings = pings_in(counts(signal), detector(frequency, period=0.25))
    assert len(pings) == len(around)
    assert max(off(ping, from_) for ping, from_ in zip(pings, around, strict=True)) < 0.5
    for k, ping in enumerate(pings):
        assert ping.stamp == pytest.approx(0.3 + 0.25 * k, abs=0.1e-3)
        assert ping.frequency == pytest.approx(frequency + 40.0, abs=5.0)
        assert ping.fit > 0.99


def test_the_blocks_length_changes_nothing():
    signal = silence(3.2)
    for at, from_ in ((0.4, 20.0), (1.3, 100.0), (2.9, -70.0)):
        add_ping(signal, at, from_, 35e3)
    samples = counts(signal)
    expected = pings_in(samples, detector(period=0.5))
    assert len(expected) == 3
    for length in (round(1e-3 * RATE), round(20e-3 * RATE), 7777, len(samples)):
        pings = pings_in(samples, detector(period=0.5), length)
        assert len(pings) == 3
        for ping, same in zip(pings, expected, strict=True):
            assert ping.stamp == pytest.approx(same.stamp, abs=1e-9)
            assert ping.direction == pytest.approx(same.direction, abs=1e-12)
            assert (ping.snr, ping.fit) == pytest.approx((same.snr, same.fit))


@pytest.mark.parametrize("other", [25e3, 30e3, 33e3, 37e3, 40e3])
def test_another_sections_ping_is_not_ours_however_loud(other):
    signal = silence(2.5)
    for at in (0.4, 1.1, 1.8):
        add_ping(signal, at, 50.0, other, amplitude=10000.0)
    using = detector(period=0.5)
    assert pings_in(counts(signal), using) == []
    heard = using.tones()
    assert len(heard) == 1 and heard[0].frequency == pytest.approx(other, abs=100.0)
    assert heard[0].period == pytest.approx(0.7, abs=0.01)


def test_ours_is_heard_between_theirs():
    signal = silence(2.5)
    add_ping(signal, 1.0, 50.0, 33e3, amplitude=10000.0)
    add_ping(signal, 1.5, -20.0, 35e3)
    add_ping(signal, 2.0, 50.0, 37e3, amplitude=10000.0)
    pings = pings_in(counts(signal), detector())
    assert [round(ping.stamp, 2) for ping in pings] == [1.5]
    assert off(pings[0], -20.0) < 0.5


@pytest.mark.parametrize("length", [1, 20, 200, 1000], ids=lambda n: f"{n / 200} ms")
def test_clicks_are_not_pings(length):
    signal = silence(2.0)
    rng = np.random.default_rng(1)
    for at in (0.4, 0.8, 1.2, 1.6):
        first = round(at * RATE)
        signal[first : first + length] += 10000.0 * rng.standard_normal((length, 1))
    using = detector(period=0.5)
    assert pings_in(counts(signal), using) == []
    assert using.tones() == []


def test_thrusters_starting_up_are_no_ping_and_do_not_hide_one():
    signal = silence(4.0)
    noise = silence(4.0, noise=150.0, seed=3)
    signal[round(1.0 * RATE) :] += noise[round(1.0 * RATE) :]  # 30 dB more, everywhere at once
    add_ping(signal, 1.5, 65.0, 35e3)
    add_ping(signal, 3.5, 65.0, 35e3)
    using = detector()
    pings = pings_in(counts(signal), using)
    assert [round(ping.stamp, 2) for ping in pings] == [1.5, 3.5]
    assert max(off(ping, 65.0) for ping in pings) < 5.0
    assert not using.rejected


def test_a_louder_echo_changes_neither_the_direction_nor_the_count():
    signal = silence(4.0)
    for at in (0.4, 2.4):
        add_ping(signal, at, 30.0, 40e3)
        add_ping(signal, at + 0.015, 140.0, 40e3, amplitude=2000.0)
        add_ping(signal, at + 0.35, -80.0, 40e3, amplitude=800.0)
    pings = pings_in(counts(signal), detector(40e3))
    assert [round(ping.stamp, 2) for ping in pings] == [0.4, 2.4]
    assert max(off(ping, 30.0) for ping in pings) < 0.5


def test_lost_samples_start_it_afresh():
    signal = silence(3.0)
    add_ping(signal, 0.5, 10.0, 35e3)
    add_ping(signal, 1.4, 10.0, 35e3)  # over the end of what is lost
    add_ping(signal, 2.5, 10.0, 35e3)
    using = detector(period=0.5)
    kept = [block for block in blocks(counts(signal)) if not 1.3 < block.stamp < 1.4]
    pings = [ping for block in kept for ping in using.push(block)]
    assert [round(ping.stamp, 1) for ping in pings] == [0.5, 2.5]
    assert (using.gaps, using.lost) == (1, 10000)


def test_a_restarted_driver_counts_its_samples_from_the_start():
    signal = silence(2.0)
    add_ping(signal, 0.5, 10.0, 35e3)
    add_ping(signal, 1.7, 10.0, 35e3)
    using, first = detector(period=0.5), blocks(counts(signal))
    again = [Block(b.first_sample - 200000, b.stamp, RATE, b.samples) for b in first[20:]]
    pings = [ping for block in (*first[:20], *again) for ping in using.push(block)]
    assert [round(ping.stamp, 1) for ping in pings] == [0.5, 1.7]
    assert (using.gaps, using.lost) == (1, 0)


def test_pings_are_stamped_by_their_own_block():
    # A converter 50 ppm fast is 45 ms ahead after a quarter of an hour
    signal = silence(1.0)
    add_ping(signal, 0.72, 10.0, 35e3)
    using = detector()
    late = [Block(b.first_sample, b.stamp + 0.045 * (b.stamp > 0.5), RATE, b.samples)
            for b in blocks(counts(signal))]  # fmt: skip
    (ping,) = [ping for block in late for ping in using.push(block)]
    assert ping.stamp == pytest.approx(0.765, abs=0.1e-3)
    assert ping.samples.stamp == pytest.approx(0.763, abs=0.1e-3)


def broken(channel: int, how: str) -> np.ndarray:
    signal = silence(1.5)
    add_ping(signal, 0.5, 75.0, 35e3)
    if how == "dead":
        signal[:, channel] = 0.0
    elif how == "unplugged":
        signal[:, channel] = silence(1.5, seed=9)[:, channel]
    elif how == "noisy":
        signal[:, channel] = silence(1.5, noise=500.0, seed=9)[:, channel]
    elif how == "offset":
        signal[:, channel] += 9000.0
    return signal


@pytest.mark.parametrize("how", ["dead", "unplugged", "noisy", "offset"])
@pytest.mark.parametrize("channel", [0, 2])
def test_one_broken_channel_is_done_without(channel, how):
    using = detector()
    (ping,) = pings_in(counts(broken(channel, how)), using)
    assert off(ping, 75.0) < 1.0
    if how in ("dead", "noisy"):
        assert (~using.live).nonzero()[0].tolist() == [channel]
    if how != "offset":
        # Each phase is against channel 0's
        lost = range(4) if channel == 0 else [channel]
        assert np.flatnonzero(np.isnan(ping.phases)).tolist() == list(lost)


@pytest.mark.parametrize("dead", [[1, 2], [0, 1, 3]])
def test_two_channels_or_fewer_give_no_direction(dead):
    signal = broken(dead[0], "dead")
    signal[:, dead] = 0.0
    using = detector()
    assert pings_in(counts(signal), using) == []
    assert (~using.live).nonzero()[0].tolist() == dead
    assert using.rejected == {"too few hydrophones": 1} and using.refused == "too few hydrophones"


def test_an_inverted_channel_is_told_by_the_fit():
    signal = silence(1.0)
    add_ping(signal, 0.5, 75.0, 35e3)
    signal[:, 1] *= -1.0
    using = detector(period=0.5)
    (ping,) = pings_in(counts(signal), using)
    # Nothing to go by, but `calibrate` can tell from its phases which
    assert ping.fit < 0.8 and np.isfinite(ping.phases).all()
    assert "swapped or inverted" in using.refused and list(using.fits) == [ping.fit]
    # That is no news for ever
    later = [Block(b.first_sample + 200000, b.stamp, RATE, b.samples * 0) for b in blocks(signal)]
    for k in range(3):
        for block in later:
            using.push(Block(block.first_sample + 200000 * k, 0.0, RATE, block.samples))
    assert using.refused == "" and sum(using.rejected.values()) == 1


@pytest.mark.parametrize("later", [1.5e-3, 15e-3], ids=["in it", "after it"])
def test_the_echo_of_a_useless_ping_is_not_taken_for_one(later):
    signal = silence(1.0)
    add_ping(signal, 0.4, 75.0, 35e3)
    signal[:, 1] *= -1.0
    # Both of these are one clean wave
    add_ping(signal, 0.4 + later, -60.0, 35e3, amplitude=3500.0)
    add_ping(signal, 0.6, 20.0, 35e3)
    using = detector(period=0.5)
    useless, ping = pings_in(counts(signal), using)
    assert useless.stamp == pytest.approx(0.4, abs=1e-3) and useless.fit < MIN_FIT
    assert ping.stamp == pytest.approx(0.6, abs=1e-3) and off(ping, 20.0) < 0.5
    assert list(using.rejected.values()) == [1] and using.refused == ""


def test_swapped_neighbours_show_in_the_fits_and_the_covariances():
    signal = silence(10.5)
    for k in range(20):
        add_ping(signal, 0.4 + 0.5 * k, 18.0 * k, 35e3)
    using = detector(period=0.5, calibrated=True)
    pings = pings_in(counts(signal), using)
    assert np.median(using.fits) > 0.99 and max(map(claimed, pings)) < 3.5
    using = detector(period=0.5, calibrated=True)
    pings = pings_in(counts(signal[:, [1, 0, 2, 3]]), using)
    assert len(pings) == 20 and np.median(using.fits) < 0.9
    errors = [(off(p, 36.0 * (p.stamp - 0.4)), claimed(p)) for p in pings if p.fit >= MIN_FIT]
    assert len(errors) >= 5 and max(errors)[0] > 10.0
    assert all(error < 3.0 * sigma for error, sigma in errors)


def test_clipped_pings_keep_their_direction():
    signal = silence(1.0)
    add_ping(signal, 0.5, -130.0, 35e3, amplitude=1e6)
    using = detector()
    (ping,) = pings_in(counts(signal), using)
    assert off(ping, -130.0) < 2.0
    assert (using.clipped > 500).all()


def test_silence_is_no_ping():
    using = detector()
    assert pings_in(np.zeros((round(2.0 * RATE), 4), dtype=np.int16), using) == []
    assert using.silent and using.tones() == []
    using = detector()
    assert pings_in(counts(silence(5.0)), using) == []
    assert not using.silent and not using.rejected


def test_weak_pings_are_as_far_off_as_they_say():
    noise = 700.0  # 10 dB below pings of 1000 in 10 kHz
    normalized = []
    for seed in range(4):
        signal = silence(5.3, noise, seed)
        for k in range(10):
            add_ping(signal, 0.3 + 0.5 * k, 36.0 * k, 35e3)
        pings = pings_in(counts(signal), detector(period=0.5))
        assert len(pings) >= 9
        for ping in pings:
            true = 36.0 * round((ping.stamp - 0.3) / 0.5)
            normalized.append(off(ping, true) / claimed(ping))
    assert np.mean(np.square(normalized)) < 1.5
    assert np.mean(np.array(normalized) < 3.0) > 0.95


def test_the_hum_of_the_escs_does_not_hide_a_ping():
    signal = silence(1.5)
    t = np.arange(len(signal)) / RATE
    signal += 1000.0 * np.cos(2.0 * np.pi * 24e3 * t[:, None] + [0.0, 1.0, 2.5, 4.0])
    add_ping(signal, 1.0, 60.0, 30e3)
    (ping,) = pings_in(counts(signal), detector(30e3))
    assert off(ping, 60.0) < 3.0


def test_what_else_is_heard_is_listed_with_its_period():
    signal = silence(6.0)
    for k in range(3):
        add_ping(signal, 0.3 + 2.0 * k, 0.0, 30e3, amplitude=3000.0)
        add_ping(signal, 0.8 + 2.0 * k, 90.0, 25e3)
    add_ping(signal, 5.7, 0.0, 40e3, amplitude=300.0)
    using = detector()
    pings_in(counts(signal), using)
    tones = using.tones()
    assert [round(tone.frequency, -3) for tone in tones] == [30e3, 25e3, 40e3]
    assert tones[0].snr == pytest.approx(tones[1].snr + 9.5, abs=1.0)
    assert [tone.period for tone in tones[:2]] == pytest.approx([2.0, 2.0], abs=0.01)
    assert np.isnan(tones[2].period)


def test_blocks_that_do_not_fit_are_refused():
    using, samples = detector(), np.zeros((1000, 4), dtype=np.int16)
    with pytest.raises(ValueError, match="3 channels for 4 hydrophones"):
        using.push(Block(0, 0.0, RATE, samples[:, :3]))
    with pytest.raises(ValueError, match="cannot carry"):
        using.push(Block(0, 0.0, 48e3, samples))
    using.push(Block(0, 0.0, RATE, samples))
    using.push(Block(1000, 0.0, RATE * 1.0001, samples))  # a driver that measures its rate
    assert using.gaps == 0


@pytest.mark.parametrize("rate", [96e3, 153061.0, 250e3])
def test_other_sample_rates(rate):
    t = np.arange(round(0.7 * rate)) / rate
    direction = np.array([np.cos(0.5), np.sin(0.5), 0.0])
    ping = 1000.0 * (t > 0.5) * (t < 0.504)
    phases = 2.0 * np.pi * 40e3 * t[:, None] + ARRAY.phases(direction, 40e3)
    noise = 4.0 * np.random.default_rng(0).standard_normal((len(t), 4))
    samples = counts(ping[:, None] * np.cos(phases) + noise)
    (heard,) = detector(40e3).push(Block(0, 0.0, rate, samples))
    assert np.degrees(0.5) == pytest.approx(azimuth(heard), abs=0.5)
    assert heard.stamp == pytest.approx(0.5, abs=0.1e-3)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"frequency": 18e3}, "18000 Hz is not a pinger's"),
        ({"frequency": np.nan}, "nan Hz"),
        ({"others": (30e3, 5.0)}, "5 Hz is not a pinger's"),
        ({"period": 0.0}, "0 s is not a pinger's period"),
    ],
)
def test_settings_are_checked(options, reason):
    with pytest.raises(ValueError, match=reason):
        detector(**options)


def test_an_array_too_wide_for_any_section_is_refused():
    wide = Array(np.multiply(SQUARE, 20.0 / 15.0))
    Detector(wide, 25e3, others=(30e3,))
    with pytest.raises(ValueError, match=r"40\.0 kHz"):
        Detector(wide, 25e3, others=SECTIONS)


@pytest.mark.parametrize(
    ("others", "expected"),
    [
        ((), 0.2e-3),
        (SECTIONS, 0.2e-3),
        ((33e3,), 0.5e-3),
        ((32e3, 40e3), 1.0 / 3e3),
        ((34e3, 40e3), 0.2e-3),  # 34 kHz can only be last year's
    ],
)
def test_the_average_does_not_hear_the_nearest_section(others, expected):
    assert averaging_time(35e3, others) == pytest.approx(expected)
