import numpy as np
import pytest

from sub_acoustics.array import ALIKE, Array

FREQUENCIES = (25e3, 30e3, 35e3, 40e3)


def square(side: float) -> np.ndarray:
    return side / 2.0 * np.array([[1, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]])


TETRAHEDRON = 0.015 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
# Of the public recording from the 2019 competition
WIDE = 0.02286 * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0]])


def towards(azimuth: float, elevation: float) -> np.ndarray:
    level = np.cos(elevation)
    return np.array([level * np.cos(azimuth), level * np.sin(azimuth), np.sin(elevation)])


def wave(array: Array, direction, frequency: float, errors=0.0) -> np.ndarray:
    """The channels' covariance for a plane wave from ``direction``."""
    phases = array.phases(np.asarray(direction), frequency) + array.offsets + errors
    # Neither the common phase nor the levels say anything
    envelope = np.arange(1.0, len(array) + 1.0) * np.exp(1j * (phases + 0.7))
    return np.outer(envelope, envelope.conj())


def degrees_apart(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


@pytest.mark.parametrize("frequency", FREQUENCIES)
@pytest.mark.parametrize(
    ("positions", "elevations"),
    [
        (square(0.015), (-3, -25, -70)),
        (square(0.015)[:3], (-3, -25, -70)),
        (TETRAHEDRON, (-70, -3, 40)),
    ],
    ids=["square", "one short", "tetrahedron"],
)
def test_a_plane_wave_is_heard_from_where_it_comes(positions, elevations, frequency):
    array = Array(positions, offsets=0.5 * np.arange(len(positions)))
    for azimuth in np.radians(np.arange(-180, 180, 15)):
        for elevation in np.radians(elevations):
            source = towards(azimuth, elevation)
            direction, fit = array.direction(wave(array, source, frequency), frequency)
            assert degrees_apart(direction, source) < 0.1
            assert fit == pytest.approx(1.0)


def test_a_flat_array_takes_the_pinger_to_be_below_it():
    array = Array(square(0.015))
    above = towards(1.0, 0.4)
    direction, _ = array.direction(wave(array, above, 30e3), 30e3)
    assert direction == pytest.approx(above * [1, 1, -1], abs=1e-6)


def test_fit_tells_one_wave_from_none():
    array = Array(square(0.015))
    inverted = np.array([0.0, np.pi, 0.0, 0.0])
    _, fit = array.direction(wave(array, towards(0.3, -0.1), 35e3, inverted), 35e3)
    assert fit < 0.8


@pytest.mark.parametrize("side", [0.012, 0.015, 0.0178])
def test_arrays_within_half_a_wavelength_are_accepted(side):
    for frequency in FREQUENCIES:
        Array(square(side)).check(frequency)


@pytest.mark.parametrize(
    ("positions", "frequency"),
    [(square(0.02), 40e3), (WIDE, 35e3), (WIDE, 40e3), (square(0.07), 25e3)],
    ids=["20 mm", "2019 at 35 kHz", "2019 at 40 kHz", "70 mm"],
)
def test_arrays_that_confuse_directions_are_refused(positions, frequency):
    array = Array(positions)
    assert array.ambiguity(frequency) >= ALIKE
    with pytest.raises(ValueError, match="closer than half a wavelength"):
        array.check(frequency)


@pytest.mark.parametrize(
    ("positions", "reason"),
    [
        (square(0.015)[:2], "3 hydrophones, not 2"),
        ([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]], "one line"),
        (square(0.015)[:, [0, 2, 1]], "must lie level"),
        ([[0, 0], [1, 0], [0, 1]], "x, y, z"),
        (square(np.nan), "finite"),
        (square(15.0), "21.2132 m apart, .* metres"),
    ],
)
def test_what_gives_no_direction_is_refused(positions, reason):
    with pytest.raises(ValueError, match=reason):
        Array(positions)


def test_offsets_and_the_speed_of_sound_are_checked():
    with pytest.raises(ValueError, match="4 hydrophones but 3 offsets"):
        Array(square(0.015), offsets=np.zeros(3))
    with pytest.raises(ValueError, match="speed of sound"):
        Array(square(0.015), sound_speed=0.0)


@pytest.mark.parametrize("positions", [square(0.015), square(0.015)[:3]], ids=["square", "three"])
def test_the_azimuth_scatters_as_much_as_its_covariance_says(positions):
    array, rng = Array(positions), np.random.default_rng(1)
    source, sigma = towards(0.6, -0.5), 0.05
    off = []
    for _ in range(400):
        errors = sigma * rng.standard_normal(len(array))
        found, _ = array.direction(wave(array, source, 35e3, errors), 35e3)
        off.append(np.arctan2(found[1], found[0]) - 0.6)
    sideways = np.array([-np.sin(0.6), np.cos(0.6), 0.0])
    claimed = array.direction_covariance(source, 35e3, sigma, azimuth_floor=0.0)
    variance = sideways @ claimed @ sideways / np.cos(0.5) ** 2
    assert np.std(off) == pytest.approx(np.sqrt(variance), rel=0.15)


def test_the_covariance_never_claims_what_a_pool_does_not_give():
    array = Array(square(0.015))
    for elevation in (-0.02, -0.3, -1.2, -np.pi / 2):
        source = towards(0.0, elevation)
        covariance = array.direction_covariance(source, 40e3, 1e-3, np.radians(5.0))
        assert np.isfinite(covariance).all()
        assert np.linalg.eigvalsh(covariance).min() > -1e-12
        across = np.cos(elevation)
        assert np.sqrt(covariance[1, 1]) >= 0.999 * np.radians(5.0) * across
        assert covariance @ source == pytest.approx(np.zeros(3), abs=1e-9)  # it stays a unit vector
    assert np.sqrt(covariance[0, 0]) == pytest.approx(0.08)
