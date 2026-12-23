"""The hydrophone channels' own phases: measured from a turn on the spot, and kept in a file by
frequency. No ROS here."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from sub_acoustics.locator import wrap

MIN_PINGS = 8
MAX_GAP = np.pi / 2.0  # [rad] between neighbouring headings
MAX_SWING = 5.0  # [rad] of a phase over the turn: hydrophones 30 mm apart at 40 kHz
MAX_RESIDUAL = 0.5  # [rad]
NEAREST = 1000.0  # [Hz] to use the offsets of another frequency

HEADER = """\
# Each hydrophone channel's own phase against channel 0's [rad], by frequency [Hz].
# Written by `ros2 run sub_acoustics calibrate`.
"""


@dataclass(frozen=True)
class Calibration:
    offsets: np.ndarray  # [rad] of each channel against the first
    # How far each phase follows the heading: by real * cos(heading) + imag * sin(heading)
    swing: np.ndarray
    residual: float  # [rad] rms
    used: np.ndarray  # which pings


def fit(phases: np.ndarray, headings: np.ndarray) -> Calibration:
    """From ``(pings, channels)`` phases against channel 0 and the array's headings [rad] in odom.

    On a turn on the spot each hydrophone comes nearer to the pinger and goes away again: its phase
    is a sine of the heading, and what stays is the channel's own. Each channel is fitted by itself,
    without the array's drawing, so that `compare` can tell whether they agree.

    Raises ValueError if the pings do not settle it."""
    if len(headings) < MIN_PINGS:
        raise ValueError(f"{len(headings)} pings heard by every hydrophone: {MIN_PINGS} are needed")
    around = np.sort(np.remainder(headings, 2.0 * np.pi))
    if (gap := np.diff(around, append=around[0] + 2.0 * np.pi).max()) > MAX_GAP:
        raise ValueError(f"no pings over {np.degrees(gap):.0f} degrees of the turn")
    turn = np.stack([np.ones(len(headings)), np.cos(headings), np.sin(headings)], axis=1)
    # Phases come wrapped, so the first guess is by trial
    steps = np.arange(-MAX_SWING, MAX_SWING + 0.1, 0.4)
    tried = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
    left = np.exp(1j * (phases.T[:, None] - tried @ turn[:, 1:].T)).mean(axis=2)
    best = np.abs(left).argmax(axis=1)
    own = np.angle(left[np.arange(len(best)), best])
    found = np.concatenate([own[:, None], tried[best]], axis=1).T
    for _ in range(5):
        off = wrap(phases - turn @ found)
        worst = np.abs(off).max(axis=1)
        used = worst < max(3.0 * np.median(worst), 0.2)  # the others are echoes
        found += np.linalg.lstsq(turn[used], off[used], rcond=None)[0]
    residual = float(np.sqrt((wrap(phases - turn @ found)[used, 1:] ** 2).mean()))
    if residual > MAX_RESIDUAL:
        raise ValueError(f"the phases do not follow the heading: {residual:.1f} rad off")
    return Calibration(wrap(found[0]), found[1] + 1j * found[2], residual, used)


def compare(calibration: Calibration, positions: np.ndarray) -> tuple[float, np.ndarray]:
    """The pinger's azimuth [rad] in odom, and how far [m] each hydrophone seems to be from its
    place in ``positions``. The array's mount turns the first and leaves the second."""
    if len(positions) != len(calibration.offsets):
        raise ValueError(f"{len(calibration.offsets)} channels but {len(positions)} hydrophones")
    place = positions[:, 0] + 1j * positions[:, 1]
    place = place - place[0]
    # From an azimuth a, swing = k exp(ja) place* for hydrophones that are where they are drawn
    towards = (calibration.swing * place).sum() / (np.abs(place) ** 2).sum()
    return float(np.angle(towards)), np.abs((calibration.swing / towards).conj() - place)


def read_offsets(path: Path) -> dict[float, np.ndarray]:
    """By frequency [Hz]. Raises ValueError naming what is wrong with the file."""
    try:
        offsets = {
            float(frequency): np.array(channels, dtype=float)
            for frequency, channels in (yaml.safe_load(path.read_text()) or {}).items()
        }
    except (OSError, AttributeError, TypeError, ValueError, yaml.YAMLError) as e:
        raise ValueError(f"calibration {path}: {e}") from e
    if any(o.ndim != 1 or not np.isfinite(o).all() for o in offsets.values()):
        raise ValueError(f"calibration {path}: must be a list of phases for each frequency")
    return offsets


def load_offsets(path: str, frequency: float, channels: int) -> np.ndarray | None:
    """The channels' phases [rad] at ``frequency`` [Hz], or None if it was not calibrated there.
    ``path`` is from the workspace's root if relative."""
    file = Path(os.environ.get("PIXI_PROJECT_ROOT", "."), os.path.expanduser(path))
    offsets = read_offsets(file)
    nearest = min(offsets, key=lambda f: abs(f - frequency), default=None)
    if nearest is None or abs(nearest - frequency) > NEAREST:
        return None
    if len(offsets[nearest]) != channels:
        raise ValueError(f"calibration {file}: {len(offsets[nearest])} channels, not {channels}")
    return offsets[nearest]


def write_offsets(path: Path, offsets: Mapping[float, np.ndarray]) -> None:
    lines = (
        f"{frequency:.0f}: [{', '.join(f'{o:.3f}' for o in offsets[frequency])}]\n"
        for frequency in sorted(offsets)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "".join(lines))
