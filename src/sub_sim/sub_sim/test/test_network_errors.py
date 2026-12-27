"""How wrong the simulated networks are, against the numbers that the conditions give for it. All
from a lens 2 m in front of the torpedo board, unless it says so."""

import math
from dataclasses import replace

import numpy as np
import pytest
from pilot import GAME, VEHICLE

from sub_sim.randomize_locs import nominal_truth
from sub_sim.simulated_detector import (
    QUALITIES,
    Camera,
    SimulatedDetector,
    finds_configured,
    finds_nothing,
)
from sub_sim.truth import at
from sub_vision.detector import Class
from sub_vision.models import Spec

FRONT = Camera.of(VEHICLE, "front")
PERFECT = QUALITIES["perfect"]
COURSE = nominal_truth("D1")
PLACES = COURSE.named(GAME)
TRUTH = replace(COURSE, props=[*COURSE.of("torpedo"), *COURSE.of("gate")])  # it is faster
AT_A_WALL = at(0.0, 9.5, -1.0, math.pi / 2)  # with nothing to see


def look(
    quality=PERFECT, away=2.0, seconds=160.0, every=0.5, turning=0.0, seed=0, finds=None, there=None
):
    """What is found in each frame; `every` [s] is the time between two."""
    detector = SimulatedDetector(TRUTH, GAME, quality, seed, finds)
    lens = PLACES["torpedo_board"] @ at(-away, 0.0)
    vehicle = there or lens @ VEHICLE.pose("front_camera_link").inverse()
    times = np.arange(0.0, seconds, every)
    return [detector.detect(FRONT, vehicle, t, turning) for t in times]


def count(label: str, frames: list) -> np.ndarray:
    """How often each frame has it."""
    return np.array([sum(d.label == label for d in frame) for frame in frames])


def test_boxes_are_off_by_as_much_as_is_said_and_half_of_that_stays_for_the_whole_run():
    """By pixels, or by a share of what is large; and the same for the same seed."""

    def boxes(quality, seed=0) -> list:
        frames = look(quality, seconds=1200.0, every=900.0, seed=seed)
        return [d.box for frame in frames for d in frame if d.label == "torpedo_board"]

    noisy = replace(PERFECT, pixels=1.0, fraction=0.01)
    exact = boxes(PERFECT)[0]
    off = np.array([boxes(noisy, seed) for seed in range(80)]) - exact
    assert off.std() == pytest.approx(0.01 * FRONT.focal * 0.6 / 2.0, rel=0.15)
    assert abs(off.mean()) < 0.6
    assert np.corrcoef(off[:, 0].ravel(), off[:, 1].ravel())[0, 1] == pytest.approx(0.5, abs=0.13)
    assert np.array_equal(boxes(noisy, 3) - exact, off[3])


KNOWN = {"opening": ((1.5, 0.2), (3.0, 0.7))}


@pytest.mark.parametrize(
    "quality, how, label, share",
    [
        ({"recall": 0.6}, {}, "torpedo_board", 0.6),
        ({"lost": 0.3}, {}, "torpedo_board", 0.7),
        # In water that leaves 4 m of 8
        ({"clarity": 0.5}, {"away": 4.2, "seconds": 5.0}, "torpedo_board", 0.0),
        # So fast that things smear over 12 pixels in the exposure of 10 ms
        ({"pixels": 1.0}, {"turning": 12 / 0.010 / FRONT.focal}, "torpedo_board", 1 / math.e),
        # What is known of a label, by its distance
        ({"recall": 0.0, "front": KNOWN}, {"away": 2.0}, "opening", 4 * 0.7),
        ({"recall": 0.0, "front": KNOWN}, {"away": 3.3, "seconds": 5.0}, "opening", 0.0),
    ],
)
def test_a_thing_is_found_as_often_as_is_said(quality, how, label, share):
    found = count(label, look(replace(PERFECT, **quality), **how))
    assert found.mean() == pytest.approx(share, abs=0.1 * max(1.0, share))


def test_the_other_roles_picture_is_seen_for_a_while():
    """In place of the right one, more often the farther away it is; and the gate's legs and divider
    for a slalom's poles."""
    chance = 0.1 * (1 + 4 * 2 / 7)  # at 2 m of 7
    fires = count("fire", look(replace(PERFECT, mistaken=0.1), seconds=320.0))
    assert np.mean(fires != 1) == pytest.approx(2 * chance * (1 - chance), abs=0.1)
    assert np.count_nonzero(np.diff(fires)) <= 160  # it changes every 2 s at most

    before_the_gate = PLACES["gate"] @ at(-4.0, 0.0, -0.8)
    poles = [
        count("red_pole", look(quality, seconds=0.1, there=before_the_gate))[0]
        for quality in (PERFECT, replace(PERFECT, mistaken=1e-9))
    ]
    assert poles[1] == poles[0] + 3


def test_things_are_found_that_are_not_there_each_in_one_frame():
    """60 a minute, of which some are out of the image."""
    frames = look(replace(PERFECT, ghosts=60.0), seconds=640.0, there=AT_A_WALL)
    found = [d for frame in frames for d in frame]
    assert 320 < len(found) < 720
    assert len({tuple(d.box) for d in found}) == len(found)
    assert all(0.5 <= d.score < 0.7 for d in found)


def test_only_what_the_networks_know_is_found():
    networks = (
        Spec("a", ("front",), (Class("g", "torpedo_board", 0.5),), keypoints=True),
        Spec("b", ("front", "down"), (Class("f", "fire", 0.5), Class("x", None, 0.5))),
        Spec("c", ("down",), (Class("p", "path", 0.5),)),
    )
    finds = finds_configured(networks)
    assert finds["down"] == {"fire": False, "path": True}  # sub_vision finds the path's corners
    [frame] = look(finds=finds, seconds=0.1)
    found = {d.label: d.keypoints is not None for d in frame}
    assert found == {"torpedo_board": True, "fire": False}
    assert not any(look(replace(PERFECT, ghosts=600.0), finds=finds_nothing(), seconds=5.0))
