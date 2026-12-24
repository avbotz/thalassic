"""What the networks are taught to put a box around, beside what the simulator's stand-in for them
does: whoever tunes sub_vision in the simulator tunes it for the boxes that a network will give."""

import math

import numpy as np
import props
import pytest

pytest.importorskip("jinja2")

from sub_description.game import load_game
from sub_description.vehicle import load_vehicle
from sub_sim.simulated_detector import ON, Camera
from sub_sim.truth import BOARD_HEIGHT, Placed

GAME, EXACT, VEHICLE = load_game(), props.Exact(), load_vehicle("marlin_v3")
PANELS = tuple(
    np.mean([GAME.gate_keypoints[f"{side}_panel_{corner}"][1] for corner in props.CORNERS])
    for side in ("left", "right")
)
FRONT = [((-2.5, 0.0, 0.1), 0.0), ((-2.5, 1.2, -0.1), -0.4)]  # where from, and which way
INSIDE = [((0.0, 0.1, -0.6), turn) for turn in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)]
ABOVE = [((0.05, 0.0, 1.4), turn) for turn in (0.0, math.pi / 4.0)]
# By the simulator's kind of prop: training's, the simulator's arguments, how much lower its origin
# is, the camera, and its places from training's
CASES = {
    "gate": (props.gate(GAME, "SURVEY", EXACT, PANELS), "gate.obj", 0.0, "front", FRONT),
    "slalom": (props.slalom(GAME, EXACT, 0.9), "", 0.0, "front", FRONT),
    "path": (props.path(GAME, EXACT), "", GAME.props["path"]["height"], "down", ABOVE),
    "bin": (props.bins(GAME, EXACT, printed=1.0), "", 0.0, "down", ABOVE),
    "torpedo": (
        props.torpedo_board(GAME, "v1", EXACT),
        "torpboard_v1.obj",
        BOARD_HEIGHT,
        "front",
        FRONT,
    ),
    "octagon": (props.octagon(GAME, EXACT), "", 0.0, "front", INSIDE),
    "table": (
        props.table(GAME, EXACT, objects=False),
        "",
        GAME.props["table"]["height"],
        "down",
        ABOVE,
    ),
}


def box(camera: Camera, place, turn: float, outline: np.ndarray) -> np.ndarray | None:
    """Around an outline, from a camera that is turned so and looks ahead or straight down."""
    c, s = math.cos(turn), math.sin(turn)
    axes = [(s, -c, 0.0), (0.0, 0.0, -1.0), (c, s, 0.0)]  # its x to the right, y down and z ahead
    if camera.name == "down":
        axes = [(s, -c, 0.0), (-c, -s, 0.0), (0.0, 0.0, -1.0)]
    seen = (outline - place) @ np.transpose(axes)
    if seen[:, 2].min() < 0.15:
        return None
    pixels = camera.focal * seen[:, :2] / seen[:, 2:]
    return np.array([pixels.min(axis=0), pixels.max(axis=0)])


@pytest.mark.parametrize("kind", CASES)
def test_the_simulator_boxes_what_the_networks_learn_to(kind):
    prop, file, lower, name, places = CASES[kind]
    camera, compared = Camera.of(VEHICLE, name), set()
    simulated = ON[kind](Placed(kind, "", file, 0.0, 0.0, 0.0, 0.0, {"visual": "gate.obj"}), GAME)
    for place, turn in places:
        theirs = [
            (thing.label, found)
            for thing in simulated
            if not thing.mistake
            and (found := box(camera, place, turn, thing.outline - (0.0, 0.0, lower))) is not None
        ]
        for thing in prop.things:
            # A network sees a crate's walls, too, which the simulator leaves out
            taught = box(camera, place, turn, thing.outline)
            if taught is None or thing.label == "crate":
                continue
            middle, size = taught.mean(axis=0), np.ptp(taught, axis=0)
            same = [found for label, found in theirs if label == thing.label]
            there = min(same, key=lambda found: np.abs(found.mean(axis=0) - middle).sum())
            ratio = np.ptp(there, axis=0) / size
            # Seen edge on a pole is a few pixels wide
            assert (np.abs(ratio - 1.0) < 0.15 + 3.0 / size).all(), (thing.label, turn, ratio)
            assert (np.abs(there.mean(axis=0) - middle) < 0.2 * size + 2.0).all(), thing.label
            compared.add(thing.label)
    assert compared == {thing.label for thing in prop.things} - {"crate"}
