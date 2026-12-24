"""How well each prop is measured on the approaches that missions fly, with detections that are off
by the same all the way in, missing and false ones, and the next course's props in view; and whether
the covariances say so."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from bench import GAME, NEIGHBOUR, Bench, Course, Noise, error, near, waypoints

from sub_vision.perception import Perception
from sub_vision.pose import apart

SEEDS = 5


@dataclass(frozen=True)
class Approach:
    """Waypoints from which ``props`` are measured, and what to expect at their end: the median and
    95th percentile errors sideways [m] and of the yaw [deg], if it is known how they are turned."""

    way: tuple
    props: tuple[str, ...]
    xy: tuple[float, float]
    yaw: tuple[float, float] | None = None
    camera: str = "front"
    speed: float = 0.4
    only: tuple[str, ...] = ()  # the labels that are found, if not all
    hung: tuple[float, float] = (0.0, 0.0)  # the gate's panels, as the bench has it


GATE = waypoints("gate", (-4.8, 0.2), (-2.5, 0.1), z=-1.1)
BINS = waypoints("bins", (-0.9, -0.3), (0.4, -0.2), (0.3, 0.4), (-0.3, 0.3), z=-0.65)
TABLE = waypoints("octagon", (-0.9, 0.0), (0.5, 0.1), (0.0, -0.1), z=-0.6)
INSIDE = waypoints("octagon", *((0.0, 0.0, yaw) for yaw in (-0.5, 3.0, 6.5)), z=-0.5)
BOARD = ("torpedo_board", "opening_SURVEY_large", "opening_SEARCH_small")
IMAGES = tuple(f"image_{role}_{i}" for role in GAME.roles for i in (1, 2))
OBJECTS = tuple(f"object_{role}_{i}" for role in GAME.roles for i in (1, 2))
APPROACHES = {
    "gate from 5 to 2.5 m": Approach(GATE, ("gate",), (0.04, 0.10), (1.5, 3.0)),
    "gate by its pictures": Approach(
        GATE, ("gate",), (0.06, 0.12), (2.0, 4.0), only=tuple(GAME.art["gate"])
    ),
    "gate with its panels 0.78 m to either side": Approach(
        GATE, ("gate",), (0.05, 0.10), (1.5, 3.0), hung=(0.062, 0.09)
    ),
    "gate from the side": Approach(
        waypoints("gate", (-3.6, 2.8, -0.6), (-2.4, 1.6, -0.5)), ("gate",), (0.05, 0.12), (1.5, 3.0)
    ),
    "one side of the gate": Approach(
        waypoints("gate", (-3.7, -2.0), (-2.3, -1.8)), ("gate",), (0.08, 0.20), (5.0, 12.0)
    ),
    "slalom row from 3.5 to 1.2 m": Approach(
        waypoints("slalom_1", (-3.5, 0.6), (-1.2, 0.7)), ("slalom_1",), (0.03, 0.08), (2.0, 5.0)
    ),
    "path marker below": Approach(
        waypoints("path_1", (-0.5, -0.1), (0.7, 0.1), z=-0.6),
        ("path_1",),
        (0.02, 0.04),
        (1.0, 2.0),
        "down",
    ),
    "path marker ahead": Approach(
        waypoints("path_1", (-3.2, -0.1), (-1.8, 0.1)), ("path_1",), (0.10, 0.25), (1.0, 3.0)
    ),
    "bins": Approach(
        BINS,
        tuple(f"bin_{role}_{i}" for role in GAME.roles for i in (1, 2)),
        (0.02, 0.05),
        (2.0, 4.0),
        "down",
        0.3,
    ),
    "board from 5 to 1.5 m": Approach(
        waypoints("torpedo_board", (-4.8, 0.5), (-1.8, 0.05)), BOARD, (0.02, 0.05), (3.0, 7.0)
    ),
    "board at 1 m": Approach(
        waypoints("torpedo_board", (-2.5, 0.1), (-1.35, 0.0)),
        BOARD,
        (0.015, 0.03),
        (2.5, 5.0),
        speed=0.2,
    ),
    "board from the side": Approach(
        waypoints("torpedo_board", (-2.8, 2.3, -0.7), (-1.7, 1.4, -0.7)),
        ("torpedo_board",),
        (0.03, 0.06),
        (2.5, 7.0),
    ),
    "board as last season's model sees it": Approach(
        waypoints("torpedo_board", (-4.8, 0.5), (-1.8, 0.05)),
        ("torpedo_board",),
        (0.02, 0.05),
        (4.0, 9.0),
        only=("fire", "blood", "opening"),
    ),
    "octagon's pictures from inside": Approach(
        INSIDE, ("octagon", *IMAGES), (0.05, 0.12), (4.0, 8.0), speed=1.0
    ),
    "table and objects": Approach(
        TABLE, ("table", "basket_SURVEY", "basket_SEARCH"), (0.03, 0.06), (2.0, 5.0), "down", 0.25
    ),
    "objects on the table": Approach(TABLE, OBJECTS, (0.02, 0.04), None, "down", 0.25),
}


@dataclass
class Result:
    errors: np.ndarray  # (N, 4)
    surprise: np.ndarray  # normalized errors squared, by degree of freedom
    unseen: int
    swapped: int


def measure(approach: Approach, seeds=range(SEEDS), noise: Noise | None = None) -> Result:
    errors, surprise, unseen, swapped = [], [], 0, 0
    for seed in seeds:
        varied = {"survey_left": bool(seed % 2), "layout": ("v1", "v2")[seed % 2]}
        course = Course(seed=seed, hung=approach.hung, **varied)
        others = [
            Course(side=side, seed=seed + 50, layout="v2") for side in (NEIGHBOUR, -NEIGHBOUR)
        ]
        perception = Perception(GAME, gate_within=30.0)
        bench = Bench([course, *others], noise, seed)
        frames = bench.drive(approach.way, 6.0, approach.speed, cameras=(approach.camera,))
        for view, detections, _ in frames:
            if approach.only:
                detections = [d for d in detections if d.label in approach.only]
            perception.process(view, detections)
        props = {p.name: p for p in perception.props()}
        if (gate := props.get("gate")) is not None and "left_panel" in gate.labels:
            swapped += gate.labels["left_panel"] != ("SURVEY" if course.survey_left else "SEARCH")
        if (board := props.get("torpedo_board")) is not None and "layout" in board.labels:
            swapped += board.labels["layout"] != course.layout
        for name in approach.props:
            if name not in props:
                unseen += 1
                continue
            truth = course.props[name].pose
            if name.startswith("bin_"):  # a role's two are numbered as they are found
                either = [course.props[f"{name[:-1]}{i}"].pose for i in (1, 2)]
                truth = min(either, key=lambda t: apart(t, props[name].pose))
            turned = approach.yaw and not name.startswith(("table", "basket", "octagon", "image"))
            axes = [0, 1, 3] if turned else [0, 1]
            errors.append(error(props[name].pose, truth))
            off, covariance = errors[-1][axes], props[name].covariance[np.ix_(axes, axes)]
            surprise.append(off @ np.linalg.solve(covariance, off) / len(axes))
    return Result(np.array(errors).reshape(-1, 4), np.array(surprise), unseen, swapped)


@pytest.mark.parametrize("name", APPROACHES)
def test_accuracy(name):
    approach = APPROACHES[name]
    result = measure(approach)
    assert result.unseen == 0 and result.swapped == 0
    sideways, yaws = np.hypot(*result.errors[:, :2].T), np.degrees(np.abs(result.errors[:, 3]))
    assert np.median(sideways) < approach.xy[0] and np.percentile(sideways, 95) < approach.xy[1]
    assert np.percentile(np.abs(result.errors[:, 2]), 95) < 0.06
    if approach.yaw is not None:
        assert np.median(yaws) < approach.yaw[0] and np.percentile(yaws, 95) < approach.yaw[1]


@pytest.mark.parametrize("tau", [np.inf, 5.0], ids=["constant", "wandering"])
def test_the_covariance_covers_the_error(tau):
    """However many frames there are: what every frame is off by does not average away. The
    normalized error squared is about its degrees of freedom, for detections that are off by the
    same the whole way, and by something else every few seconds, from a camera that is mounted about
    as far off as may be."""
    names = (
        "gate from 5 to 2.5 m",
        "slalom row from 3.5 to 1.2 m",
        "board from 5 to 1.5 m",
        "board from the side",
        "path marker below",
    )
    noise = Noise(tau=tau, false=0.0, tilt=0.6)
    surprise = [measure(APPROACHES[name], range(20, 28), noise).surprise for name in names]
    assert 0.3 < np.mean([s.mean() for s in surprise]) < 1.7
    # A row with one white pole in view also allows for a red one that was misread
    assert all(0.05 < s.mean() < 2.5 for s in surprise)


@pytest.mark.parametrize(
    "name", ["gate from 5 to 2.5 m", "board from 5 to 1.5 m", "board from the side"]
)
def test_networks_worse_than_expected_are_found_out(name):
    """What they find does not fit together, which widens the covariance."""
    noise = Noise(white=5.0, point=6.0, shift=6.0, scale=0.03, false=0.0)
    surprise = measure(APPROACHES[name], range(20, 28), noise).surprise
    assert np.median(surprise) < 1.3 and np.percentile(surprise, 75) < 2.5


@pytest.mark.parametrize("aside", [0.0, 0.3, 0.95], ids=["square on", "nearly", "from the side"])
def test_how_a_board_is_turned_is_never_surer_than_it_is(aside):
    """Square on its width hardly tells, and from the side it looks the same turned the other way:
    with half of its openings and its sheet missed, as last season's network does, neither may seem
    known before it is."""
    noise, off = Noise(white=4.0, point=4.0, shift=3.0, scale=0.02, miss=0.5, false=0.0), []
    for seed in range(12):
        course, perception = Course(seed=seed, layout=("v1", "v2")[seed % 2]), Perception(GAME)
        way = [
            near("torpedo_board", -r * np.cos(aside), r * np.sin(aside), -aside) for r in (4.4, 2.6)
        ]
        truth = course.props["torpedo_board"].pose
        for view, detections, _ in Bench([course], noise, seed).drive(way, 6.0, 0.5):
            perception.process(
                view, [d for d in detections if d.label in ("opening", "torpedo_board")]
            )
            for prop in perception.props():
                if prop.name == "torpedo_board":
                    sigma = np.sqrt(prop.covariance[3, 3])
                    off.append(abs(error(prop.pose, truth)[3]) / sigma)
    assert len(off) > 100 and max(off) < 4.0 and np.mean(np.square(off)) < 2.5


def test_a_still_view_does_not_get_surer_with_time():
    """The detector's 10 pixels are the same in the first frame and in the thousandth."""
    course, still = Course(seed=1), near("torpedo_board", -2.4, 0.0)
    noise, surprise = Noise(shift=10.0, point=0.0, miss=0.0, false=0.0), []
    for seed, seconds in enumerate((60.0, *[4.0] * 7)):
        perception, sigma = Perception(GAME), {}
        for view, detections, _ in Bench([course], noise, seed).drive(
            [still, (*still, seconds)], rate=4.0
        ):
            perception.process(view, detections)
            if props := {p.name: p for p in perception.props()}:
                sigma[view.stamp] = np.sqrt(np.diag(props["torpedo_board"].covariance))
        first, *_, last = sigma.values()
        assert (last > 0.6 * first).all()
        off = error(props["torpedo_board"].pose, course.props["torpedo_board"].pose)
        surprise.append(off @ np.linalg.solve(props["torpedo_board"].covariance, off) / 4.0)
    assert np.mean(surprise) < 3.0
