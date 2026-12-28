from __future__ import annotations

import math
import random
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from jinja2 import StrictUndefined, Template

from sub_description.game import DEFAULT_GAME
from sub_sim.courses import Area, Course, Spot, load_course
from sub_sim.truth import EXACT, PINGER_TASKS, Errors, Placed, Truth

PINGERS = ("off", "random")
START_DEPTH = 0.25  # [m]
OCTAGON_JITTER = 0.05  # [m]
# [m], ahead and to the left
FROM_THE_BOARD = (-0.3, -0.55)
FROM_THE_TABLE = (0.0, -0.75)


class NoChance(random.Random):
    def uniform(self, a, b):
        return (a + b) / 2

    def choice(self, seq):
        return seq[0]


class Placer:
    """The order of the draws makes a seed its course."""

    def __init__(self, rng: random.Random, limits: dict[str, float], appearance: float):
        self.placed: list[Placed] = []
        self._rng = rng
        self._limits = limits
        self._appearance = appearance
        path = Path(get_package_share_directory("sub_sim")) / "config" / "props.yaml"
        props = yaml.safe_load(path.read_text())
        self._kinds, self._objects = props["kinds"], props["objects"]
        self._light, self._print = props["light"], props["print"]

    def draw_light(self) -> dict[str, float]:
        return {name: self._vary(**between) for name, between in self._light.items()}

    def place_course(self, course: Course, errors: Errors) -> None:
        for name, area in course.areas.items():
            if name == course.area:
                area = _off_the_map(area, errors)
                self._place_area(name, area, objects=True, posts=course.measured)
            else:
                self._place_area(name, area, objects=False, posts=False)

    def _place_area(self, name: str, area: Area, objects: bool, posts: bool) -> None:
        octagon = area.octagon and self._near(area.octagon, OCTAGON_JITTER)
        self._place(name, "gate", area.gate)
        for path in area.paths:
            self._place(name, "path", path)
        for ahead, left in area.slalom_sets:
            self._place(name, "slalom", area.slalom.moved(ahead, left))
        self._place(name, "bin", area.bin)
        if octagon is None:
            return
        board = self._place(name, "torpedo", area.torpedo)
        self._place(name, "octagon", octagon)
        table = self._place(name, "table", octagon._replace(yaw=area.table_yaw))
        if objects:
            self._place_objects(name, table)
        for spot in (board.moved(*FROM_THE_BOARD), table.moved(*FROM_THE_TABLE)):
            if posts:
                self._place(name, "pinger", spot)
            else:
                self._place(name, "pinger", spot._replace(yaw=0.0), file="")

    def _place_objects(self, area: str, table: Spot) -> None:
        for name, on in self._objects.items():
            spot = table.moved(on["ahead"], on["left"])
            file = f"tasks/octagon_task/{name}/{name}.scn"
            self._place(area, "object", spot._replace(yaw=spot.yaw - on["turn"]), file)

    def _place(self, area: str, kind: str, spot: Spot, file: str | None = None) -> Spot:
        like = self._kinds[kind]
        if file is None:
            file = like.get("file") or self._rng.choice(like["files"])
        at = {"x": spot.x, "y": spot.y, "z": like["depth"], "yaw": spot.yaw}
        for axis, jitter in like["jitter"].items():
            at[axis] = self._off(at[axis], self._limit(jitter))
        at["z"] = max(at["z"], 0.0)
        args = {"gray": self._vary(**self._print)} if like.get("faded") else {}
        for name, options in like.get("args", {}).items():
            args[name] = self._rng.choice(options)
        self.placed.append(Placed(kind, area, file, **at, args=args))
        return Spot(at["x"], at["y"], at["yaw"])

    def _limit(self, jitter: float | str) -> float:
        """`DYAW / 2` is half of the conditions' DYAW."""
        if isinstance(jitter, float):
            return jitter
        name, _, parts = jitter.partition(" / ")
        return self._limits[name] / int(parts or 1)

    def _near(self, spot: Spot, limit: float) -> Spot:
        return Spot(self._off(spot.x, limit), self._off(spot.y, limit), spot.yaw)

    def _off(self, value: float, limit: float) -> float:
        return value + self._rng.uniform(-limit, limit)

    def _vary(self, low: float, usual: float, high: float) -> float:
        low = usual - (usual - low) * self._appearance
        high = usual + (high - usual) * self._appearance
        return self._rng.triangular(low, high, usual)


def _off_the_map(area: Area, errors: Errors) -> Area:

    def off(spot: Spot, name: str) -> Spot:
        x, y, turn = (getattr(errors, f"{name}_{way}") for way in ("x", "y", "turn"))
        return Spot(spot.x + x, spot.y + y, spot.yaw + math.radians(turn))

    return replace(
        area,
        paths=[off(path, f"path_{i + 1}") for i, path in enumerate(area.paths)],
        slalom=off(area.slalom, "slalom"),
        octagon=area.octagon and off(area.octagon, "octagon"),
        table_yaw=area.table_yaw + math.radians(errors.octagon_turn),
    )


def _start_pose(course: Course, turn: float, errors: Errors) -> dict[str, float]:
    return {
        "x": course.start.x + errors.start_x,
        "y": course.start.y + errors.start_y,
        "z": START_DEPTH,
        "yaw": course.start.yaw + turn + math.radians(errors.start_turn),
    }


def nominal_truth(course: str, game: str = DEFAULT_GAME) -> Truth:
    layout = load_course(course)
    placer = Placer(NoChance(), dict.fromkeys(("DX", "DY", "DZ", "DYAW"), 0.0), appearance=0.0)
    placer.place_course(layout, EXACT)
    return Truth(
        game=game,
        seed=None,
        course=course,
        area=layout.area,
        coin_flip="none",
        pinger="off",
        random_pinger=False,
        start={**_start_pose(layout, 0.0, EXACT), "turn": 0.0},
        props=placer.placed,
    )


def randomize_scenario_locations(
    DX: float,
    DY: float,
    DZ: float,
    DYAW: float,
    render_robot: Callable[..., str],
    seed: int | None = None,
    appearance: float = 0.0,
    *,
    course: str,
    robot_name: str,
    start_turn: float = 0.0,
    coin_flip: str = "none",
    pinger: str = "off",
    game: str = DEFAULT_GAME,
    conditions: str = "ideal",
    errors: Errors = EXACT,
) -> Path:
    if pinger not in PINGERS:
        raise ValueError(f"pinger must be one of {', '.join(PINGERS)}, not {pinger!r}")
    layout = load_course(course)
    limits = {"DX": DX, "DY": DY, "DZ": DZ, "DYAW": DYAW}
    placer = Placer(random.Random(seed), limits, appearance)
    light = placer.draw_light()
    placer.place_course(layout, errors)
    pose = _start_pose(layout, start_turn, errors)
    truth = Truth(
        game=game,
        seed=seed,
        course=course,
        area=layout.area,
        coin_flip=coin_flip,
        # A draw of its own: asking for a random pinger moves no prop
        pinger=random.Random(f"pinger {seed}").choice(PINGER_TASKS)
        if pinger == "random"
        else "off",
        random_pinger=pinger == "random",
        start={**pose, "turn": start_turn},
        props=placer.placed,
        conditions=conditions,
        errors=errors,
    )
    template = Path(get_package_share_directory("sub_sim")) / "scenarios" / "woollett.scn.j2"
    text = Template(template.read_text(), undefined=StrictUndefined).render(
        light=light,
        robot=render_robot(**pose),
        robot_name=robot_name,
        divider=layout.before_finals,
        props=[prop for prop in truth.props if prop.file],
        objects=[prop.name for prop in truth.of("object")],
    )
    with tempfile.NamedTemporaryFile("w", prefix="woollett", suffix=".scn", delete=False) as f:
        f.write(text)
    scenario = Path(f.name)
    truth.save(truth_file(scenario))
    return scenario


def truth_file(scenario: Path | str) -> Path:
    return Path(scenario).with_suffix(".json")
