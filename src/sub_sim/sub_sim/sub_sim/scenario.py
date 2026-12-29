import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from sub_description.vehicle import load_vehicle
from sub_sim.conditions import Conditions, pretended
from sub_sim.course_map import course_map
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.randomize_locs import randomize_scenario_locations, truth_file
from sub_sim.truth import Truth

SIMULATION_RATE = 500.0  # [Hz]


@dataclass(frozen=True)
class Scenario:
    seed: int
    file: Path
    truth_file: Path
    files: tuple[Path, ...]
    start_heading: str
    left_role: str
    course_map: str
    capabilities: tuple[str, ...]

    def remove_files(self) -> None:
        for file in self.files:
            file.unlink(missing_ok=True)


def prepare(arguments: Mapping[str, str]) -> Scenario:
    vehicle = load_vehicle()
    seed = int(arguments["seed"] or random.randrange(2**31))
    course = f"R{seed}" if arguments["course"] == "random" else arguments["course"]
    conditions = Conditions.load(arguments["conditions"], arguments)
    errors = conditions.draw(f"{course} {seed}")
    robot_files = []

    def render_robot(x: float, y: float, z: float, yaw: float) -> str:
        robot_files.append(
            render_robot_scenario(
                vehicle,
                *(x, y, z),
                yaw=yaw,
                cameras=arguments["headless"] == "false",
                depth_camera=arguments["depth_camera"] == "true",
                segmentation_camera=arguments["segmentation_camera"] == "true",
                errors=errors,
            )
        )
        return robot_files[-1].as_posix()

    file = randomize_scenario_locations(
        seed=seed,
        render_robot=render_robot,
        course=course,
        start_turn=_start_turn(arguments["coin_flip"], seed),
        coin_flip=arguments["coin_flip"],
        pinger=arguments["pinger"],
        robot_name=vehicle.name,
        conditions=conditions.name,
        errors=errors,
        **conditions.props.jitter,
    )
    truth = Truth.load(truth_file(file))
    map_file = file.with_suffix(".map.yaml")
    map_file.write_text(yaml.safe_dump(course_map(course)))

    start_heading, left_role = arguments["start_heading"], arguments["left_role"]
    if start_heading == "auto":
        start_heading = str(math.remainder(truth.told_heading, math.tau))
    if left_role == "auto":
        _, roles = truth.gate
        left_role = roles["left"] if conditions.left_role == "told" else ""
    return Scenario(
        seed=seed,
        file=file,
        truth_file=truth_file(file),
        files=(*robot_files, file, truth_file(file), map_file),
        start_heading=start_heading,
        left_role=left_role,
        course_map={"auto": str(map_file), "none": ""}.get(
            conditions.course_map, conditions.course_map
        ),
        capabilities=(*vehicle.capabilities, *pretended(vehicle, arguments["grabber"])),
    )


def _start_turn(coin_flip: str, seed: int) -> float:
    """[rad] The handbook's coin flip: heads is parallel to the gate, either way, tails away."""
    rng = random.Random(seed)
    rng.random()
    side = rng.choice([-0.5, 0.5])
    return {"none": 0.0, "heads": side * math.pi, "tails": math.pi}[coin_flip]
