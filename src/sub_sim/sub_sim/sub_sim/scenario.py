"""What sim_launch.py's arguments make of a run."""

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
    file: Path  # Stonefish's
    truth_file: Path
    truth: Truth
    files: tuple[Path, ...]  # all that was written for it
    # What the crew tells the vehicle, and what the mission can count on
    start_heading: str
    left_role: str
    course_map: str
    capabilities: tuple[str, ...]

    def remove_files(self) -> None:
        for file in self.files:
            file.unlink(missing_ok=True)


def prepare(arguments: Mapping[str, str]) -> Scenario:
    """Draws the run's errors, and writes its scenario."""
    vehicle = load_vehicle()
    seed = int(arguments["seed"] or random.randrange(2**31))
    # DX to DYAW and course_map win over what the conditions say.
    conditions = Conditions.load(arguments["conditions"], arguments)
    errors = conditions.draw(f"{arguments['course']} {seed}")
    robot_files = []

    def render_robot(**pose: float) -> str:
        """The scenario's template calls it with the vehicle's pose."""
        robot_files.append(
            render_robot_scenario(
                vehicle,
                **pose,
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
        course=arguments["course"],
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
    map_file.write_text(yaml.safe_dump(course_map(arguments["course"])))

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
        truth=truth,
        files=(*robot_files, file, truth_file(file), map_file),
        start_heading=start_heading,
        left_role=left_role,
        course_map={"auto": str(map_file), "none": ""}.get(
            conditions.course_map, conditions.course_map
        ),
        capabilities=(
            *vehicle.capabilities,
            *pretended(vehicle, arguments["grabber"], arguments["pinger"]),
        ),
    )


def _start_turn(coin_flip: str, seed: int) -> float:
    """[rad] The handbook's coin flip: heads is parallel to the gate, either way, tails facing away."""
    rng = random.Random(seed)
    rng.random()  # not used: without it every seed would turn the vehicle another way than before
    side = rng.choice([-0.5, 0.5])
    return {"none": 0.0, "heads": side * math.pi, "tails": math.pi}[coin_flip]
