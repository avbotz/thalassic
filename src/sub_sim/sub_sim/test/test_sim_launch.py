"""What sim_launch.py starts, by its arguments: where each error of the conditions goes, and what wins
over them."""

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from launch import LaunchContext
from launch.actions import RegisterEventHandler
from launch.launch_description_sources import (
    get_launch_description_from_python_launch_file,
    load_python_launch_file_as_module,
)
from launch.utilities import perform_substitutions
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.utilities import evaluate_parameters
from pilot import VEHICLE

from sub_sim import score
from sub_sim.conditions import Conditions
from sub_sim.course_map import course_map
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.truth import Truth

FILE = Path(__file__).parents[1] / "launch" / "sim_launch.py"


class Started:
    """All that the launch does, without starting it: its nodes' parameters and environments."""

    def __init__(self, **arguments: str):
        self.context = LaunchContext()
        self.settings = self.context.launch_configurations
        self.settings.update({"seed": "3", "headless": "true", **arguments})
        self.nodes: dict[str, dict] = {}
        self.environments: dict[str, dict[str, str]] = {}
        self._do([get_launch_description_from_python_launch_file(str(FILE))])
        self.truth_file = Path(self.nodes["sim_referee"]["truth_file"])
        self.truth = Truth.load(self.truth_file)
        self.mission = self.nodes["sub_mission_restart"]

    def _do(self, entities) -> None:
        for entity in entities:
            if isinstance(entity, ComposableNodeContainer):
                for node in entity._ComposableNodeContainer__composable_node_descriptions:
                    name = perform_substitutions(self.context, node.node_name)
                    self._note(name, node.parameters)
            elif isinstance(entity, Node):
                if entity.condition is None or entity.condition.evaluate(self.context):
                    self._note(entity._Node__node_name, entity._Node__parameters)
            elif not isinstance(entity, RegisterEventHandler):
                self._do(entity.visit(self.context) or [])

    def _note(self, name: str, given) -> None:
        self.environments[name] = dict(self.context.environment)
        # What SetParameter has given to all so far, and then its own
        found = self.nodes[name] = dict(self.settings.get("global_params", []))
        for each in evaluate_parameters(self.context, given or []):
            found |= each if isinstance(each, dict) else {}


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """The launch sets it for its own process."""
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
    monkeypatch.setenv("ROS_STATIC_PEERS", "")


def test_every_error_reaches_what_it_is_an_error_of():
    started = Started(conditions="pool", course="M1", headless="false", vision="simulated")
    truth, errors, nodes = started.truth, started.truth.errors, started.nodes
    assert errors == Conditions.load("pool").draw("M1 3")
    told = math.degrees(started.mission["start_heading"] - truth.start_heading)
    assert told == pytest.approx(errors.bearing, abs=0.01)
    imu, dvl = nodes["sim_imu_remapper"], nodes["sim_dvl_remapper"]
    assert imu["gyro_scale"] == errors.gyro_scale != 0.0
    assert math.degrees(imu["gyro_drift"]) * 60 == pytest.approx(errors.gyro_drift)
    assert (dvl["scale"], dvl["gaps"], dvl["gap"]) == (errors.dvl_scale, 1.0, 3.0)
    assert math.degrees(dvl["turn"]) == pytest.approx(errors.dvl_turn)

    # The vehicle in the scenario has the cameras and the tubes that the errors give it
    scenario = ET.parse(started.truth_file.with_suffix(".scn")).getroot()
    robot = next(i.get("file") for i in scenario.iter("include") if VEHICLE.name in i.get("file"))
    pose = {name: truth.start[name] for name in ("x", "y", "z", "yaw")}
    drawn = render_robot_scenario(VEHICLE, **pose, errors=errors)
    assert Path(robot).read_text() == drawn.read_text()

    # And the networks go by the same conditions
    perception = nodes["sim_perception"]
    assert perception["conditions"] == "pool"
    assert yaml.safe_load(Path(perception["course_map"]).read_text()) == course_map("M1")


def test_what_is_told_wins_over_the_conditions():
    started = Started(conditions="dark", start_heading="1.25")
    assert started.mission["start_heading"] == 1.25
    assert started.nodes["sim_perception"]["course_map"] == ""
    assert Started(conditions="dark", course_map="auto").nodes["sim_perception"]["course_map"]
    assert not Started(course_map="none").nodes["sim_perception"]["course_map"]


def test_another_seed_is_another_run_and_the_crew_says_whose_pictures_hang_on_the_left():
    runs = [Started(conditions="pool", course="B2", seed=seed) for seed in ("0", "1", "2", "0")]
    for run in runs:
        assert run.mission["left_role"] == run.truth.gate[1]["left"]
    assert {run.mission["left_role"] for run in runs} == {"SURVEY", "SEARCH"}
    seeds = [run.nodes["sim_dvl_remapper"]["seed"] for run in runs]
    assert seeds[0] == seeds[3] and len(set(seeds)) == 3
    other = Started(conditions="dark", course="B1", seed="0")
    assert other.nodes["sim_dvl_remapper"]["seed"] not in seeds
    assert other.mission["left_role"] == ""  # in the dark nobody can see them
    assert Started(left_role="SEARCH").mission["left_role"] == "SEARCH"


def test_the_simulated_clock_is_everybodys_who_judges_a_commands_age():
    """The remappers do without: /clock comes at 100 Hz."""
    nodes = Started().nodes
    assert nodes["sim_thrusters"]["use_sim_time"] and nodes["sim_kill_switch"]["use_sim_time"]
    assert not nodes["sim_imu_remapper"]["use_sim_time"]


def test_a_seed_always_turns_the_vehicle_the_same_way_at_heads():
    turns = [Started(coin_flip="heads", seed=seed).truth.start["turn"] for seed in "0178"]
    assert turns == [math.pi / 2, -math.pi / 2, -math.pi / 2, math.pi / 2]


def test_nothing_of_the_simulators_leaves_the_computer():
    """Its kill switch would release a vehicle on the same network."""
    started = Started(pinger="random")
    assert started.truth.random_pinger
    assert {"sim_kill_switch", "sim_referee"} < set(started.nodes)
    ranges = {e["ROS_AUTOMATIC_DISCOVERY_RANGE"] for e in started.environments.values()}
    assert ranges == {"LOCALHOST"}


def test_the_stack_is_the_vehicles_but_for_what_the_simulator_sets():
    started = Started(grabber="true")
    assert started.mission["capabilities"] == ("torpedoes", "droppers", "grabber")
    assert "sub_vision" not in started.nodes
    # Else OpenCV's threads take whole cores from the physics
    assert {e["OMP_WAIT_POLICY"] for e in started.environments.values()} == {"PASSIVE"}
    with_cameras = Started(headless="false")
    assert "sim_perception" not in with_cameras.nodes
    assert with_cameras.nodes["sub_vision"]["device"] == "auto"  # no error on a laptop
    assert with_cameras.settings["gains"] == "gains_sim.yaml"


def test_it_offers_every_dock():
    launch = load_python_launch_file_as_module(str(FILE))
    template = (FILE.parents[1] / "scenarios" / "woollett.scn.j2").read_text()
    docks = template.split("set docks = {")[1].split("} %}")[0]
    assert set(launch.COURSES) == set(re.findall(r'^\s*"(\w+)":', docks, re.MULTILINE))


def test_the_score_tool_asks_for_what_it_takes(tmp_path):
    batch = score.Batch(score.parse(["--out", str(tmp_path)]))
    command = batch.command(score.Run("D1", "SURVEY", 0, "none"), tmp_path)
    asked = {argument.partition(":=")[0] for argument in command if ":=" in argument}
    description = get_launch_description_from_python_launch_file(str(FILE))
    assert asked <= {argument.name for argument in description.get_launch_arguments()}
