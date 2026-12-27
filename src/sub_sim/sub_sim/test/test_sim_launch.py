"""What sub_bringup's sim_launch.py starts, by its arguments: where each error of the conditions goes,
and what wins over them. sub_bringup depends on this package, so these need the workspace."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription, RegisterEventHandler
from launch.launch_description_sources import get_launch_description_from_python_launch_file
from launch.utilities import perform_substitutions
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.utilities import evaluate_parameters
from pilot import VEHICLE

from sub_sim.conditions import Conditions
from sub_sim.course_map import course_map
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.truth import Truth

pytest.importorskip("sub_bringup.entities")
FILE = Path(__file__).parents[3] / "sub_bringup" / "launch" / "sim_launch.py"


class Started:
    """All that the launch does, without starting it: its settings and its nodes' parameters."""

    def __init__(self, **arguments: str):
        self.context = LaunchContext()
        self.settings = self.context.launch_configurations
        self.settings.update({"seed": "3", "headless": "true", **arguments})
        self.nodes: dict[str, dict] = {}
        self.ranges: dict[str, str | None] = {}  # what each may be heard from
        self._do(get_launch_description_from_python_launch_file(str(FILE)).entities)
        self.truth = Truth.load(self.settings["truth_file"])

    def _do(self, actions) -> None:
        for action in actions:
            if isinstance(action, ComposableNodeContainer):
                for node in action._ComposableNodeContainer__composable_node_descriptions:
                    name = perform_substitutions(self.context, node.node_name)
                    self._note(name, node.parameters)
            elif isinstance(action, Node):
                self._note(action._Node__node_name, action._Node__parameters)
            elif not isinstance(action, IncludeLaunchDescription | RegisterEventHandler):
                self._do(action.execute(self.context) or [])

    def _note(self, name: str, given) -> None:
        self.ranges[name] = self.context.environment.get("ROS_AUTOMATIC_DISCOVERY_RANGE")
        found = self.nodes[name] = {}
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
    told = math.degrees(float(started.settings["start_heading"]) - truth.start_heading)
    assert told == pytest.approx(errors.bearing, abs=0.01)
    imu, dvl = nodes["sim_imu_remapper"], nodes["sim_dvl_remapper"]
    assert imu["gyro_scale"] == errors.gyro_scale != 0.0
    assert math.degrees(imu["gyro_drift"]) * 60 == pytest.approx(errors.gyro_drift)
    assert (dvl["scale"], dvl["gaps"], dvl["gap"]) == (errors.dvl_scale, 1.0, 3.0)
    assert math.degrees(dvl["turn"]) == pytest.approx(errors.dvl_turn)

    # The vehicle in the scenario has the cameras and the tubes that the errors give it
    scenario = ET.parse(started.settings["scenario_file"]).getroot()
    robot = next(i.get("file") for i in scenario.iter("include") if VEHICLE.name in i.get("file"))
    pose = {name: truth.start[name] for name in ("x", "y", "z", "yaw")}
    drawn = render_robot_scenario(VEHICLE, **pose, errors=errors)
    assert Path(robot).read_text() == drawn.read_text()

    # And the networks go by the same conditions
    perception = nodes["sim_perception"]
    assert perception["conditions"] == "pool"
    assert yaml.safe_load(Path(perception["course_map"]).read_text()) == course_map("M1")


def test_what_is_told_wins_over_the_conditions(tmp_path):
    (tmp_path / "ours.yaml").write_text("like: dark\nprops: {DX: 0.4}")
    ours = str(tmp_path / "ours.yaml")
    settings = Started(conditions=ours, DY="0.0", start_heading="1.25").settings
    # As the bag's metadata has them, for whoever makes the same course again
    assert [settings[name] for name in ("DX", "DY", "DYAW")] == ["0.4", "0.0", "0.15"]
    assert (settings["start_heading"], settings["course_map"]) == ("1.25", "")
    assert Started(conditions="dark", course_map="auto").settings["course_map"]
    assert not Started(course_map="none").settings["course_map"]


def test_another_seed_is_another_run_and_the_crew_says_whose_pictures_hang_on_the_left():
    runs = [Started(conditions="pool", course="B2", seed=seed) for seed in ("0", "1", "2", "0")]
    for run in runs:
        assert run.settings["left_role"] == run.truth.gate[1]["left"]
    assert {run.settings["left_role"] for run in runs} == {"SURVEY", "SEARCH"}
    seeds = [run.nodes["sim_dvl_remapper"]["seed"] for run in runs]
    assert seeds[0] == seeds[3] and len(set(seeds)) == 3
    other = Started(conditions="dark", course="B1", seed="0")
    assert other.nodes["sim_dvl_remapper"]["seed"] not in seeds
    assert other.settings["left_role"] == ""  # in the dark nobody can see them
    assert Started(left_role="SEARCH").settings["left_role"] == "SEARCH"


def test_a_seed_always_turns_the_vehicle_the_same_way_at_heads():
    turns = [Started(coin_flip="heads", seed=seed).truth.start["turn"] for seed in "0178"]
    assert turns == [math.pi / 2, -math.pi / 2, -math.pi / 2, math.pi / 2]


def test_nothing_of_the_simulators_leaves_the_computer():
    """Its kill switch would release a vehicle on the same network."""
    started = Started(pinger="random")
    assert {"sim_kill_switch", "sim_referee", "sim_hydrophones"} < set(started.ranges)
    assert set(started.ranges.values()) == {"LOCALHOST"}
