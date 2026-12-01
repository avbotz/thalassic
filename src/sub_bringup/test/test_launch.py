from pathlib import Path

import pytest
import yaml
from launch import LaunchContext, LaunchDescription
from launch.launch_description_sources import (
    get_launch_description_from_python_launch_file,
    load_python_launch_file_as_module,
)
from launch_ros.actions import Node
from rclpy.parameter import parameter_dict_from_yaml_file

from sub_description.vehicle import load_vehicle

PACKAGE = Path(__file__).resolve().parents[1]
CONFIG_DIR = PACKAGE / "config"
LAUNCH_DIR = PACKAGE / "launch"


def relative(path: Path) -> str:
    return str(path.relative_to(PACKAGE))


@pytest.mark.parametrize("launch_file", sorted(LAUNCH_DIR.glob("*_launch.py")), ids=relative)
def test_launch_file_builds(launch_file):
    description = get_launch_description_from_python_launch_file(launch_file)
    assert isinstance(description, LaunchDescription)


def test_hardware_entities_build():
    launch = load_python_launch_file_as_module(str(LAUNCH_DIR / "pool_test_launch.py"))
    context = LaunchContext()
    context.launch_configurations["robot_name"] = "marlin_v3"
    entities = launch._vehicle_entities(context)
    assert entities and all(isinstance(entity, Node) for entity in entities)


@pytest.mark.parametrize("config", sorted(CONFIG_DIR.rglob("*.yaml")), ids=relative)
def test_config_is_yaml(config):
    assert yaml.safe_load(config.read_text()) is not None


def gains(file):
    return parameter_dict_from_yaml_file(str(CONFIG_DIR / "control" / file), use_wildcard=True)


def test_the_vehicle_has_what_the_launch_files_use():
    vehicle = load_vehicle("marlin_v3")

    assert len(vehicle.thruster_layout()["allocation.thruster_reversed"]) == 8

    required_devices = {"down_camera", "front_camera", "dvl", "imu", "maritime_mcu"}
    assert required_devices.issubset(vehicle.devices)
    assert vehicle.devices["down_camera"].camera and vehicle.devices["front_camera"].camera


def test_the_gains_profiles_set_the_same_parameters():
    """Each is loaded alone, so one missing a parameter falls back to sub_control's default."""
    assert set(gains("gains_sim.yaml")) == set(gains("gains.yaml"))


@pytest.mark.parametrize("profile", ["gains.yaml", "gains_sim.yaml"])
def test_the_gains_name_the_vehicles_thrusters(profile):
    """sub_control silently ignores the health of a thruster it does not have."""
    names = {t.name for t in load_vehicle("marlin_v3").thrusters}
    in_gains = {p.split(".")[1] for p in gains(profile) if p.startswith("thrusters.")}
    assert in_gains == names


def test_description_entities_build():
    common = load_python_launch_file_as_module(str(LAUNCH_DIR / "common_launch.py"))
    context = LaunchContext()
    context.launch_configurations["robot_name"] = "marlin_v3"
    [container] = common._description(context)
    assert container is not None
