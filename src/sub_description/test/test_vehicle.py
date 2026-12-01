import math
from pathlib import Path

import pytest
import yaml

from sub_description.vehicle import Transform, Vehicle

VEHICLES = sorted((Path(__file__).parents[1] / "vehicles").glob("*/vehicle.yaml"))


def load(text: str) -> Vehicle:
    return Vehicle.from_yaml("test", yaml.safe_load(text), Path("."))


MINIMAL = """
transforms:
  - {parent: base_link, child: base_link_ned, roll: 180, yaw: -90}
  - {parent: base_link_ned, child: pressure_link, y: 0.3}
depth: {frame: pressure_link, z_variance: 0.0004}
"""


@pytest.mark.parametrize("path", VEHICLES, ids=lambda p: p.parent.name)
def test_every_vehicle_loads(path):
    vehicle = Vehicle.from_file(path)
    assert vehicle.name == path.parent.name
    assert (vehicle.directory / "stonefish" / "layout.scn.j2").is_file()


def test_rpy_round_trips():
    for rpy in [(0.1, -0.2, 0.3), (math.pi, 0.0, -math.pi / 2), (0.0, 0.5, 3.0)]:
        assert Transform.from_xyz_rpy((0, 0, 0), rpy).rpy == pytest.approx(rpy)


def test_pose_chains_and_inverts():
    vehicle = load(MINIMAL)
    # base_link_ned is X right, Y back, Z down: its +Y is base_link's -X.
    pose = vehicle.pose("pressure_link")
    assert pose.t == pytest.approx((-0.3, 0.0, 0.0))
    back = vehicle.pose("base_link", "pressure_link")
    assert (pose @ back).t == pytest.approx((0.0, 0.0, 0.0))


def test_thrusters_are_named_and_mounted_on_base_link_ned():
    vehicle = load(
        MINIMAL
        + """
thrusters:
  - {name: a, x: 0.2, yaw: 90, propeller: right}
  - {name: b, x: -0.2, yaw: 90, propeller: left}
"""
    )
    layout = vehicle.thruster_layout()
    assert layout["thruster_names"] == ["a", "b"]
    assert layout["allocation.thruster_reversed"] == [False, True]
    # 0.2 m to the right; pushing +Y in base_link_ned, which is back (-X in base_link).
    assert layout["allocation.thruster_positions"][:3] == pytest.approx([0.0, -0.2, 0.0])
    assert layout["allocation.thruster_directions"][:3] == pytest.approx([-1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "extra, message",
    [
        ("thrusters: [{x: 0.1}]", "has no name"),
        ("thrusters: [{name: a, propeller: right}, {name: a, propeller: right}]", "unique"),
        ("thrusters: [{name: a, propeller: middle}]", "right or left"),
        ("thrusters: [{name: a, propeller: right, parent: base_link}]", "no parent or child"),
        ("thrusters: [{name: a, propeller: right, twist: 1}]", "twist"),
        ("devices: {cam: {serial_number: 1, video_device: /dev/x}}", "exactly one address"),
        ("devices: {cam: {serial_number: 1, camera: {width: 1, height: 1, rate: 1}}}", "fov"),
        ("transforms: [{parent: base_link, child: pressure_link}]", "more than one parent"),
        ("transforms: [{parent: map, child: odom}]", "not below base_link"),
    ],
)
def test_mistakes_are_refused(extra, message):
    description = yaml.safe_load(MINIMAL)
    description.update(yaml.safe_load(extra))
    if "transforms" in yaml.safe_load(extra):
        description["transforms"] = (
            yaml.safe_load(MINIMAL)["transforms"] + description["transforms"]
        )
    with pytest.raises((ValueError, TypeError), match=message):
        Vehicle.from_yaml("test", description, Path("."))


def test_an_unknown_depth_frame_is_refused():
    with pytest.raises(ValueError, match="depth frame"):
        load(MINIMAL.replace("frame: pressure_link", "frame: nowhere"))
