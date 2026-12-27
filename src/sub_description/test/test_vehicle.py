import math
import re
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
    # base_link_ned +Y is base_link -X.
    pose = vehicle.pose("pressure_link")
    assert pose.xyz == pytest.approx((-0.3, 0.0, 0.0))
    back = vehicle.pose("base_link", "pressure_link")
    assert (pose @ back).xyz == pytest.approx((0.0, 0.0, 0.0))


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
    assert layout["allocation.thruster_positions"][:3] == pytest.approx([0.0, -0.2, 0.0])
    assert layout["allocation.thruster_directions"][:3] == pytest.approx([-1.0, 0.0, 0.0])


def test_where_the_pressure_sensor_is():
    text = MINIMAL.replace("y: 0.3}", "y: 0.3, z: -0.2}")  # behind and above
    assert load(text).depth_position == pytest.approx((-0.3, 0.0, 0.2))


def test_what_was_measured_is_beside_the_description(tmp_path):
    description = tmp_path / "vehicle.yaml"
    description.write_text(MINIMAL)
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "front_camera.yaml").touch()
    vehicle = Vehicle.from_file(description)
    assert vehicle.calibration("front_camera").name == "front_camera.yaml"
    assert vehicle.calibration("down_camera") is None


def test_capabilities_are_what_is_fitted():
    assert load(MINIMAL).capabilities == ()
    fitted = load(
        MINIMAL
        + """
actuators: {torpedoes: 2, droppers: 0, grabber: true}
devices:
  hydrophones:
    mount: {parent: base_link, child: hydrophone_link}
    positions: [[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0]]
"""
    )
    assert fitted.capabilities == ("torpedoes", "grabber", "hydrophones")
    assert fitted.devices["hydrophones"].positions[0] == (0.01, 0.0, 0.0)


@pytest.mark.parametrize(
    "extra, message",
    [
        ("thrusters: [{x: 0.1}]", "has no name"),
        ("thrusters: [{name: a, propeller: right}, {name: a, propeller: right}]", "unique"),
        ("thrusters: [{name: a, propeller: middle}]", "right or left"),
        ("thrusters: [{name: a, propeller: right, parent: base_link}]", "multiple values"),
        ("thrusters: [{name: a, propeller: right, twist: 1}]", "twist"),
        (
            "devices: {cam: {mount: {parent: base_link, child: c}, serial_number: 1}}",
            "serial_number",
        ),
        ("devices: {cam: {camera: {width: 1, height: 1, rate: 1, horizontal_fov: 1}}}", "mount"),
        ("devices: {cam: {mount: {parent: base_link, child: c}, camera: {width: 1}}}", "rate"),
        ("transforms: [{parent: base_link, child: pressure_link}]", "more than one parent"),
        ("transforms: [{parent: map, child: odom}]", "not below base_link"),
    ],
)
def test_mistakes_are_refused(extra, message):
    description, extra = yaml.safe_load(MINIMAL), yaml.safe_load(extra)
    description["transforms"] += extra.pop("transforms", [])
    description.update(extra)
    with pytest.raises((ValueError, TypeError), match=message):
        Vehicle.from_yaml("test", description, Path("."))


def test_an_unknown_depth_frame_is_refused():
    with pytest.raises(ValueError, match="depth frame"):
        load(MINIMAL.replace("frame: pressure_link", "frame: nowhere"))


def test_sub_controls_own_tests_fly_this_vehicle():
    """Launched, sub_control gets the layout from here. Its tests have what stands in the C++."""
    hull = Path(__file__).parents[2] / "sub_control" / "sub_control" / "test" / "hull.hpp"
    layout = Vehicle.from_file(VEHICLES[0].parent / "vehicle.yaml").thruster_layout()
    text = (
        hull.read_text().replace("-s", f"-{math.sqrt(0.5)}").replace("{s,", f"{{{math.sqrt(0.5)},")
    )
    text = text.replace(" s,", f" {math.sqrt(0.5)},")
    rows = re.findall(r"t\[\d\] = \{\{(.*?)\}, \{(.*?)\}, (true|false)\};", text)
    assert len(rows) == len(layout["thruster_names"])
    for i, (position, direction, left_hand) in enumerate(rows):
        there = [float(value) for value in position.split(",")]
        assert there == pytest.approx(
            layout["allocation.thruster_positions"][3 * i : 3 * i + 3], abs=1e-3
        ), f"{hull} has thruster {i} elsewhere"
        ahead = [float(value) for value in direction.split(",")]
        assert ahead == pytest.approx(
            layout["allocation.thruster_directions"][3 * i : 3 * i + 3], abs=1e-3
        )
        assert (left_hand == "true") == layout["allocation.thruster_reversed"][i]
