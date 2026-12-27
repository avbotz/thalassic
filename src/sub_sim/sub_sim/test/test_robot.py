"""The simulator's model of the vehicle: everything on it is where the description says, but for what
the conditions have wrong."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from pilot import VEHICLE

from sub_description.vehicle import Transform
from sub_sim.generate_robot import render_robot_scenario, true_frames
from sub_sim.truth import EXACT, Errors, at

FRAMES = VEHICLE.poses("base_link_ned")
CAMERAS = ("front_camera", "down_camera")
WHERE = Transform.from_xyz_rpy((3.0, 1.0, 0.5), (0.0, 0.0, 0.7))  # in the simulator's world


def model(errors=EXACT, **options) -> ET.Element:
    x, y, z = WHERE.xyz
    file = render_robot_scenario(VEHICLE, x=x, y=y, z=z, yaw=0.7, errors=errors, **options)
    return ET.parse(file).getroot()


def pose(element: ET.Element) -> Transform:
    xyz, rpy = (tuple(map(float, element.get(name).split())) for name in ("xyz", "rpy"))
    return Transform.from_xyz_rpy(xyz, rpy)


def vehicle(root: ET.Element) -> ET.Element:
    return next(robot for robot in root.iter("robot") if robot.get("name") == VEHICLE.name)


def test_the_model_is_the_vehicle_of_the_description():
    robot = vehicle(model(segmentation_camera=True, depth_camera=True))
    sensors = {sensor.get("name"): sensor for sensor in robot.iter("sensor")}
    for name in ("dvl_link", "pressure_link", *(f"{camera}_optical" for camera in CAMERAS)):
        assert pose(sensors[name].find("origin")).M == pytest.approx(FRAMES[name].M, abs=1e-6), name
    # The simulator has the IMU in base_link_ned's axes, which sim_imu_remapper turns
    imu = pose(sensors["imu_link"].find("origin"))
    assert imu.M == pytest.approx(at(*FRAMES["imu_link"].xyz).M, abs=1e-6)

    thrusters = [a for a in robot.iter("actuator") if a.get("type") == "thruster"]
    for actuator, thruster in zip(thrusters, VEHICLE.thrusters, strict=True):
        place = pose(actuator.find("origin"))
        assert place.M == pytest.approx(FRAMES[thruster.frame].M, abs=1e-6), thruster.name
        hand = actuator.find("propeller").get("right")
        assert hand == ("false" if thruster.left_hand else "true"), thruster.name

    for name in CAMERAS:
        camera, sensor = VEHICLE.devices[name].camera, sensors[f"{name}_optical"]
        specs = {key: float(value) for key, value in sensor.find("specs").items()}
        assert float(sensor.get("rate")) == camera.rate
        assert specs["horizontal_fov"] == camera.horizontal_fov
        assert (specs["resolution_x"], specs["resolution_y"]) == (camera.width, camera.height)


def test_a_part_is_drawn_where_it_is_modelled():
    """Meshes are in base_link_ned's axes, so what a part's own placement moves its visual moves back;
    but for a thruster's, which is drawn at each one's."""
    root = model()
    thrusters = {f"thruster_{i}_visual": t.frame for i, t in enumerate(VEHICLE.thrusters)}
    base = vehicle(root).find("base_link")
    parts = [part for tag in ("external_part", "internal_part") for part in base.iter(tag)]
    drawn = [part for part in parts if part.find("visual") is not None]
    for part in drawn:
        name = part.get("name")
        placed = pose(part.find("compound_transform")) @ pose(part.find("visual/origin"))
        expected = FRAMES[thrusters[name]] if name in thrusters else Transform.identity()
        assert placed.M == pytest.approx(expected.M, abs=1e-6), name
    meshes = set((VEHICLE.directory / "meshes" / "visual").glob("*.obj"))
    assert meshes and meshes <= {Path(mesh.get("filename")) for mesh in root.iter("mesh")}


def test_cameras_only_when_they_can_be_rendered():
    """Stonefish without a GPU refuses them."""
    asked = {"segmentation_camera": True, "depth_camera": True}
    kinds = ("camera", "depth_camera", "segmentation")
    for options, expected in (
        ({}, {"camera"}),
        (asked, {*kinds}),
        ({"cameras": False, **asked}, set()),
    ):
        types = {sensor.get("type") for sensor in model(**options).iter("sensor")}
        assert types & {*kinds} == expected
        assert {"dvl", "imu", "pressure"} <= types


def test_a_camera_is_turned_as_the_conditions_have_it():
    """About its own axes: x to the right, y down, z ahead."""
    angles = {"front_camera": (1.0, 0.0, 0.0), "down_camera": (0.0, -2.0, 0.0)}
    errors = {
        f"{name[:-7]}_{k}": v
        for name, xyz in angles.items()
        for k, v in zip("xyz", xyz, strict=True)
    }
    sensors = {s.get("name"): s for s in vehicle(model(Errors(**errors))).iter("sensor")}
    for name, degrees in angles.items():
        frame = f"{name}_optical"
        off = FRAMES[frame].inverse() @ pose(sensors[frame].find("origin"))
        assert np.degrees(off.rpy) == pytest.approx(degrees, abs=1e-4)
        assert off.xyz == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_torpedoes_go_where_the_conditions_have_them():
    """To the left and up, both by the tubes' error and each by its own; pushed out along the mesh's
    -y."""
    errors = Errors(tubes_left=1.0, tubes_up=-0.5, shot_0_left=2.0, shot_1_up=3.0)
    robots = {robot.get("name"): robot for robot in model(errors, cameras=False).iter("robot")}
    ahead_is_x = WHERE @ VEHICLE.pose("base_link", "base_link_ned")
    for name, expected in (("torpedo_0", (3.0, -0.5)), ("torpedo_1", (1.0, 2.5))):
        flight = pose(robots[name].find("world_transform")).rotate((0.0, -1.0, 0.0))
        x, y, z = ahead_is_x.inverse().rotate(flight)
        went = math.degrees(math.atan2(y, x)), math.degrees(math.asin(z))
        assert went == pytest.approx(expected, abs=0.01), name


def test_the_torpedoes_do_not_push_into_each_other():
    """Or one gets stuck. By their meshes they are 16.2 mm thick 6.5 cm from the tail and 13 mm at
    9 cm, with fins on the outside only."""
    for left in (2.0, -2.0):
        frames = true_frames(VEHICLE, Errors(shot_0_left=left, shot_1_left=-left, shot_1_up=2.0))
        for along, thick in ((0.0, 0.0148), (0.065, 0.0162), (0.09, 0.013)):
            one, other = ((frames[f"torpedo_{i}_link"] @ at(along, 0.0)).xyz for i in range(2))
            assert math.dist(one, other) > thick + 0.0005
