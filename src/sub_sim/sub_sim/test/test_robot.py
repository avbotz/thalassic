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
WHERE = Transform.from_xyz_rpy((3.0, 1.0, 0.5), (0.0, 0.0, 0.7))


def model(errors=EXACT, /, **options) -> ET.Element:
    x, y, z = WHERE.xyz
    file = render_robot_scenario(VEHICLE, x=x, y=y, z=z, yaw=0.7, errors=errors, **options)
    return ET.parse(file).getroot()


def child(element: ET.Element, path: str) -> ET.Element:
    return next(element.iterfind(path))


def pose(element: ET.Element, path: str) -> Transform:
    given = child(element, path).attrib
    x, y, z, roll, pitch, yaw = map(float, f"{given['xyz']} {given['rpy']}".split())
    return Transform.from_xyz_rpy((x, y, z), (roll, pitch, yaw))


def vehicle(root: ET.Element) -> ET.Element:
    return next(robot for robot in root.iter("robot") if robot.get("name") == VEHICLE.name)


def test_the_model_is_the_vehicle_of_the_description():
    robot = vehicle(model(segmentation_camera=True, depth_camera=True))
    sensors = {sensor.get("name"): sensor for sensor in robot.iter("sensor")}
    optical = [f"{camera}_optical" for camera in CAMERAS]
    for name in ("dvl_link", "imu_link", "pressure_link", *optical):
        assert pose(sensors[name], "origin").M == pytest.approx(FRAMES[name].M, abs=1e-6), name

    thrusters = [a for a in robot.iter("actuator") if a.get("type") == "thruster"]
    for actuator, thruster in zip(thrusters, VEHICLE.thrusters, strict=True):
        place = pose(actuator, "origin")
        assert place.M == pytest.approx(FRAMES[thruster.frame].M, abs=1e-6), thruster.name
        hand = child(actuator, "propeller").get("right")
        assert hand == ("false" if thruster.left_hand else "true"), thruster.name

    for name in CAMERAS:
        camera, sensor = VEHICLE.cameras[name], sensors[f"{name}_optical"]
        specs = {key: float(value) for key, value in child(sensor, "specs").items()}
        assert float(sensor.attrib["rate"]) == camera.rate
        assert specs["horizontal_fov"] == camera.horizontal_fov
        assert (specs["resolution_x"], specs["resolution_y"]) == (camera.width, camera.height)


def test_a_part_is_drawn_where_it_is_modelled():
    root = model()
    thrusters = {f"thruster_{i}_visual": t.frame for i, t in enumerate(VEHICLE.thrusters)}
    base = child(vehicle(root), "base_link")
    parts = [part for tag in ("external_part", "internal_part") for part in base.iter(tag)]
    drawn = [part for part in parts if part.find("visual") is not None]
    for part in drawn:
        name = part.get("name")
        placed = pose(part, "compound_transform") @ pose(part, "visual/origin")
        expected = FRAMES[thrusters[name]] if name in thrusters else Transform.identity()
        assert placed.M == pytest.approx(expected.M, abs=1e-6), name
    meshes = set((VEHICLE.directory / "meshes" / "visual").glob("*.obj"))
    assert meshes and meshes <= {Path(mesh.attrib["filename"]) for mesh in root.iter("mesh")}


def test_cameras_only_when_they_can_be_rendered():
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
    """About its own axes: x right, y down, z ahead."""
    angles = {"front_camera": (1.0, 0.0, 0.0), "down_camera": (0.0, -2.0, 0.0)}
    errors = {
        f"{name[:-7]}_{k}": v
        for name, xyz in angles.items()
        for k, v in zip("xyz", xyz, strict=True)
    }
    sensors = {s.get("name"): s for s in vehicle(model(Errors(**errors))).iter("sensor")}
    for name, degrees in angles.items():
        frame = f"{name}_optical"
        off = FRAMES[frame].inverse() @ pose(sensors[frame], "origin")
        assert np.degrees(off.rpy) == pytest.approx(degrees, abs=1e-4)
        assert off.xyz == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_torpedoes_go_where_the_conditions_have_them():
    """[deg] to the left and up."""
    errors = Errors(tubes_left=1.0, tubes_up=-0.5, shot_0_left=2.0, shot_1_up=3.0)
    robots = {robot.get("name"): robot for robot in model(errors, cameras=False).iter("robot")}
    ahead_is_x = WHERE @ VEHICLE.pose("base_link", "base_link_ned")
    for name, expected in (("torpedo_0", (3.0, -0.5)), ("torpedo_1", (1.0, 2.5))):
        flight = pose(robots[name], "world_transform").rotate((1.0, 0.0, 0.0))
        x, y, z = ahead_is_x.inverse().rotate(flight)
        went = math.degrees(math.atan2(y, x)), math.degrees(math.asin(z))
        assert went == pytest.approx(expected, abs=0.01), name


def test_the_torpedoes_do_not_push_into_each_other():
    """Or one gets stuck. `thick` is by their meshes, whose fins are on the outside only."""
    for left in (2.0, -2.0):
        frames = true_frames(VEHICLE, Errors(shot_0_left=left, shot_1_left=-left, shot_1_up=2.0))
        for along, thick in ((0.0, 0.0148), (0.065, 0.0162), (0.09, 0.013)):
            one, other = ((frames[f"torpedo_{i}_link"] @ at(along, 0.0)).xyz for i in range(2))
            assert math.dist(one, other) > thick + 0.0005
