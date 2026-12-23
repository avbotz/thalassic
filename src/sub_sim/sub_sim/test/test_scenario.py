import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from sub_description.vehicle import Transform, load_vehicle
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.randomize_locs import randomize_scenario_locations

PACKAGE = Path(__file__).parents[1]
DATA = PACKAGE / "data"
COURSES = [f"{area}{dock}" for area in "ABCD" for dock in "12"]
COURSES += ["semi_A", "practice_B1", "practice_B2", "M1", "M2", "M3", "M4"]
VEHICLE = load_vehicle("marlin_v3")


@pytest.fixture(autouse=True)
def render_into_tmp_path(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def render(course="D1", seed=0, **robot_options):
    """The scenario, and each robot it includes; `robot_options` go to render_robot_scenario()."""
    robots = []

    def render_robot(**pose):
        robot = render_robot_scenario(VEHICLE, **pose, **robot_options)
        robots.append((pose, robot))
        return robot.as_posix()

    scenario = randomize_scenario_locations(
        PACKAGE / "scenarios" / "woollett.scn.j2",
        DX=0.25,
        DY=0.25,
        DZ=0.10,
        DYAW=0.10,
        render_robot=render_robot,
        seed=seed,
        course=course,
        start_turn=0.0,
        robot_name=VEHICLE.name,
    )
    return scenario, robots


def used_files(scn: Path, args: dict[str, str]) -> list[Path]:
    """The files a scenario uses through its includes, with $(arg ...) substituted. Stonefish
    resolves relative paths in the data directory."""
    text = scn.read_text()
    for name, value in args.items():
        text = text.replace(f"$(arg {name})", value)
    assert "$(arg " not in text, scn

    def resolve(path):
        return Path(path) if path.startswith("/") else DATA / path

    root = ET.fromstring(text)
    files = []
    for include in root.iter("include"):
        path = resolve(include.get("file"))
        files += [
            path,
            *used_files(path, {arg.get("name"): arg.get("value") for arg in include.iter("arg")}),
        ]
    files += [resolve(mesh.get("filename")) for mesh in root.iter("mesh")]
    files += [resolve(look.get("texture")) for look in root.iter("look") if look.get("texture")]
    return files


@pytest.mark.parametrize("course", COURSES)
def test_robot_starts_at_its_dock_facing_away_from_the_wall(course):
    _, robots = render(course)
    assert len(robots) == 1
    pose, _ = robots[0]
    if course.endswith("2") and course != "M2":
        assert (pose["y"], pose["yaw"]) == (10.25, 0.0)
    else:
        assert (pose["y"], pose["yaw"]) == (-10.25, math.pi)


@pytest.mark.parametrize("course", COURSES)
@pytest.mark.parametrize("seed", range(3))
def test_every_file_the_scenario_uses_exists(course, seed):
    scenario, _ = render(course, seed)
    files = used_files(scenario, {})
    assert any("vehicles" in path.parts for path in files)
    assert [str(path) for path in files if not path.is_file()] == []


@pytest.mark.parametrize("course", COURSES)
def test_each_glue_has_its_object_on_the_table(course):
    """Stonefish refuses a scenario with a glue whose body is missing."""
    scenario, _ = render(course)
    root = ET.fromstring(scenario.read_text())
    glued = [glue.find("first_body").get("name") for glue in root.iter("glue")]
    included = [include.get("file") for include in root.iter("include")]
    assert len(glued) == (0 if course.startswith("practice") else 4)  # which have no table
    for name in glued:
        assert sum(f"/{name}/{name}.scn" in str(file) for file in included) == 1, name


def test_a_seed_reproduces_its_scenario():
    def props(seed):
        # Without the robot's include, whose temporary file name differs each time
        scenario, _ = render(seed=seed)
        robot = f"/{VEHICLE.name}_"
        return [line for line in scenario.read_text().splitlines() if robot not in line]

    assert props(7) == props(7)
    assert props(7) != props(8)


def test_both_droppers_have_a_ball():
    _, [(_, robot)] = render()
    glues = {glue.find("ros_service").get("topic") for glue in ET.parse(robot).iter("glue")}
    assert {f"/marlin_v3/sim/dropper_ball_{i}/glue" for i in range(2)} <= glues


@pytest.mark.parametrize("option", ["segmentation_camera", "depth_camera"])
@pytest.mark.parametrize("value", [False, True])
def test_every_robot_option_renders(option, value):
    _, [(_, robot)] = render(**{option: value})
    sensors = {sensor.get("name") for sensor in ET.parse(robot).iter("sensor")}
    assert ("seg_cam" in sensors) == (option == "segmentation_camera" and value)
    assert ("depth_camera" in sensors) == (option == "depth_camera" and value)
    assert {"front_camera_optical", "down_camera_optical"} <= sensors


def test_without_cameras_there_are_none_of_any_kind():
    # Stonefish without a GPU cannot render them
    _, [(_, robot)] = render(cameras=False, segmentation_camera=True, depth_camera=True)
    types = {sensor.get("type") for sensor in ET.parse(robot).iter("sensor")}
    assert not types & {"camera", "depth_camera", "segmentation"}
    assert {"dvl", "imu", "pressure"} <= types


def test_the_dvl_looks_down():
    """Its beams point along base_link_ned's +z (down)."""
    _, [(_, robot)] = render()
    [dvl] = [sensor for sensor in ET.parse(robot).iter("sensor") if sensor.get("type") == "dvl"]
    origin = dvl.find("origin")
    beams = 1.0 if dvl.find("specs").get("beam_positive_z") == "true" else -1.0
    rotation = Transform.from_xyz_rpy(
        (0.0, 0.0, 0.0), tuple(float(v) for v in origin.get("rpy").split())
    ).M
    assert beams * rotation[2, 2] > 0.0


def rotation(origin: ET.Element) -> Transform:
    return Transform.from_xyz_rpy(
        tuple(float(v) for v in origin.get("xyz").split()),
        tuple(float(v) for v in origin.get("rpy").split()),
    )


def assert_same_pose(origin: ET.Element, pose: Transform, what: str):
    rendered = rotation(origin)
    assert rendered.xyz == pytest.approx(pose.xyz, abs=1e-6), what
    assert rendered.M[:3, :3] == pytest.approx(pose.M[:3, :3], abs=1e-6), what


def test_the_base_link_is_drawn_where_it_is_modelled():
    """Visual meshes are in base_link_ned coordinates, so a part's visual origin must undo its
    placement. The thruster mesh is in its own frame, drawn at each thruster's."""
    _, [(_, robot)] = render()
    [model] = [r for r in ET.parse(robot).getroot().iter("robot") if r.get("name") == VEHICLE.name]
    frames = VEHICLE.poses("base_link_ned")
    thrusters = {f"thruster_{i}_visual": t.frame for i, t in enumerate(VEHICLE.thrusters)}
    parts = [
        p for tag in ("external_part", "internal_part") for p in model.find("base_link").iter(tag)
    ]
    drawn = [p for p in parts if p.find("visual") is not None]
    assert len(drawn) > len(thrusters)
    for part in drawn:
        name = part.get("name")
        placed = rotation(part.find("compound_transform")) @ rotation(part.find("visual/origin"))
        expected = frames[thrusters[name]] if name in thrusters else Transform.identity()
        assert placed.M == pytest.approx(expected.M, abs=1e-6), name


def test_every_mesh_of_the_models_materials_is_drawn():
    """The model lists meshes/visual by name, so a missed one would silently not be drawn."""
    _, [(_, robot)] = render()
    drawn = {Path(mesh.get("filename")) for mesh in ET.parse(robot).iter("mesh")}
    meshes = sorted((VEHICLE.directory / "meshes" / "visual").glob("*.obj"))
    assert meshes
    assert [path.name for path in meshes if path not in drawn] == []


def test_the_model_matches_the_description():
    """Sensor and thruster poses in base_link_ned, propeller hands, and cameras."""
    _, [(_, robot)] = render(segmentation_camera=True, depth_camera=True)
    root = ET.parse(robot).getroot()
    [model] = [r for r in root.iter("robot") if r.get("name") == VEHICLE.name]
    frames = VEHICLE.poses("base_link_ned")
    sensors = {sensor.get("name"): sensor for sensor in model.iter("sensor")}

    for name in ("dvl_link", "pressure_link", "front_camera_optical", "down_camera_optical"):
        assert_same_pose(sensors[name].find("origin"), frames[name], name)
    # Stonefish reports the IMU in its link's axes and sim_imu_remapper rotates them, so only the
    # position comes from the description
    imu = sensors["imu_link"].find("origin")
    assert tuple(float(v) for v in imu.get("xyz").split()) == pytest.approx(frames["imu_link"].xyz)

    thrusters = [a for a in model.iter("actuator") if a.get("type") == "thruster"]
    assert len(thrusters) == len(VEHICLE.thrusters)
    for actuator, thruster in zip(thrusters, VEHICLE.thrusters, strict=True):
        assert_same_pose(actuator.find("origin"), frames[thruster.frame], thruster.name)
        right = actuator.find("propeller").get("right") == "true"
        assert right != thruster.left_hand, thruster.name

    for name in ("front_camera", "down_camera"):
        camera = VEHICLE.devices[name].camera
        sensor = sensors[f"{name}_optical"]
        specs = sensor.find("specs")
        assert float(sensor.get("rate")) == camera.rate
        assert (int(specs.get("resolution_x")), int(specs.get("resolution_y"))) == (
            camera.width,
            camera.height,
        )
        assert float(specs.get("horizontal_fov")) == camera.horizontal_fov
    # The segmentation camera labels the front camera's frames
    front = sensors["front_camera_optical"].find("specs")
    segment = sensors["seg_cam"].find("specs")
    assert [segment.get(k) for k in ("resolution_x", "resolution_y")] == [
        front.get(k) for k in ("resolution_x", "resolution_y")
    ]
