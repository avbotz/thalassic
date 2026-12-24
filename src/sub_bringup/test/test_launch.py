import math
import os
import re
import signal
import tempfile
import time
from pathlib import Path

import pytest
import yaml
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, SetLaunchConfiguration
from launch.launch_description_sources import (
    get_launch_description_from_python_launch_file,
    load_python_launch_file_as_module,
)
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
from rclpy.parameter import parameter_dict_from_yaml_file

from sub_bringup import entities
from sub_description.game import load_game
from sub_description.vehicle import load_vehicle
from sub_sim import score

PACKAGE = Path(__file__).resolve().parents[1]
CONFIG_DIR = PACKAGE / "config"
PROFILES = sorted(p.name for p in (CONFIG_DIR / "control").glob("gains*.yaml"))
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

    required_devices = {"down_camera", "front_camera", "dvl", "imu"}
    assert required_devices.issubset(vehicle.devices)
    assert vehicle.devices["down_camera"].camera and vehicle.devices["front_camera"].camera


def test_what_is_the_vehicles_is_in_no_profile():
    """Else a thruster that died is well again with the next profile, and nobody is told."""
    vehicle = set(gains("vehicle.yaml"))
    assert {"current_limit", "safety.min_depth", "thrusters.aft_stbd_vert.health"} < vehicle
    # The simulator's thrusters and clock are its own.
    own = {"thruster_voltage", "safety.resume_after_crash", "safety.max_stamp_lead"}
    for profile in PROFILES:
        allowed = own if profile == "gains_sim.yaml" else set()
        assert vehicle & set(gains(profile)) == allowed, profile
        # One missing a parameter falls back to sub_control's default.
        assert set(gains(profile)) - allowed == set(gains("gains.yaml")), profile


@pytest.mark.parametrize("profile", PROFILES)
def test_the_vehicles_own_is_loaded_before_the_profile(profile):
    common = load_python_launch_file_as_module(str(LAUNCH_DIR / "common_launch.py"))
    context = configured(gains=f"control/{profile}")
    [node] = common._sub_control(context)
    files = [f for f in evaluate_parameters(context, node._Node__parameters) if isinstance(f, Path)]
    assert [file.name for file in files] == ["vehicle.yaml", profile]


def test_the_vehicles_file_names_its_thrusters():
    """sub_control silently ignores the health of a thruster it does not have."""
    names = {t.name for t in load_vehicle("marlin_v3").thrusters}
    given = {p.split(".")[1] for p in gains("vehicle.yaml") if p.startswith("thrusters.")}
    assert given == names


@pytest.mark.parametrize("launch_file", ["pool_test_launch.py", "sim_launch.py"])
def test_a_misspelt_argument_stops_the_launch(launch_file):
    description = get_launch_description_from_python_launch_file(str(LAUNCH_DIR / launch_file))
    check = description.entities[0]
    check.execute(LaunchContext(argv=["mission:=gate", "record:=true"]))
    with pytest.raises(ValueError, match="misson; did you mean mission"):
        check.execute(LaunchContext(argv=["misson:=gate"]))


def test_a_second_stack_is_refused():
    context = LaunchContext()
    context.launch_configurations["robot_name"] = f"test{os.getpid()}"
    entities.only_stack().execute(context)
    try:
        # flock is per open file, so a second one in this process is as good as another launch.
        with pytest.raises(RuntimeError, match=f"already running.*{os.getpid()}"):
            entities.only_stack().execute(context)
    finally:
        file = entities._stack_locks.pop()
        file.close()
        Path(file.name).unlink()


def test_the_ekf_expects_what_sub_control_means():
    """control/expected_velocity is worked out for one gain of the EKF's model of x, y and z."""
    ekf = yaml.safe_load((CONFIG_DIR / "ekf.yaml").read_text())["/**"]["ros__parameters"]
    source = PACKAGE.parent / "sub_control" / "sub_control" / "src" / "sub_control.cpp"
    [gain] = re.findall(r"EKF_ACCELERATION_GAIN = ([\d.]+);", source.read_text())
    assert ekf["control_config"] == [True] * 3 + [False] * 3
    assert ekf["acceleration_gains"][:3] == ekf["deceleration_gains"][:3] == [float(gain)] * 3


def test_the_ekf_comes_back_to_the_imus_heading():
    """However far it has strayed: as long as it takes none, its variance grows by the process
    noise."""
    ekf = yaml.safe_load((CONFIG_DIR / "ekf.yaml").read_text())["/**"]["ros__parameters"]
    noise = float(ekf["process_noise_covariance"][5])  # PyYAML has 2e-6 for text
    gate = ekf["imu0_pose_rejection_threshold"]
    assert (math.pi / gate) ** 2 / noise < 6.0  # [s]
    # And one bad line changes nothing: between two that are 0.01 s apart
    assert 5.0 < math.degrees(gate * math.sqrt(noise * 0.01)) < 20.0


def test_a_sub_control_that_takes_up_a_run_has_missed_no_kill():
    """sub_low goes on saying killed for `esc_startup` after a release: one that is back in that time
    still hears it."""
    drivers = PACKAGE.parent / "sub_drivers" / "sub_serial_drivers" / "src"
    parameters = yaml.safe_load((drivers / "sub_low_parameters.yaml").read_text())["sub_low"]
    back = gains("vehicle.yaml")["safety.resume_after_crash"].value.double_value
    assert 0.0 < back <= parameters["esc_startup"]["default_value"]


@pytest.mark.parametrize(
    "launch_file, profile",
    [("pool_test_launch.py", "gains.yaml"), ("sim_launch.py", "gains_sim.yaml")],
)
def test_each_stack_has_its_gains(launch_file, profile):
    description = get_launch_description_from_python_launch_file(str(LAUNCH_DIR / launch_file))
    [gains] = [a for a in description.get_launch_arguments() if a.name == "gains"]
    assert gains.default_value[0].text == f"control/{profile}"


def test_a_gains_file_that_is_not_there_stops_the_launch():
    common = load_python_launch_file_as_module(str(LAUNCH_DIR / "common_launch.py"))
    context = LaunchContext()
    context.launch_configurations["robot_name"] = "marlin_v3"
    context.launch_configurations["gains"] = "control/gains_pool_2026.yaml"
    assert common._sub_control(context)
    context.launch_configurations["gains"] = "control/gains_nonsense.yaml"
    with pytest.raises(ValueError, match="gains_nonsense"):
        common._sub_control(context)
    context.launch_configurations["gains"] = "control/vehicle.yaml"
    with pytest.raises(ValueError, match="has none"):
        common._sub_control(context)


def configured(**values) -> LaunchContext:
    """A context with every launch argument's default, but for `values`."""
    context = LaunchContext()
    for argument in entities.common_launch_arguments():
        argument.execute(context)
    context.launch_configurations.update({"robot_name": "marlin_v3"} | values)
    return context


def parameters_of(node: Node, context: LaunchContext) -> dict:
    """As launch will pass them; raises if one is not what its type says."""
    merged = {}
    for given in evaluate_parameters(context, node._Node__parameters):
        merged |= given if isinstance(given, dict) else {}
    return merged


def test_every_node_gets_parameters_it_can_take():
    common = load_python_launch_file_as_module(str(LAUNCH_DIR / "common_launch.py"))
    pool = load_python_launch_file_as_module(str(LAUNCH_DIR / "pool_test_launch.py"))
    vehicle = load_vehicle("marlin_v3")
    # The down camera's driver needs a vendor's SDK, which not every computer has.
    cameras = [n for n in pool.camera_entities(vehicle) if n._Node__package == "usb_cam"]
    context = configured(
        mission="competition", pinger_frequency="35000", hydrophones="samples", restart="true"
    )
    nodes = [
        *common._sub_control(context),
        *common._vision(context),
        *common._acoustics(context),
        *common._mission(context),
        *pool.driver_entities(vehicle),
        *cameras,
        *entities.recorder(["clock"]).execute(context),
    ]
    parameters = {node._Node__node_name: parameters_of(node, context) for node in nodes}

    assert len(parameters) == len(nodes)
    assert math.isnan(parameters["sub_mission_restart"]["start_heading"])
    assert parameters["sub_mission_restart"]["run_time"] == 900.0
    obstacles = parameters["sub_mission_restart"]["obstacles"]
    assert {"slalom_* 1.524 0.02", "table 0.0 0.72 0.11"} <= set(obstacles)
    assert parameters["ping_detector"]["frequency"] == 35000.0
    assert parameters["recorder"]["record"] is False
    # The sensor is above and behind base_link
    x, _, z = parameters["sub_low"]["depth_sensor_position"]
    assert x < -0.3 and z > 0.1


def mission(**values) -> tuple[str, dict] | None:
    """The node that runs it, or waits for one to be named, and its parameters."""
    common = load_python_launch_file_as_module(str(LAUNCH_DIR / "common_launch.py"))
    context = configured(**values)
    nodes = common._mission(context)
    return (nodes[0]._Node__node_name, parameters_of(nodes[0], context)) if nodes else None


def test_the_mission_gets_the_seasons_numbers():
    game = load_game()
    _, parameters = mission(mission="competition", left_role="SEARCH")
    assert parameters["sizes"] == tuple(f"{name} {size}" for name, size in game.sizes.items())
    assert parameters["run_time"] == game.limits["run_time"]
    assert parameters["floor"] == pytest.approx(0.4 - game.pool_depth, abs=1e-3)
    assert parameters["left_role"] == "SEARCH"
    _, parameters = mission(mission="competition", run_time="720")
    assert parameters["run_time"] == 720.0 and parameters["left_role"] == ""


@pytest.mark.parametrize("none", ["", "none"])
def test_the_supervisor_waits_for_a_mission_to_be_named(none):
    name, parameters = mission(mission=none, restart="true")
    assert name == "sub_mission_restart" and parameters["mission"] == ""
    assert mission(mission=none, restart="false") is None


def test_it_listens_only_for_a_known_pinger():
    common = load_python_launch_file_as_module(str(LAUNCH_DIR / "common_launch.py"))
    assert common._acoustics(configured()) == []
    # Not without hydrophones, which it should say rather than leave out
    with pytest.raises(ValueError, match="no hydrophones"):
        common._acoustics(configured(pinger_frequency="35000"))
    assert len(common._acoustics(configured(pinger_frequency="35000", hydrophones="samples"))) == 2
    assert len(common._acoustics(configured(pinger_frequency="35000", hydrophones="pings"))) == 1


@pytest.mark.parametrize("sim, label", [("true", "sim_b"), ("false", "marlin_v3")])
def test_the_recorder_builds(sim, label):
    context = configured(use_sim_time=sim, mission="a/b.xml")
    [node] = entities.recorder(["clock"]).execute(context)
    parameters = parameters_of(node, context)
    assert parameters["label"] == label
    assert parameters["sim"] is (sim == "true") and parameters["use_sim_time"] is False
    context.launch_configurations["mission"] = "none"
    [node] = entities.recorder([]).execute(context)
    assert parameters_of(node, context)["label"] == ("sim" if sim == "true" else "marlin_v3")


def test_a_bag_says_what_it_was_made_with():
    """Else nobody can make the same course again from it, as training/from_sim.py does."""
    description = get_launch_description_from_python_launch_file(str(LAUNCH_DIR / "sim_launch.py"))
    declared = {argument.name for argument in description.get_launch_arguments()}
    recorded = set(entities._RUN_ARGUMENTS)
    # How it was run, watched and stored
    others = {"restart", "record", "bag_dir", "score_dir", "jpeg_quality", "vision_device"}
    others |= {"foxglove_port", "foxglove_compression", "groot_port", "use_sim_time", "headless"}
    others |= {"offscreen", "window_width", "window_height", "rendering_quality", "lock_step"}
    others |= {"realtime_factor", "segmentation_camera", "depth_camera"}
    assert declared == recorded | others and not recorded & others
    script = PACKAGE.parent / "sub_vision" / "training" / "from_sim.py"
    [needed] = re.findall(r"^ARGUMENTS = \((.*)\)$", script.read_text(), re.MULTILINE)
    assert set(re.findall(r'"(\w+)"', needed)) <= recorded


def test_course_maps_are_found_by_name_or_path(tmp_path):
    assert entities.find_course_map("none") == entities.find_course_map("") == ""
    (tmp_path / "map.yaml").touch()
    assert entities.find_course_map(str(tmp_path / "map.yaml")) == str(tmp_path / "map.yaml")
    with pytest.raises(ValueError, match="no course map nowhere"):
        entities.find_course_map("nowhere")


def test_the_simulator_offers_every_dock():
    sim = load_python_launch_file_as_module(str(LAUNCH_DIR / "sim_launch.py"))
    template = PACKAGE.parent / "sub_sim" / "sub_sim" / "scenarios" / "woollett.scn.j2"
    docks = template.read_text().split("set docks = {")[1].split("} %}")[0]
    assert set(sim.COURSES) == set(re.findall(r'^\s*"(\w+)":', docks, re.MULTILINE))


def simulated(sim, monkeypatch, tmp_path, **values) -> dict[str, str]:
    """The launch configurations that sim_launch.py works out for common_launch.py."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    context = LaunchContext()
    for entity in sim.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
    context.launch_configurations.update(values)
    for step in (sim._render_scn, sim._simulated):
        for action in step(context):
            if isinstance(action, SetLaunchConfiguration):
                action.execute(context)
    return context.launch_configurations


@pytest.mark.parametrize("coin, turned", [("none", 0.0), ("heads", 90.0), ("tails", 180.0)])
def test_the_simulator_tells_the_mission_how_the_coin_fell(coin, turned, monkeypatch, tmp_path):
    sim = load_python_launch_file_as_module(str(LAUNCH_DIR / "sim_launch.py"))
    config = simulated(sim, monkeypatch, tmp_path, course="M1", seed="1", coin_flip=coin)
    # The gate is at most 25 degrees off the way out from the dock
    assert abs(math.degrees(float(config["start_heading"]))) == pytest.approx(turned, abs=25.0)


def test_the_simulator_has_what_it_is_told_to(monkeypatch, tmp_path):
    sim = load_python_launch_file_as_module(str(LAUNCH_DIR / "sim_launch.py"))
    config = simulated(sim, monkeypatch, tmp_path, course="D1", headless="true")
    assert config["simulated_capabilities"] == ""  # what vehicle.yaml says is fitted, and no more
    assert config["vision"] == "simulated"
    assert float(config["pinger_frequency"]) == 0.0
    config = simulated(
        sim,
        monkeypatch,
        tmp_path,
        course="D1",
        grabber="true",
        pinger="random",
        start_heading="nan",
    )
    assert config["simulated_capabilities"] == "grabber hydrophones"
    assert float(config["pinger_frequency"]) == 35000.0  # section D's
    assert config["start_heading"] == "nan"


def test_the_score_tool_asks_for_what_the_simulator_takes(tmp_path):
    batch = score.Batch(score.parse(["--out", str(tmp_path)]))
    command = batch.command(score.Run("D1", "SURVEY", 0, "none"), tmp_path)
    asked = {argument.partition(":=")[0] for argument in command if ":=" in argument}
    description = get_launch_description_from_python_launch_file(str(LAUNCH_DIR / "sim_launch.py"))
    assert asked <= {argument.name for argument in description.get_launch_arguments()}


def test_description_entities_build():
    common = load_python_launch_file_as_module(str(LAUNCH_DIR / "common_launch.py"))
    context = LaunchContext()
    context.launch_configurations["robot_name"] = "marlin_v3"
    [container] = common._description(context)
    assert container is not None


def test_an_interrupt_in_the_middle_of_a_shutdown_raises_nothing():
    """launch hears of it by itself. A KeyboardInterrupt there would lose the step it is at."""
    before = signal.getsignal(signal.SIGINT)
    try:
        entities.interrupted_in_order().execute(LaunchContext())
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.01)
    finally:
        signal.signal(signal.SIGINT, before)
