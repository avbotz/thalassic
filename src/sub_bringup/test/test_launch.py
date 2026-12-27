"""What the launch files start, and the settings that have to agree with each other."""

import math
import re
from itertools import pairwise
from pathlib import Path

import pytest
import yaml
from launch import LaunchDescription, LaunchService
from launch.actions import ExecuteLocal, IncludeLaunchDescription
from launch.logging import launch_config

from sub_description.game import load_game
from sub_description.vehicle import Vehicle, load_vehicle

PACKAGE = Path(__file__).resolve().parents[1]
CONFIG = PACKAGE / "config"
PROFILES = sorted(path.name for path in (CONFIG / "control").glob("gains*.yaml"))


def read_parameters(file: Path) -> dict:
    """By their full names, from a file for one node, as launch writes them too."""

    def flat(parameters: dict, prefix="") -> dict:
        found = {}
        for name, value in parameters.items():
            found |= (
                flat(value, f"{prefix}{name}.")
                if isinstance(value, dict)
                else {prefix + name: value}
            )
        return found

    [node] = yaml.unsafe_load(file.read_text()).values()  # launch writes Python's tuples
    return flat(node["ros__parameters"])


@pytest.fixture
def camera_driver(tmp_path, monkeypatch):
    """A stand-in for the down camera's, which not every computer has built."""
    package = tmp_path / "share/ament_index/resource_index/packages/spinnaker_camera_driver"
    program = tmp_path / "lib/spinnaker_camera_driver/camera_driver_node"
    for file in (package, program):
        file.parent.mkdir(parents=True)
        file.touch(mode=0o755)
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path), prepend=":")


@pytest.fixture
def launch(camera_driver, monkeypatch):
    """Resolves the vehicle's launch with these arguments, but starts nothing. Returns its exit status
    and, by node, the parameters that its process would get."""
    nodes = {}

    def resolve(process: ExecuteLocal, context) -> None:
        process.prepare(context)
        command = process.process_description.final_cmd
        name = next(word for word in command if word.startswith("__ns:=")).removeprefix("__ns:=")
        name += "/" + next(w for w in command if w.startswith("__node:=")).removeprefix("__node:=")
        nodes[name] = {}
        for option, value in pairwise(command):
            if option == "--params-file":
                nodes[name] |= read_parameters(Path(value))

    def launch(*arguments: str) -> tuple[int, dict[str, dict]]:
        include = IncludeLaunchDescription(
            str(PACKAGE / "launch" / "vehicle_launch.py"),
            launch_arguments=[argument.split(":=") for argument in arguments],
        )
        service = LaunchService(argv=arguments)
        service.include_launch_description(LaunchDescription([include]))
        return service.run(), nodes

    monkeypatch.setattr(ExecuteLocal, "execute", resolve)
    return launch


def test_the_vehicle_starts_everything_with_its_settings(launch):
    status, nodes = launch(
        "mission:=competition", "role:=SEARCH", "start_heading:=0", "record:=true"
    )
    assert status == 0
    assert {name.rpartition("/")[2] for name in nodes} == {
        "robot_state_publisher",
        "ekf_filter_node",
        "sub_control",
        "sub_vision",
        "sub_mission_restart",
        "recorder",
        "diagnostic_aggregator",
        "foxglove_bridge",
        "sub_low",
        "naviguider_imu_driver",
        "waterlinked_dvl_driver",
        "logitech_c922_driver",
        "down_camera",
    }
    assert all(name.startswith("/marlin_v3/") for name in nodes)

    mission = nodes["/marlin_v3/sub_mission_restart"]
    assert (mission["mission"], mission["role"]) == ("competition", "SEARCH")
    assert mission["start_heading"] == 0.0 and isinstance(mission["start_heading"], float)
    assert mission["run_time"] == load_game().limits["run_time"]
    assert mission["capabilities"] == ("torpedoes", "droppers")
    assert {"slalom_* 1.524 0.02", "table 0.0 0.72 0.11"} <= set(mission["obstacles"])
    assert -load_game().pool_depth < mission["floor"] < -1.0

    ekf = nodes["/marlin_v3/ekf_filter_node"]
    assert ekf["odom_frame"] == ekf["world_frame"] == "marlin_v3/odom"
    control = nodes["/marlin_v3/sub_control"]
    assert control["gains.x.kp"] == read_parameters(CONFIG / "control/gains.yaml")["gains.x.kp"]
    assert [*control["thruster_names"]] == [t.name for t in load_vehicle().thrusters]
    assert nodes["/marlin_v3/recorder"]["record"] is True
    # The sensor is above and behind base_link
    x, _, z = nodes["/marlin_v3/sub_low"]["depth_sensor_position"]
    assert x < -0.3 and z > 0.1


def test_without_arguments_nothing_is_assumed(launch):
    status, nodes = launch()
    mission = nodes["/marlin_v3/sub_mission_restart"]
    assert status == 0 and mission["mission"] == mission["left_role"] == ""
    assert math.isnan(mission["start_heading"])
    assert nodes["/marlin_v3/sub_vision"]["course_map"] == ""
    assert nodes["/marlin_v3/recorder"]["record"] is False


@pytest.mark.parametrize(
    "argument, complaint",
    [
        ("misson:=gate", "unknown launch arguments: misson"),
        ("role:=REPAIR", "'SEARCH', 'SURVEY'"),
        # launch only warns of a missing parameter file, and sub_control would fly on its defaults.
        ("gains:=gains_nonsense.yaml", "gains_pool_2026.yaml"),
    ],
)
def test_a_wrong_argument_stops_the_launch(launch, argument, complaint):
    status, nodes = launch(argument)
    assert status == 1 and "/marlin_v3/sub_control" not in nodes
    assert complaint in Path(launch_config.get_log_file_path()).read_text()


def test_a_profile_wins_over_the_vehicles_own(launch):
    """The simulator's thrusters and clock are not the vehicle's."""
    _, nodes = launch("gains:=gains_sim.yaml")
    profile = read_parameters(CONFIG / "control/gains_sim.yaml")
    assert (
        nodes["/marlin_v3/sub_control"]["safety.max_stamp_lead"] == profile["safety.max_stamp_lead"]
    )


def test_a_vehicle_without_actuators_starts_too(launch, monkeypatch):
    monkeypatch.setattr(Vehicle, "capabilities", ())
    status, nodes = launch()
    assert status == 0 and nodes["/marlin_v3/sub_mission_restart"]["capabilities"] == ("",)


def test_ros2_launchs_own_prefix_is_let_through(launch):
    assert launch("launch-prefix:=gdb")[0] == 0


# Settings


def test_what_is_the_vehicles_is_in_no_profile():
    """Else a thruster that died is well again with the next profile, and nobody is told."""
    vehicle = set(read_parameters(CONFIG / "control/vehicle.yaml"))
    assert {"current_limit", "safety.min_depth", "thrusters.aft_stbd_vert.health"} < vehicle
    # The simulator's thrusters and clock are its own.
    own = {"thruster_voltage", "safety.resume_after_crash", "safety.max_stamp_lead"}
    for profile in PROFILES:
        names = set(read_parameters(CONFIG / "control" / profile))
        allowed = own if profile == "gains_sim.yaml" else set()
        assert vehicle & names == allowed, profile
        # One missing a parameter falls back to sub_control's default.
        assert names - allowed == set(read_parameters(CONFIG / "control/gains.yaml")), profile


def test_the_vehicles_file_names_its_thrusters():
    """sub_control silently ignores the health of a thruster it does not have."""
    names = {t.name for t in load_vehicle().thrusters}
    parameters = read_parameters(CONFIG / "control/vehicle.yaml")
    assert {name.split(".")[1] for name in parameters if name.startswith("thrusters.")} == names


def test_the_ekf_expects_what_sub_control_means():
    """control/expected_velocity is worked out for one gain of the EKF's model of x, y and z."""
    ekf = yaml.safe_load((CONFIG / "ekf.yaml").read_text())["/**"]["ros__parameters"]
    source = PACKAGE.parent / "sub_control" / "sub_control" / "src" / "sub_control.cpp"
    [gain] = re.findall(r"EKF_ACCELERATION_GAIN = ([\d.]+);", source.read_text())
    assert ekf["control_config"] == [True] * 3 + [False] * 3
    assert ekf["acceleration_gains"][:3] == ekf["deceleration_gains"][:3] == [float(gain)] * 3


def test_the_ekf_comes_back_to_the_imus_heading():
    """However far it has strayed: as long as it takes none, its variance grows by the process
    noise."""
    ekf = yaml.safe_load((CONFIG / "ekf.yaml").read_text())["/**"]["ros__parameters"]
    noise = float(ekf["process_noise_covariance"][5])  # PyYAML has 2e-6 for text
    gate = ekf["imu0_pose_rejection_threshold"]
    assert (math.pi / gate) ** 2 / noise < 6.0  # [s]
    # And one garbled line from the IMU stays outside of it, 0.01 s after the last good one
    assert 5.0 < math.degrees(gate * math.sqrt(noise * 0.01)) < 20.0


def test_a_sub_control_that_takes_up_a_run_has_missed_no_kill():
    """The board goes on saying killed for 3 s after a release (ESC_INIT_MS in the firmware): one that
    is back in that time still hears it."""
    parameters = read_parameters(CONFIG / "control/vehicle.yaml")
    assert 0.0 < parameters["safety.resume_after_crash"] <= 3.0
