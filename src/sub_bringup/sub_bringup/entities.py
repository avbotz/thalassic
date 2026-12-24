"""The launch arguments, checks and bag recorder the launch files share."""

import difflib
import fcntl
import os
import signal
import threading
from collections.abc import Sequence
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_context import LaunchContext
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from sub_description.game import DEFAULT_GAME


def common_launch_arguments(
    use_sim_time: str = "false",
    foxglove_compression: str = "true",
    restart: str = "false",
    vision_device: str = "auto",
    gains: str = "control/gains.yaml",
    vision: str = "models",
    course_map: str = "",
    start_heading: str = "nan",
    left_role: str = "",
) -> list[DeclareLaunchArgument]:
    """Declared by every launch file; the first to declare them sets the defaults."""
    return [
        DeclareLaunchArgument(
            "robot_name",
            default_value="marlin_v3",
            description="Vehicle to launch",
        ),
        DeclareLaunchArgument(
            "mission",
            default_value="",
            description="Mission tree to execute (name or path), or none: a release does nothing",
        ),
        DeclareLaunchArgument(
            "role",
            default_value="SURVEY",
            choices=["SURVEY", "SEARCH"],
            description="Role the mission takes through the gate",
        ),
        DeclareLaunchArgument(
            "start_heading",
            default_value=start_heading,
            description=(
                "Where the gate is from the vehicle's nose at the release [rad, counter-clockwise]: "
                "0 for straight ahead, 1.5708 for on its left; nan if unknown; auto, in the "
                "simulator, where it is"
            ),
        ),
        DeclareLaunchArgument(
            "left_role",
            default_value=left_role,
            choices=sorted({"", "SURVEY", "SEARCH", left_role}),
            description=(
                "Whose pictures hang on the gate's left as seen from the start, for a mission that "
                "cannot read them; empty if nobody has looked; auto, in the simulator, whose they "
                "are, if the crew of its conditions says so"
            ),
        ),
        DeclareLaunchArgument(
            "run_time",
            default_value="",
            description=(
                "How long the run may take [s]; the mission leaves out what no longer fits. Empty "
                "for as long as the game file has it"
            ),
        ),
        DeclareLaunchArgument(
            "start_delay",
            default_value="0.0",
            description=(
                "From the release, once the ESCs have started (3 s), to the first move [s]: for "
                "the diver to let go. The run's time goes on meanwhile"
            ),
        ),
        DeclareLaunchArgument(
            "game",
            default_value=DEFAULT_GAME,
            description="The season's props, sizes and points: a file in sub_description/games",
        ),
        DeclareLaunchArgument(
            "course_map",
            default_value=course_map,
            description=(
                "Where the props are expected: a name in sub_bringup's config/courses, or a file "
                "that vision/save_map wrote; or none"
            ),
        ),
        DeclareLaunchArgument(
            "vision",
            default_value=vision,
            choices=["auto", "models", "simulated"],
            description=(
                "Find props with the models, or from the simulator's truth through the same "
                "tracking; auto simulates them when there are no cameras"
            ),
        ),
        DeclareLaunchArgument(
            "pinger_frequency",
            default_value="0",
            description=(
                "Our course's pinger [Hz], announced at the venue, for a vehicle with hydrophones; "
                "0 does not listen"
            ),
        ),
        DeclareLaunchArgument(
            "pinger_period",
            default_value="2.0",
            description="Time between its pings [s], which may change from day to day",
        ),
        DeclareLaunchArgument(
            "restart",
            default_value=restart,
            description="Restart the mission when the kill switch is cycled",
        ),
        DeclareLaunchArgument(
            "groot_port",
            default_value="5555",
            description="Port of the mission's Groot2 live view; 0 turns it off",
        ),
        DeclareLaunchArgument(
            "foxglove_port",
            default_value="8765",
            description=(
                "Websocket port for the Foxglove bridge; change it to run two stacks, 0 for none"
            ),
        ),
        DeclareLaunchArgument(
            "foxglove_compression",
            default_value=foxglove_compression,
            description=(
                "Deflate the Foxglove bridge's messages, saving bandwidth but "
                "increasing CPU usage and latency"
            ),
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value=use_sim_time,
            description="Run every node on the simulator's /clock instead of the wall clock",
        ),
        DeclareLaunchArgument(
            "jpeg_quality",
            default_value="85",
            description="JPEG quality (1-100) of the cameras' compressed images",
        ),
        DeclareLaunchArgument(
            "gains",
            default_value=gains,
            description=(
                "Control profile (gains, vehicle model, trajectory limits), in sub_bringup's config"
            ),
        ),
        DeclareLaunchArgument(
            "vision_device",
            default_value=vision_device,
            choices=["auto", "gpu", "cpu"],
            description=(
                "Where sub_vision runs its models; without a working GPU, gpu runs them on the CPU "
                "as auto does, but as an error in /diagnostics"
            ),
        ),
        DeclareLaunchArgument(
            "record",
            default_value="false",
            description=(
                "Record into an MCAP bag under bag_dir; the recorder's parameter of the same name "
                "changes it at any time"
            ),
        ),
        DeclareLaunchArgument(
            "bag_dir",
            default_value=PathSubstitution(
                EnvironmentVariable("PIXI_PROJECT_ROOT", default_value=".")
            )
            / "bags",
            description="Folder containing bag files",
        ),
    ]


def find_course_map(name: str) -> str:
    """The path of a course map given by name or path; empty for `none`, as `course_map:=` is not
    something ros2 launch takes."""
    if name in ("", "none"):
        return ""
    installed = Path(get_package_share_directory("sub_bringup")) / "config" / "courses"
    for path in (Path(name).expanduser(), installed / f"{name}.yaml", installed / name):
        if path.is_file():
            return str(path.resolve())
    there = ", ".join(sorted(p.stem for p in installed.glob("*.yaml"))) or "none"
    raise ValueError(f"there is no course map {name}; installed: {there}")


def known_arguments_only(description: LaunchDescription) -> LaunchDescription:
    """`description`, refusing arguments it does not declare. launch ignores those, so
    `misson:=gate` would start a stack that looks healthy and does nothing at the release."""

    def check(context: LaunchContext):
        declared = [argument.name for argument in description.get_launch_arguments()]
        for argument in context.argv:
            name, given, _ = argument.partition(":=")
            if given and name not in declared and not name.startswith("launch-prefix"):
                close = difflib.get_close_matches(name, declared, n=1)
                hint = f"; did you mean {close[0]}?" if close else ""
                raise ValueError(f"there is no launch argument {name}{hint}")

    return LaunchDescription([OpaqueFunction(function=check), *description.entities])


def interrupted_in_order() -> OpaqueFunction:
    """Lets an interrupt end the launch, however often it comes. launch hears of a SIGINT by itself,
    but Python also raises KeyboardInterrupt wherever it is just then. A second one, and pixi passes
    on the Ctrl-C that has already reached us, loses a step of the shutdown: a node is not told to
    stop, and the launch never ends."""

    def handle(context: LaunchContext):
        if threading.current_thread() is threading.main_thread():
            # Not SIG_IGN, which the nodes would inherit
            signal.signal(signal.SIGINT, lambda *_: None)

    return OpaqueFunction(function=handle)


# Held until launch exits.
_stack_locks = []


def only_stack() -> OpaqueFunction:
    """Refuses to start a second stack on the vehicle: only the serial ports are locked, so two
    EKFs, controllers and missions would fight over it. An SSH session that looks dead often still
    runs the first."""

    def lock(context: LaunchContext):
        name = LaunchConfiguration("robot_name").perform(context)
        path = Path(f"/dev/shm/{name}-stack.{os.getuid()}.{os.environ.get('ROS_DOMAIN_ID') or 0}")
        file = path.open("a+")
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            file.seek(0)
            pid = file.read().strip() or "unknown"
            raise RuntimeError(
                f"a stack is already running (launch is process {pid}): stop it, or `pixi run reset`"
            ) from None
        file.truncate(0)
        file.write(str(os.getpid()))
        file.flush()
        _stack_locks.append(file)

    return OpaqueFunction(function=lock)


# Saved in the bag's metadata: all that says what was flown, and in what. training/from_sim.py makes
# the same course again by them.
_RUN_ARGUMENTS = (
    "robot_name",
    "mission",
    "role",
    "start_heading",
    "left_role",
    "run_time",
    "start_delay",
    "game",
    "course_map",
    "vision",
    "gains",
    "pinger_frequency",
    "pinger_period",
    "seed",
    "conditions",
    "course",
    "coin_flip",
    "random_role",
    "gate_passed",
    "pinger",
    "hydrophones",
    "grabber",
    "quality",
    "networks",
    "DX",
    "DY",
    "DZ",
    "DYAW",
    "appearance",
    "battery_voltage",
)


def recorder(exclude: Sequence[str]) -> OpaqueFunction:
    """Records while its parameter `record` says so. `exclude`: regexes matched against topic name
    endings."""

    def record(context: LaunchContext):
        config = context.launch_configurations
        sim = IfCondition(LaunchConfiguration("use_sim_time")).evaluate(context)
        # Not the mission on the vehicle: run_config changes that between the runs of one bag.
        mission = "" if config["mission"] == "none" else Path(config["mission"]).stem
        label = ["sim", mission] if sim else [config["robot_name"]]
        return [
            Node(
                package="sub_bringup",
                executable="recorder",
                name="recorder",
                namespace=config["robot_name"],
                output="screen",
                respawn=True,
                respawn_delay=5.0,
                parameters=[
                    {
                        "use_sim_time": False,
                        "sim": sim,
                        "record": ParameterValue(LaunchConfiguration("record"), value_type=bool),
                        "bag_dir": config["bag_dir"],
                        "label": "_".join(filter(None, label)),
                        # 1.4 GB in a run; acoustics/ping_samples has what is around each ping.
                        "exclude": ["hydrophones/samples", *exclude],
                        "custom_data": [
                            f"{key}={config[key]}" for key in _RUN_ARGUMENTS if config.get(key)
                        ],
                        "storage_config": FindPackageShare("sub_bringup")
                        / "config"
                        / "mcap_writer.yaml",
                    }
                ],
            )
        ]

    return OpaqueFunction(function=record)
