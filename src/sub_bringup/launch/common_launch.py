"""What the vehicle and the simulator both run. vehicle_launch.py and sub_sim's sim_launch.py include
it after they have pushed the vehicle's namespace. Where they declare one of its arguments first,
their default counts. sim_launch.py also sets vision, vision_device, capabilities and bag_exclude,
which here have the vehicle's as defaults."""

import signal

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_context import LaunchContext
from launch.substitutions import (
    EqualsSubstitution,
    LaunchConfiguration,
    NotEqualsSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from sub_description.game import load_game
from sub_description.urdf import urdf
from sub_description.vehicle import load_vehicle

# [s] Without the EKF or sub_control the hull floats up: from 1 m deep, out of the run in about 5 s.
RESPAWN_DELAY = 0.5
# [m] The least from base_link to the pool's floor. The hull reaches 0.21 m below base_link.
FLOOR_CLEARANCE = 0.4
# For what can wait when the processors are busy: the estimate and the controller cannot.
LOW_PRIORITY = "nice -n 5"


def disable_keyboard_interrupt(context: LaunchContext) -> None:
    """launch hears of them by itself. Python's KeyboardInterrupt on top can cut its shutdown short, and
    then it hangs: https://github.com/ros2/launch/issues/1078"""
    signal.signal(signal.SIGINT, lambda *_: None)


def generate_launch_description():
    vehicle, game = load_vehicle(), load_game()
    config = FindPackageShare("sub_bringup") / "config"
    gains = (get_package_share_path("sub_bringup") / "config" / "control").glob("gains*.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "mission",
                default_value="",
                description="Mission tree, by name or path; without one a release does nothing",
            ),
            DeclareLaunchArgument(
                "role",
                default_value="SURVEY",
                choices=sorted(game.roles),
                description="Role that the mission takes through the gate",
            ),
            DeclareLaunchArgument(
                "start_heading",
                default_value="nan",
                description="Bearing of the gate at the release [rad]: 0 ahead, 1.5708 left, nan unknown",
            ),
            DeclareLaunchArgument(
                "left_role",
                default_value="",
                choices=["", *sorted(game.roles)],
                description="Whose pictures hang on the gate's left, for a mission that cannot read them",
            ),
            DeclareLaunchArgument(
                "run_time",
                default_value=str(game.limits["run_time"]),
                description="How long the run may take [s]",
            ),
            DeclareLaunchArgument(
                "course_map",
                default_value="",
                description="File with the props' expected places, as vision/save_map writes it",
            ),
            DeclareLaunchArgument(
                "gains",
                default_value="gains.yaml",
                choices=sorted(path.name for path in gains),
                description="Control profile, in config/control",
            ),
            DeclareLaunchArgument(
                "record",
                default_value="false",
                choices=["true", "false"],
                description="Record each run into a bag; the recorder's parameter of this name changes it",
            ),
            DeclareLaunchArgument(
                "groot_port", default_value="5555", description="Of Groot2's live view, 0 for none"
            ),
            DeclareLaunchArgument(
                "foxglove_port",
                default_value="8765",
                description="Of the Foxglove bridge, 0 for none",
            ),
            OpaqueFunction(function=disable_keyboard_interrupt),
            # Stops OpenCV's OpenMP threads busy-waiting between frames, on cores the controller needs.
            SetEnvironmentVariable("OMP_WAIT_POLICY", "PASSIVE"),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="both",
                parameters=[
                    {"robot_description": urdf(vehicle), "frame_prefix": f"{vehicle.name}/"}
                ],
            ),
            Node(
                package="robot_localization",
                executable="ekf_node",
                name="ekf_filter_node",
                output="both",
                # It comes back at the origin, which sub_control notices and announces (control/pose_reset).
                respawn=True,
                respawn_delay=RESPAWN_DELAY,
                parameters=[
                    config / "ekf.yaml",
                    {
                        "odom_frame": vehicle.frame("odom"),
                        # Nothing gives an absolute position, so the world is odom, not map
                        "world_frame": vehicle.frame("odom"),
                        "base_link_frame": vehicle.frame("base_link"),
                    },
                ],
                # What it expects of x and y between DVL velocities
                remappings=[("cmd_vel", "control/expected_velocity")],
                # INFO logs every set_pose request in full
                ros_arguments=["--log-level", "warn"],
            ),
            Node(
                package="sub_control",
                executable="sub_control",
                name="sub_control",
                output="both",
                # Takes the run up again if it is back within safety.resume_after_crash.
                respawn=True,
                respawn_delay=RESPAWN_DELAY,
                parameters=[
                    # The vehicle's own first: the simulator's profile has other values for some of it.
                    config / "control" / "vehicle.yaml",
                    config / "control" / LaunchConfiguration("gains"),
                    vehicle.thruster_layout(),
                ],
            ),
            Node(
                condition=IfCondition(
                    EqualsSubstitution(LaunchConfiguration("vision", default="models"), "models")
                ),
                package="sub_vision",
                executable="sub_vision",
                name="sub_vision",
                output="both",
                respawn=True,
                respawn_delay=1.0,
                prefix=LOW_PRIORITY,
                parameters=[
                    config / "sub_vision.yaml",
                    {
                        # With gpu, a network that runs on the CPU is an error on /diagnostics.
                        "device": LaunchConfiguration("vision_device", default="gpu"),
                        "course_map": LaunchConfiguration("course_map"),
                        # What a camera without a calibration is taken to see [deg]
                        **{
                            f"{name}.horizontal_fov": vehicle.devices[name].camera.horizontal_fov
                            for name in ("front_camera", "down_camera")
                        },
                    },
                ],
            ),
            # Starts the mission's own process at each release
            Node(
                package="sub_mission",
                executable="restart",
                name="sub_mission_restart",
                output="both",
                respawn=True,
                respawn_delay=1.0,
                parameters=[
                    {
                        "mission": LaunchConfiguration("mission"),
                        "role": LaunchConfiguration("role"),
                        "left_role": LaunchConfiguration("left_role"),
                        "start_heading": ParameterValue(
                            LaunchConfiguration("start_heading"), value_type=float
                        ),
                        "run_time": ParameterValue(
                            LaunchConfiguration("run_time"), value_type=float
                        ),
                        # launch refuses an empty list.
                        "capabilities": LaunchConfiguration(
                            "capabilities", default=str([*vehicle.capabilities] or [""])
                        ),
                        "floor": FLOOR_CLEARANCE - game.pool_depth,  # [m] base_link's lowest z
                        # "<prop> <left> <radius> [<top>]", as Game.obstacles has them
                        "obstacles": [
                            " ".join(map(str, (prop, *place)))
                            for prop, places in game.obstacles.items()
                            for place in places
                        ]
                        or [""],
                        "sizes": [f"{name} {size}" for name, size in game.sizes.items()],
                        "groot_port": LaunchConfiguration("groot_port"),
                    }
                ],
            ),
            Node(
                package="sub_bringup",
                executable="recorder",
                name="recorder",
                output="both",
                respawn=True,
                respawn_delay=5.0,
                prefix=LOW_PRIORITY,
                parameters=[
                    {
                        "record": LaunchConfiguration("record"),
                        # Keeps the front camera as JPEG, and the down camera raw: JPEG would lose the
                        # colour of its Bayer images.
                        "exclude_regex": LaunchConfiguration(
                            "bag_exclude",
                            default="/(compressedDepth|theora|zstd|front_camera/image_raw|down_camera/image_raw/compressed)$",
                        ),
                    }
                ],
            ),
            Node(
                package="diagnostic_aggregator",
                executable="aggregator_node",
                name="diagnostic_aggregator",
                output="log",
                respawn=True,
                respawn_delay=1.0,
                parameters=[config / "diagnostics.yaml"],
            ),
            Node(
                condition=IfCondition(
                    NotEqualsSubstitution(LaunchConfiguration("foxglove_port"), "0")
                ),
                package="foxglove_bridge",
                executable="foxglove_bridge",
                name="foxglove_bridge",
                output="log",
                respawn=True,
                respawn_delay=1.0,
                prefix=LOW_PRIORITY,
                parameters=[
                    # The default threads take 11% of a core while idle.
                    {"port": LaunchConfiguration("foxglove_port"), "num_threads": 2}
                ],
                # Defaults to a thread per core.
                additional_env={"TOKIO_WORKER_THREADS": "2"},
            ),
        ]
    )
