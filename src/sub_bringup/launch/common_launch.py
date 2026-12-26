from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_context import LaunchContext
from launch.substitutions import LaunchConfiguration, NotEqualsSubstitution
from launch_ros.actions import ComposableNodeContainer, Node, SetParameter
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from sub_acoustics.simulate import SQUARE
from sub_bringup.entities import (
    common_launch_arguments,
    find_course_map,
    interrupted_in_order,
)
from sub_description.game import load_game
from sub_description.urdf import urdf
from sub_description.vehicle import load_vehicle

# [s] Without the EKF or sub_control the thrusters are off and the hull floats up: from 1 m deep, out
# of the water, and so out of the run, in about 5 s.
RESPAWN_DELAY = 0.5
# [m] The least that a mission keeps between base_link and the pool's floor. The hull reaches 0.21 m
# below base_link.
FLOOR_CLEARANCE = 0.4
# For what can wait when the processors are busy: the estimate and the controller cannot.
AFTER_CONTROL = "nice -n 5"


def _description(context: LaunchContext):
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))
    return [
        ComposableNodeContainer(
            package="rclcpp_components",
            executable="component_container",
            name="description_container",
            namespace=vehicle.name,
            output="both",
            composable_node_descriptions=[
                ComposableNode(
                    package="robot_state_publisher",
                    plugin="robot_state_publisher::RobotStatePublisher",
                    name="robot_state_publisher",
                    namespace=vehicle.name,
                    parameters=[
                        {
                            "robot_description": urdf(vehicle),
                            "frame_prefix": f"{vehicle.name}/",
                            "use_sim_time": False,
                        }
                    ],
                ),
                ComposableNode(
                    package="tf2_ros",
                    plugin="tf2_ros::StaticTransformBroadcasterNode",
                    name="odom_static_transform",
                    namespace=vehicle.name,
                    parameters=[
                        {
                            "frame_id": "map",
                            "child_frame_id": vehicle.frame("odom"),
                            "use_sim_time": False,
                        }
                    ],
                ),
            ],
            ros_arguments=["--disable-stdout-logs"],
        )
    ]


def _sub_control(context: LaunchContext):
    robot_name = LaunchConfiguration("robot_name").perform(context)
    vehicle = load_vehicle(robot_name)
    config = Path(get_package_share_directory("sub_bringup")) / "config"
    # The vehicle's own first: a profile may have another value for it, as the simulator's does. That
    # is in sub_bringup's config, or anywhere by an absolute path.
    files = [
        config / "control" / "vehicle.yaml",
        config / LaunchConfiguration("gains").perform(context),
    ]
    for file in files:
        if not file.is_file():
            raise ValueError(f"gains: there is no {file}. If it is new, a build installs it")
    if files[0] == files[1]:
        raise ValueError(f"gains: {files[0].name} has none. It is loaded before each profile")

    return [
        Node(
            package="sub_control",
            executable="sub_control",
            name="sub_control",
            namespace=robot_name,
            output="both",
            # Takes the run up again if it is back within safety.resume_after_crash.
            respawn=True,
            respawn_delay=RESPAWN_DELAY,
            parameters=[
                *map(str, files),
                vehicle.thruster_layout(),
            ],
        )
    ]


def _vision(context: LaunchContext):
    if LaunchConfiguration("vision").perform(context) != "models":
        return []  # sim_launch.py's sim_perception publishes the props
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))
    return [
        Node(
            package="sub_vision",
            executable="sub_vision",
            name="sub_vision",
            namespace=vehicle.name,
            output="screen",
            # It forgets the props it saw, but not the mission, which keeps the last it was told. The course map and the heading
            # that the crew chose it finds again.
            respawn=True,
            respawn_delay=1.0,
            prefix=AFTER_CONTROL,
            parameters=[
                FindPackageShare("sub_bringup") / "config" / "sub_vision.yaml",
                {
                    "device": LaunchConfiguration("vision_device"),
                    "game": LaunchConfiguration("game"),
                    "course_map": find_course_map(
                        LaunchConfiguration("course_map").perform(context)
                    ),
                    # Which gate is ours
                    "start_heading": ParameterValue(
                        LaunchConfiguration("start_heading"), value_type=float
                    ),
                    # What a camera without a calibration is taken to see [deg]
                    **{
                        f"{name}.horizontal_fov": vehicle.devices[name].camera.horizontal_fov
                        for name in ("front_camera", "down_camera")
                    },
                },
            ],
        )
    ]


def _acoustics(context: LaunchContext):
    frequency = float(LaunchConfiguration("pinger_frequency").perform(context))
    if not frequency:
        return []
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))
    simulated = LaunchConfiguration("hydrophones", default="").perform(context)
    calibration = None if simulated else vehicle.calibration("hydrophones")
    if "hydrophones" in vehicle.devices:
        positions = vehicle.devices["hydrophones"].positions
    elif simulated:
        positions = SQUARE
    else:
        raise ValueError(f"pinger_frequency: {vehicle.name}'s description has no hydrophones")
    common = {
        "package": "sub_acoustics",
        "namespace": vehicle.name,
        "output": "both",
        "respawn": True,
        "respawn_delay": 1.0,
        "prefix": AFTER_CONTROL,
        # numpy would take every core for matrices of a few numbers.
        "additional_env": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    }
    nodes = [
        Node(
            executable="pinger_locator",
            name="pinger_locator",
            parameters=[{"game": LaunchConfiguration("game"), "use_sim_time": False}],
            **common,
        )
    ]
    if simulated != "pings":  # else sim_hydrophones works out the bearings itself
        nodes.append(
            Node(
                executable="ping_detector",
                name="ping_detector",
                parameters=[
                    {
                        "frequency": frequency,
                        "period": ParameterValue(
                            LaunchConfiguration("pinger_period"), value_type=float
                        ),
                        "positions": [coordinate for place in positions for coordinate in place],
                        "calibration": str(calibration or ""),
                    }
                ],
                **common,
            )
        )
    return nodes


def _mission(context: LaunchContext):
    mission = LaunchConfiguration("mission").perform(context)
    mission = "" if mission == "none" else mission
    supervised = IfCondition(LaunchConfiguration("restart")).evaluate(context)
    if not mission and not supervised:
        return []  # sub_mission_restart is there without one too, as run_config may name one
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))
    game = load_game(LaunchConfiguration("game").perform(context))
    run_time = LaunchConfiguration("run_time").perform(context) or game.limits["run_time"]
    simulated = LaunchConfiguration("simulated_capabilities", default="").perform(context)
    return [
        Node(
            package="sub_mission",
            executable="restart" if supervised else "mission",
            name="sub_mission_restart" if supervised else "sub_mission",
            namespace=vehicle.name,
            output="screen",
            respawn=supervised,
            respawn_delay=1.0,
            parameters=[
                {
                    "mission": mission,
                    "role": LaunchConfiguration("role"),
                    "left_role": LaunchConfiguration("left_role", default=""),
                    "start_heading": ParameterValue(
                        LaunchConfiguration("start_heading"), value_type=float
                    ),
                    "run_time": float(run_time),
                    "start_delay": ParameterValue(
                        LaunchConfiguration("start_delay"), value_type=float
                    ),
                    "floor": round(FLOOR_CLEARANCE - game.pool_depth, 3),
                    # An empty list has no type, and launch refuses it
                    "capabilities": [*vehicle.capabilities, *simulated.split()] or [""],
                    "obstacles": [
                        " ".join(map(str, (prop, *place)))
                        for prop, places in game.obstacles.items()
                        for place in places
                    ]
                    or [""],
                    "sizes": [f"{name} {size}" for name, size in game.sizes.items()],
                    "groot_port": ParameterValue(LaunchConfiguration("groot_port"), value_type=int),
                }
            ],
        )
    ]


def generate_launch_description():
    robot_name = LaunchConfiguration("robot_name")
    use_sim_time = LaunchConfiguration("use_sim_time")
    config = FindPackageShare("sub_bringup") / "config"

    ekf_node = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        namespace=robot_name,
        output="both",
        # It comes back counting from zero, which sub_control notices and announces (control/pose_reset).
        respawn=True,
        respawn_delay=RESPAWN_DELAY,
        parameters=[
            config / "ekf.yaml",
            # No absolute reference (e.g. GPS), so world_frame is odom, not map
            {
                "odom_frame": [robot_name, "/odom"],
                "base_link_frame": [robot_name, "/base_link"],
                "world_frame": [robot_name, "/odom"],
            },
        ],
        # What it expects of x and y between DVL velocities
        remappings=[("cmd_vel", "control/expected_velocity")],
        # INFO logs every set_pose request in full
        ros_arguments=["--log-level", "warn"],
    )

    diagnostic_aggregator = Node(
        package="diagnostic_aggregator",
        executable="aggregator_node",
        name="diagnostic_aggregator",
        output="log",
        respawn=True,
        respawn_delay=1.0,
        parameters=[config / "diagnostics.yaml"],
    )

    foxglove_bridge = Node(
        package="foxglove_bridge",
        executable="foxglove_bridge",
        name="foxglove_bridge",
        condition=IfCondition(NotEqualsSubstitution(LaunchConfiguration("foxglove_port"), "0")),
        respawn=True,
        respawn_delay=1.0,
        prefix=AFTER_CONTROL,
        parameters=[
            {
                "port": ParameterValue(LaunchConfiguration("foxglove_port"), value_type=int),
                "use_compression": ParameterValue(
                    LaunchConfiguration("foxglove_compression"), value_type=bool
                ),
                # The defaults take 11% of a core while idle.
                "num_threads": 2,
            }
        ],
        # Defaults to a thread per core.
        additional_env={"TOKIO_WORKER_THREADS": "2"},
        ros_arguments=["--disable-stdout-logs"],
    )

    return LaunchDescription(
        [
            *common_launch_arguments(),
            interrupted_in_order(),
            # Stops OpenCV's OpenMP threads busy-waiting between frames, on cores the controller needs.
            SetEnvironmentVariable("OMP_WAIT_POLICY", "PASSIVE"),
            # Applies to every node launched after this.
            SetParameter("use_sim_time", ParameterValue(use_sim_time, value_type=bool)),
            OpaqueFunction(function=_description),
            ekf_node,
            OpaqueFunction(function=_sub_control),
            OpaqueFunction(function=_vision),
            OpaqueFunction(function=_acoustics),
            OpaqueFunction(function=_mission),
            diagnostic_aggregator,
            foxglove_bridge,
        ]
    )
