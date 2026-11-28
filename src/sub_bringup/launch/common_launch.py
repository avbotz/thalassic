from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import (
    AndSubstitution,
    LaunchConfiguration,
    NotEqualsSubstitution,
    NotSubstitution,
)
from launch_ros.actions import ComposableNodeContainer, Node, SetParameter
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue
from rclpy.parameter import parameter_dict_from_yaml_file

from sub_bringup.entities import common_launch_arguments, package_config
from sub_description.urdf import urdf
from sub_description.vehicle import Vehicle, load_vehicle


def _description(context, *_, **__):
    """The vehicle description's static transforms, in one process.

    robot_state_publisher publishes the frames below base_link from the description
    rendered as a URDF, which it also offers on robot_description (Foxglove shows the
    vehicle from it); a static transform publisher each of the rest (map to odom).
    Not on sim time: they publish once, and static transforms hold at any time, so
    on sim time they would only handle every /clock message.
    """
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))
    below_base_link = set(vehicle.tree("base_link"))
    static_transforms = []
    for mount in vehicle.mounts:
        if mount in below_base_link:
            continue
        x, y, z = mount.xyz
        qx, qy, qz, qw = mount.transform.quaternion()
        static_transforms.append(
            ComposableNode(
                package="tf2_ros",
                plugin="tf2_ros::StaticTransformBroadcasterNode",
                name=f"{mount.child}_static_transform",
                namespace=vehicle.name,
                parameters=[
                    {
                        "frame_id": vehicle.frame(mount.parent),
                        "child_frame_id": vehicle.frame(mount.child),
                        "translation.x": x,
                        "translation.y": y,
                        "translation.z": z,
                        "rotation.x": qx,
                        "rotation.y": qy,
                        "rotation.z": qz,
                        "rotation.w": qw,
                        "use_sim_time": False,
                    }
                ],
            )
        )
    return [
        ComposableNodeContainer(
            package="rclcpp_components",
            executable="component_container",
            name="description_container",
            namespace=vehicle.name,
            output="both",
            parameters=[{"use_sim_time": False}],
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
                *static_transforms,
            ],
            ros_arguments=["--disable-stdout-logs"],
        )
    ]


def _gains_files(context) -> list[Path]:
    """control/gains.yaml, then the gains argument's profile over it if it is another
    (gains_sim.yaml sets only what differs in the simulator)."""
    config = Path(get_package_share_directory("sub_bringup")) / "config"
    files = [config / "control" / "gains.yaml"]
    profile = config / LaunchConfiguration("gains").perform(context)
    if profile.resolve() != files[0].resolve():
        files.append(profile)
    return files


def _check_thruster_names(vehicle: Vehicle, gains_files: list[Path]) -> None:
    """The gains files set each thruster's health by its name in the vehicle description.

    sub_control fails on a name with no health, but would silently ignore the health
    of a name it does not have (a misspelt or renamed thruster).
    """
    names = [thruster.name for thruster in vehicle.thrusters]
    set_for = set()
    for path in gains_files:
        for parameter in parameter_dict_from_yaml_file(str(path), use_wildcard=True):
            prefix, _, rest = parameter.partition(".")
            if prefix == "thrusters":
                set_for.add(rest.rpartition(".")[0])
    if set_for != set(names):
        raise ValueError(
            f"{', '.join(p.name for p in gains_files)} set the health of thrusters "
            f"{sorted(set_for)}, but {vehicle.name}'s are {names} (its vehicle.yaml in "
            "sub_description)"
        )


def _sub_control(context, *_, **__):
    """The controller, which needs the thrusters from the vehicle description."""
    robot_name = LaunchConfiguration("robot_name")
    vehicle = load_vehicle(robot_name.perform(context))
    gains_files = _gains_files(context)
    _check_thruster_names(vehicle, gains_files)
    return [
        Node(
            package="sub_control",
            executable="sub_control",
            name="sub_control",
            namespace=robot_name,
            output="both",
            parameters=[
                *(str(path) for path in gains_files),
                {"robot_name": robot_name, **vehicle.thruster_layout()},
            ],
        )
    ]


def _diagnostic_aggregator(context, *_, **__):
    """Groups every node's /diagnostics into /diagnostics_agg (config/diagnostics.yaml).

    Marks an item that stops reporting as stale. Not namespaced: the diagnostics
    topics are global. On the vehicle (not on simulation time) it groups the
    hardware drivers too; in the simulator that group would be empty, which
    reads as stale.
    """
    configs = ["diagnostics.yaml"]
    if not IfCondition(LaunchConfiguration("use_sim_time")).evaluate(context):
        configs.append("diagnostics_vehicle.yaml")
    return [
        Node(
            package="diagnostic_aggregator",
            executable="aggregator_node",
            name="diagnostic_aggregator",
            output="log",
            parameters=[package_config("sub_bringup", c) for c in configs],
        )
    ]


def generate_launch_description():
    robot_name = LaunchConfiguration("robot_name")
    mission = LaunchConfiguration("mission")

    ekf_node = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        namespace=robot_name,
        output="both",
        parameters=[
            package_config("sub_bringup", "ekf.yaml"),
            # No absolute reference (like GPS), so keep world_frame as odom instead of map
            {
                "odom_frame": [robot_name, "/odom"],
                "base_link_frame": [robot_name, "/base_link"],
                "world_frame": [robot_name, "/odom"],
            },
        ],
        # Its INFO logs are noise: every set_pose (sub_control's pose reset on
        # kill release) dumps the whole request, covariance included.
        ros_arguments=["--log-level", "warn"],
    )

    # Run only when mission is passed. Under restart, sub_mission's supervisor
    # runs it in a child process instead (https://sw.avbotz.com/thalassic/mission/#restart-supervisor).
    has_mission = NotEqualsSubstitution(mission, "")
    restart = LaunchConfiguration("restart")
    mission_parameters = [
        {
            "mission": mission,
            "role": LaunchConfiguration("role"),
            "groot_port": ParameterValue(LaunchConfiguration("groot_port"), value_type=int),
        }
    ]
    mission_node = Node(
        package="sub_mission",
        executable="mission",
        name="sub_mission",
        namespace=robot_name,
        output="screen",
        parameters=mission_parameters,
        condition=IfCondition(AndSubstitution(has_mission, NotSubstitution(restart))),
    )
    mission_restart_node = Node(
        package="sub_mission",
        executable="restart",
        name="sub_mission_restart",
        namespace=robot_name,
        output="screen",
        parameters=mission_parameters,
        condition=IfCondition(AndSubstitution(has_mission, restart)),
    )

    foxglove_bridge = Node(
        package="foxglove_bridge",
        executable="foxglove_bridge",
        name="foxglove_bridge",
        parameters=[
            {
                "port": ParameterValue(LaunchConfiguration("foxglove_port"), value_type=int),
                "use_compression": ParameterValue(
                    LaunchConfiguration("foxglove_compression"), value_type=bool
                ),
                # Its defaults, a ROS executor thread per core and system stats polled every
                # 0.5 s (which no layout shows), took 11% of a core with no client connected.
                "num_threads": 2,
                "sysinfo": False,
            }
        ],
        # Its websocket runtime, likewise a thread per core by default.
        additional_env={"TOKIO_WORKER_THREADS": "2"},
        ros_arguments=["--disable-stdout-logs"],
    )

    return LaunchDescription(
        [
            *common_launch_arguments(),
            # Every node from here on runs on the simulator's /clock, or not, as the
            # use_sim_time argument says, unless its own parameters say otherwise.
            SetParameter(
                "use_sim_time", ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
            ),
            OpaqueFunction(function=_description),
            ekf_node,
            OpaqueFunction(function=_sub_control),
            mission_node,
            mission_restart_node,
            OpaqueFunction(function=_diagnostic_aggregator),
            foxglove_bridge,
        ]
    )
