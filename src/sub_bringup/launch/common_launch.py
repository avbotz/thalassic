from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_context import LaunchContext
from launch.substitutions import (
    IfElseSubstitution,
    LaunchConfiguration,
    NotEqualsSubstitution,
)
from launch_ros.actions import ComposableNodeContainer, Node, SetParameter
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from sub_bringup.entities import common_launch_arguments
from sub_description.urdf import urdf
from sub_description.vehicle import load_vehicle


def _description(context: LaunchContext):
    """The vehicle's static transforms. Off sim time, as they are published once."""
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
    control_dir = FindPackageShare("sub_bringup") / "config" / "control"

    return [
        Node(
            package="sub_control",
            executable="sub_control",
            name="sub_control",
            namespace=robot_name,
            output="both",
            parameters=[
                IfElseSubstitution(
                    LaunchConfiguration("use_sim_time"),
                    if_value=control_dir / "gains_sim.yaml",
                    else_value=control_dir / "gains.yaml",
                ),
                {"robot_name": robot_name, **vehicle.thruster_layout()},
            ],
        )
    ]


def vision_node(camera: str, suffix: str = "", **parameters) -> Node:
    """sub_mission expects these node and topic names."""
    return Node(
        package="sub_vision",
        executable="sub_vision",
        name=f"sub_vision{suffix}",
        namespace=LaunchConfiguration("robot_name"),
        output="screen",
        parameters=[
            FindPackageShare("sub_bringup") / "config" / "sub_vision.yaml",
            {
                "rgb_topic": f"{camera}/image_raw",
                "camera_info_topic": f"{camera}/camera_info",
                "detections_topic": f"vision/detections{suffix}",
                "device": LaunchConfiguration("vision_device"),
                **parameters,
            },
        ],
    )


def generate_launch_description():
    robot_name = LaunchConfiguration("robot_name")
    mission = LaunchConfiguration("mission")
    use_sim_time = LaunchConfiguration("use_sim_time")
    vision_depth = ParameterValue(LaunchConfiguration("vision_depth"), value_type=bool)
    config = FindPackageShare("sub_bringup") / "config"

    ekf_node = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        namespace=robot_name,
        output="both",
        parameters=[
            config / "ekf.yaml",
            # No absolute reference (like GPS), so keep world_frame as odom instead of map
            {
                "odom_frame": [robot_name, "/odom"],
                "base_link_frame": [robot_name, "/base_link"],
                "world_frame": [robot_name, "/odom"],
            },
        ],
        # INFO logs every set_pose request in full.
        ros_arguments=["--log-level", "warn"],
    )

    restart = LaunchConfiguration("restart")
    mission_node = Node(
        package="sub_mission",
        executable=IfElseSubstitution(restart, if_value="restart", else_value="mission"),
        name=IfElseSubstitution(restart, if_value="sub_mission_restart", else_value="sub_mission"),
        namespace=robot_name,
        output="screen",
        parameters=[
            {
                "mission": mission,
                "role": LaunchConfiguration("role"),
                "groot_port": ParameterValue(LaunchConfiguration("groot_port"), value_type=int),
            }
        ],
        condition=IfCondition(NotEqualsSubstitution(mission, "")),
    )

    diagnostic_aggregator = Node(
        package="diagnostic_aggregator",
        executable="aggregator_node",
        name="diagnostic_aggregator",
        output="log",
        parameters=[config / "diagnostics.yaml"],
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
                # The defaults take 11% of a core while idle.
                "num_threads": 2,
                "sysinfo": False,
            }
        ],
        # Defaults to a thread per core.
        additional_env={"TOKIO_WORKER_THREADS": "2"},
        ros_arguments=["--disable-stdout-logs"],
    )

    return LaunchDescription(
        [
            *common_launch_arguments(),
            # Applies to every node launched after this.
            SetParameter("use_sim_time", ParameterValue(use_sim_time, value_type=bool)),
            OpaqueFunction(function=_description),
            ekf_node,
            OpaqueFunction(function=_sub_control),
            vision_node("front_camera", depth_enabled=vision_depth, depth_debug=vision_depth),
            vision_node("down_camera", "_down"),
            mission_node,
            diagnostic_aggregator,
            foxglove_bridge,
        ]
    )
