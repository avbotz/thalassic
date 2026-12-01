import random
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.launch_context import LaunchContext
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from sub_bringup.entities import common_launch_arguments, recorder
from sub_description.vehicle import load_vehicle
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.randomize_locs import randomize_scenario_locations, vary_limited


def _render_scn(context: LaunchContext):
    config = context.launch_configurations

    def flag(name: str) -> bool:
        return IfCondition(LaunchConfiguration(name)).evaluate(context)

    headless = flag("headless")
    if headless and flag("segmentation_camera"):
        raise ValueError("The segmentation camera needs cameras, which headless:=true has none of")

    seed = config["seed"] or str(random.randrange(2**31))
    appearance = float(config["appearance"])
    vehicle = load_vehicle(config["robot_name"])
    template = Path(get_package_share_directory("sub_sim")) / "scenarios" / "woollett.scn.j2"

    look_rng = random.Random(int(seed))
    camera_look = {
        "exposure_compensation": vary_limited(look_rng, -1.5, 0.2, -0.7, appearance),
        "white_balance": (
            (
                vary_limited(look_rng, 0.8, 1.4, 1.0, appearance),
                1.0,
                vary_limited(look_rng, 0.75, 1.2, 1.0, appearance),
            )
            if appearance > 0.0
            else None
        ),
    }

    rendered: list[Path] = []

    def render_robot(**pose) -> str:
        """Called by the scenario template with the robot's pose."""
        rendered.append(
            render_robot_scenario(
                vehicle,
                **pose,
                sensor_noise=flag("sensor_noise"),
                segmentation_camera=flag("segmentation_camera"),
                depth_camera=flag("depth_camera"),
                cameras=not headless,
                battery_voltage=float(config["battery_voltage"]),
                camera_effects=flag("camera_effects"),
                camera_look=camera_look,
            )
        )
        return rendered[-1].as_posix()

    scenario = randomize_scenario_locations(
        scenario_template_file=template,
        seed=int(seed),
        render_robot=render_robot,
        appearance=appearance,
        course=config["course"],
        robot_name=vehicle.name,
        **{k: float(config[k]) for k in ("DX", "DY", "DZ", "DYAW")},
    )
    rendered.append(scenario)

    def remove_rendered(*_):
        for path in rendered:
            path.unlink(missing_ok=True)

    return [
        LogInfo(msg=f"Using seed {seed} to render scenario"),
        SetLaunchConfiguration("seed", seed),
        SetLaunchConfiguration("scenario_file", scenario.as_posix()),
        RegisterEventHandler(OnShutdown(on_shutdown=remove_rendered)),
    ]


def _sim_sensors(context: LaunchContext):
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))

    # 7 cm below the midpoint of the jaws' hinges (z is down).
    hinges = [
        vehicle.pose(jaw, "base_link_ned").xyz
        for jaw in ("left_grabber_link", "right_grabber_link")
    ]
    grasp_point = [(left + right) / 2 for left, right in zip(*hinges, strict=True)]
    grasp_point[2] += 0.07

    def bridge(name: str, plugin: str, **parameters) -> ComposableNode:
        return ComposableNode(
            package="sub_sim_sensors",
            plugin=plugin,
            name=name,
            namespace=vehicle.name,
            parameters=[parameters],
            extra_arguments=[{"use_intra_process_comms": True}],
        )

    return [
        ComposableNodeContainer(
            package="rclcpp_components",
            executable="component_container",
            name="sim_sensors_container",
            namespace=vehicle.name,
            output="both",
            parameters=[{"use_sim_time": False}],
            composable_node_descriptions=[
                bridge(
                    "sim_dvl_remapper",
                    "SimDVLRemapper",
                    dvl_link=vehicle.devices["dvl"].frame,
                    use_sim_time=False,
                ),
                bridge(
                    "sim_imu_remapper",
                    "SimIMURemapper",
                    imu_link=vehicle.devices["imu"].frame,
                    use_sim_time=False,
                ),
                bridge(
                    "sim_pressure_to_depth",
                    "SimPressureToDepth",
                    frame_id=vehicle.frame("odom"),
                    child_frame_id=vehicle.depth.frame,
                    z_variance=vehicle.depth.z_variance,
                    use_sim_time=False,
                ),
                bridge("sim_thrusters", "SimThrusters"),
                bridge("sim_torpedo_launcher", "SimTorpedoLauncher"),
                bridge("sim_dropper", "SimDropper", joint_name=f"{vehicle.name}/dropper_joint"),
                bridge(
                    "sim_grabber",
                    "SimGrabber",
                    left_joint=f"{vehicle.name}/left_grabber_joint",
                    right_joint=f"{vehicle.name}/right_grabber_joint",
                    grasp_point=grasp_point,
                ),
                bridge("sim_kill_switch", "SimKillSwitch", off_delay=6.0),
            ],
            ros_arguments=["--disable-stdout-logs"],
        )
    ]


def sim_launch_arguments() -> list[DeclareLaunchArgument]:
    return [
        DeclareLaunchArgument(
            "seed",
            default_value="",
            description=(
                "Seed for the scenario's random placement and the simulated sensors' noise; "
                "empty picks one at random"
            ),
        ),
        DeclareLaunchArgument("DX", default_value="0.25", description="Placement jitter in x [m]"),
        DeclareLaunchArgument("DY", default_value="0.25", description="Placement jitter in y [m]"),
        DeclareLaunchArgument("DZ", default_value="0.10", description="Placement jitter in z [m]"),
        DeclareLaunchArgument(
            "DYAW", default_value="0.10", description="Placement jitter in yaw [rad]"
        ),
        DeclareLaunchArgument(
            "course",
            default_value="D",
            choices=["A", "C", "D"],
            description="The dock the robot starts from on the RoboSub 2026 course map",
        ),
        DeclareLaunchArgument(
            "segmentation_camera",
            default_value="false",
            description=(
                "Add the segmentation camera (sim/segment), which labels the front camera's "
                "frames with the object each pixel shows"
            ),
        ),
        DeclareLaunchArgument(
            "depth_camera",
            default_value="false",
            description="Add the depth camera (sim/depth_camera)",
        ),
        DeclareLaunchArgument("window_width", default_value="1280"),
        DeclareLaunchArgument("window_height", default_value="720"),
        DeclareLaunchArgument(
            "rendering_quality",
            default_value="medium",
            choices=["low", "medium", "high"],
            description="Stonefish rendering quality, for the window and the cameras",
        ),
        DeclareLaunchArgument(
            "headless",
            default_value="false",
            description="Run Stonefish without a window, GPU or cameras, so without vision",
        ),
        DeclareLaunchArgument(
            "offscreen",
            default_value="false",
            description="Render the cameras without a window, so without a display",
        ),
        DeclareLaunchArgument(
            "lock_step",
            default_value="true",
            description=(
                "Make the simulation wait for the cameras' frames, so a slow computer "
                "slows the simulation instead of dropping frames"
            ),
        ),
        DeclareLaunchArgument(
            "sensor_noise",
            default_value="true",
            description=(
                "Give the simulated DVL, IMU and pressure sensor the errors of the real ones"
            ),
        ),
        DeclareLaunchArgument(
            "camera_effects",
            default_value="true",
            description=(
                "Give the cameras' images motion blur, sensor noise and, for the front "
                "camera, MJPEG artifacts"
            ),
        ),
        DeclareLaunchArgument(
            "appearance",
            default_value="0.0",
            description=(
                "How far the scene's look and the front camera's exposure and colour balance "
                "stray from the ones tuned to the pool footage, 0 to 1"
            ),
        ),
        DeclareLaunchArgument(
            "battery_voltage",
            default_value="16.0",
            description="Supply voltage of the simulated thrusters [V], 10 to 20",
        ),
    ]


def generate_launch_description():
    robot_name = LaunchConfiguration("robot_name")
    jpeg_quality = ParameterValue(LaunchConfiguration("jpeg_quality"), value_type=int)
    fastdds_profile = FindPackageShare("sub_bringup") / "config" / "stonefish_fastdds.xml"

    stonefish = Node(
        package="stonefish_ros2",
        executable=IfElseSubstitution(
            LaunchConfiguration("headless"),
            if_value="stonefish_simulator_nogpu",
            else_value="stonefish_simulator",
        ),
        name="stonefish_simulator",
        output="screen",
        arguments=[
            FindPackageShare("sub_sim") / "data",
            LaunchConfiguration("scenario_file"),
            "500.0",  # simulation rate [Hz]
            # The window, which stonefish_simulator_nogpu ignores.
            LaunchConfiguration("window_width"),
            LaunchConfiguration("window_height"),
            LaunchConfiguration("rendering_quality"),
        ],
        parameters=[
            {
                "publish_clock": True,
                "use_sim_time": False,
                "seed": ParameterValue(LaunchConfiguration("seed"), value_type=int),
                "lock_step": ParameterValue(LaunchConfiguration("lock_step"), value_type=bool),
                "offscreen": ParameterValue(LaunchConfiguration("offscreen"), value_type=bool),
                # Also the rate of /clock [Hz]: a whole number of physics steps.
                "state_publish_rate": 100.0,
                # compressed_image_transport's parameters: the topic, dots for slashes.
                (robot_name, ".front_camera.image_raw.compressed.jpeg_quality"): jpeg_quality,
                (robot_name, ".down_camera.image_raw.compressed.jpeg_quality"): jpeg_quality,
                # 16-bit object ids need a lossless format.
                (robot_name, ".sim.segment.image_raw.compressed.format"): "png",
            }
        ],
        # The profile sets up localhost discovery itself, so rmw must not.
        additional_env={
            "FASTRTPS_DEFAULT_PROFILES_FILE": fastdds_profile,
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "SYSTEM_DEFAULT",
        },
    )

    return LaunchDescription(
        [
            # Stops OpenCV's OpenMP threads busy-waiting between frames.
            SetEnvironmentVariable("OMP_WAIT_POLICY", "PASSIVE"),
            *common_launch_arguments(use_sim_time="true", foxglove_compression="false"),
            IncludeLaunchDescription(
                FindPackageShare("sub_bringup") / "launch" / "common_launch.py"
            ),
            *sim_launch_arguments(),
            OpaqueFunction(function=_render_scn),
            stonefish,
            OpaqueFunction(function=_sim_sensors),
            # After _render_scn, which sets the seed it records.
            recorder(
                exclude=[
                    # Recorded as image_raw/compressed (JPEG) instead.
                    "front_camera/image_raw",
                    "down_camera/image_raw",
                    # About 6 MB a frame.
                    "sub_vision.*/depth(/color)?",
                    "clock",
                    # JPEG cannot hold 32-bit float depth, so it is recorded raw.
                    "sim/depth_camera/image_depth/compressed",
                    # Recorded as image_raw/compressed (PNG) instead.
                    "sim/segment/image_raw",
                    "sim/segment/image_color.*",
                ]
            ),
        ]
    )
