"""The stack in the simulated pool: Stonefish, stand-ins for the drivers, the referee, and what
sub_bringup's common_launch.py starts."""

import math
import random
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
    UnsetEnvironmentVariable,
)
from launch.event_handlers import OnShutdown
from launch.launch_context import LaunchContext
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node, PushROSNamespace, SetParameter
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare

from sub_acoustics.simulate import SECTIONS, SQUARE
from sub_bringup.launch_arguments import refuse_unknown_arguments
from sub_description.vehicle import load_vehicle
from sub_sim.scenario import SIMULATION_RATE, Scenario, prepare

# The scenario's docks: the eight of the finals' map, those of the semifinals' and practice courses,
# which have no board and no octagon, and the courses of the event as Ohio State measured them
COURSES = [f"{area}{dock}" for area in "ABCD" for dock in "12"]
COURSES += ["semi_A", "practice_B1", "practice_B2", "M1", "M2", "M3", "M4"]
# The missions of one task, which start at the dock but leave the gate out
AFTER_THE_GATE = ("slalom", "bins", "torpedoes", "octagon", "home")
BOOLEAN = ["true", "false"]
# Keeps all images compressed but the depth camera's: JPEG cannot hold its floats.
BAG_EXCLUDE = (
    "/(compressedDepth|theora|zstd|hydrophones/samples|clock|(front|down)_camera/image_raw"
    "|sim/depth_camera/image_depth/compressed|sim/segment/image_(raw|color.*))$"
)

ARGUMENTS = [
    # common_launch.py's that have another default
    DeclareLaunchArgument(
        "gains", default_value="gains_sim.yaml", description="Control profile, in config/control"
    ),
    DeclareLaunchArgument(
        "start_heading",
        default_value="auto",
        description="Bearing of the gate that the mission is told [rad], nan unknown, auto as it is",
    ),
    DeclareLaunchArgument(
        "left_role",
        default_value="auto",
        description="Whose pictures hang on the gate's left; auto as the conditions' crew says",
    ),
    DeclareLaunchArgument(
        "course_map",
        default_value="",
        description="File with the props' expected places, auto, or none; empty as the conditions say",
    ),
    DeclareLaunchArgument(
        "headless",
        default_value="false",
        choices=BOOLEAN,
        description="Run Stonefish without a window, GPU or cameras",
    ),
    DeclareLaunchArgument(
        "vision",
        default_value=IfElseSubstitution(LaunchConfiguration("headless"), "simulated", "models"),
        choices=["models", "simulated"],
        description="Find props with the networks, or from the simulator's truth",
    ),
    # The run
    DeclareLaunchArgument(
        "seed", default_value="", description="Of everything that is drawn; empty for a random one"
    ),
    DeclareLaunchArgument(
        "conditions",
        default_value="ideal",
        description="What is off: ideal, pool or dark (sub_sim's config/conditions), or a file",
    ),
    *(
        DeclareLaunchArgument(
            name,
            default_value="",
            description="How far props may be off the map; empty as the conditions say",
        )
        for name in ("DX", "DY", "DZ", "DYAW")
    ),
    DeclareLaunchArgument(
        "course", default_value="D1", choices=COURSES, description="The dock that it starts from"
    ),
    DeclareLaunchArgument(
        "coin_flip",
        default_value="none",
        choices=["none", "heads", "tails"],
        description="Start turned from the dock's heading: heads a quarter turn, tails a half",
    ),
    DeclareLaunchArgument(
        "pinger",
        default_value="off",
        choices=["off", "torpedo_board", "octagon", "random"],
        description="The pinger that is on; with one, the vehicle has hydrophones",
    ),
    DeclareLaunchArgument(
        "hydrophones",
        default_value="samples",
        choices=["samples", "pings"],
        description="What they give: samples for ping_detector, or the pings that it would find",
    ),
    DeclareLaunchArgument(
        "grabber",
        default_value="auto",
        choices=["auto", *BOOLEAN],
        description="Whether the gripper works; auto as the vehicle's description says",
    ),
    DeclareLaunchArgument(
        "score_dir", default_value="", description="Folder for the referee's score.json"
    ),
    # The simulator
    DeclareLaunchArgument(
        "offscreen",
        default_value="false",
        choices=BOOLEAN,
        description="Render the cameras without a window",
    ),
    DeclareLaunchArgument(
        "realtime_factor",
        default_value="1.0",
        description="How many times faster than real time to simulate, if the computer keeps up",
    ),
    DeclareLaunchArgument(
        "depth_camera", default_value="false", choices=BOOLEAN, description="Add sim/depth_camera"
    ),
    DeclareLaunchArgument(
        "segmentation_camera",
        default_value="false",
        choices=BOOLEAN,
        description="Add sim/segment, which labels the front camera's pixels with their objects",
    ),
    DeclareLaunchArgument(
        "rendering_quality", default_value="medium", choices=["low", "medium", "high"]
    ),
    DeclareLaunchArgument("window_width", default_value="1280"),
    DeclareLaunchArgument("window_height", default_value="720"),
]


def stonefish(config: dict, scenario: Scenario) -> Node:
    realtime_factor = float(config["realtime_factor"])
    program = "stonefish_simulator_nogpu" if config["headless"] == "true" else "stonefish_simulator"
    return Node(
        package="stonefish_ros2",
        executable=program,
        name="stonefish_simulator",
        namespace="/",
        output="screen",
        arguments=[
            FindPackageShare("sub_sim") / "data",
            str(scenario.file),
            str(SIMULATION_RATE),
            config["window_width"],
            config["window_height"],
            config["rendering_quality"],
        ],
        parameters=[
            FindPackageShare("sub_sim") / "config" / "stonefish.yaml",
            {
                "use_sim_time": False,
                "seed": scenario.seed,
                "offscreen": config["offscreen"] == "true",
                "realtime_factor": realtime_factor,
                # [s] Faster than real time the simulator waits for a command that is younger than
                # this, just less than sub_control's cycle. In real time it never waits (0): a
                # sub_control that crashes is to be missed for as long as on the vehicle.
                "max_setpoint_age": 0.019 if realtime_factor > 1.0 else 0.0,
            },
        ],
        # The profile sets up localhost discovery itself, so rmw must not.
        additional_env={
            "FASTRTPS_DEFAULT_PROFILES_FILE": FindPackageShare("sub_sim")
            / "config"
            / "stonefish_fastdds.xml",
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "SYSTEM_DEFAULT",
        },
    )


def sensors(config: dict, scenario: Scenario) -> ComposableNodeContainer:
    """Stand-ins for the vehicle's drivers. Those that only pass on what the simulator has stamped do
    without its /clock, which at 100 Hz would be most of their work."""
    vehicle, errors = load_vehicle(), scenario.truth.errors
    gap_seed = random.Random(f"conditions {config['course']} {scenario.seed} dvl_gaps")

    def component(name: str, plugin: str, **parameters) -> ComposableNode:
        return ComposableNode(
            package="sub_sim_sensors",
            plugin=f"sub_sim_sensors::{plugin}",
            name=name,
            parameters=[parameters],
        )

    return ComposableNodeContainer(
        package="rclcpp_components",
        executable="component_container",
        name="sim_sensors_container",
        namespace="",
        output="both",
        parameters=[{"use_sim_time": False}],
        composable_node_descriptions=[
            component(
                "sim_dvl_remapper",
                "SimDVLRemapper",
                dvl_link=vehicle.devices["dvl"].frame,
                scale=errors.dvl_scale,
                turn=math.radians(errors.dvl_turn),
                gaps=errors.dvl_gaps,
                gap=errors.dvl_gap,
                seed=gap_seed.getrandbits(31),
                use_sim_time=False,
            ),
            component(
                "sim_imu_remapper",
                "SimIMURemapper",
                imu_link=vehicle.devices["imu"].frame,
                gyro_scale=errors.gyro_scale,
                gyro_drift=math.radians(errors.gyro_drift) / 60.0,
                use_sim_time=False,
            ),
            component(
                "sim_pressure_to_depth",
                "SimPressureToDepth",
                frame_id=vehicle.frame("odom"),
                child_frame_id=vehicle.frame("base_link"),
                sensor_position=list(vehicle.depth_position),
                z_variance=vehicle.depth.z_variance,
                use_sim_time=False,
            ),
            component("sim_thrusters", "SimThrusters"),
            component("sim_torpedo_launcher", "SimTorpedoLauncher"),
            component("sim_dropper", "SimDropper", joint_name=f"{vehicle.name}/dropper_joint"),
            component(
                "sim_grabber",
                "SimGrabber",
                left_joint=f"{vehicle.name}/left_grabber_joint",
                right_joint=f"{vehicle.name}/right_grabber_joint",
                grasp_point=list(vehicle.pose("grasp_link", "base_link_ned").xyz),
                objects=[prop.name for prop in scenario.truth.of("object")] or [""],
            ),
            component("sim_kill_switch", "SimKillSwitch"),
        ],
        ros_arguments=["--disable-stdout-logs"],
    )


def referee(config: dict, scenario: Scenario) -> Node:
    return Node(
        package="sub_sim",
        executable="sim_referee",
        name="sim_referee",
        output="both",
        parameters=[
            {
                "truth_file": str(scenario.truth_file),
                "role": config["role"],
                # Nothing scores before the gate, which these missions leave out
                "gate_passed": Path(config["mission"]).stem in AFTER_THE_GATE,
                "output_dir": config["score_dir"],
            }
        ],
    )


def perception(config: dict, scenario: Scenario) -> Node:
    """In place of sub_vision."""
    return Node(
        package="sub_sim",
        executable="sim_perception",
        name="sim_perception",
        output="both",
        parameters=[
            {
                "truth_file": str(scenario.truth_file),
                "course_map": scenario.course_map,
                "conditions": config["conditions"],
                "rendered": config["headless"] == "false",
            }
        ],
    )


def acoustics(config: dict, scenario: Scenario) -> list[Node]:
    """The vehicle has no hydrophones yet, so vehicle_launch.py starts none of these."""
    simulates_samples = config["hydrophones"] == "samples"
    hydrophones = Node(
        package="sub_sim",
        executable="sim_hydrophones",
        name="sim_hydrophones",
        output="both",
        parameters=[{"truth_file": str(scenario.truth_file), "samples": simulates_samples}],
    )
    # numpy would take every core for matrices of a few numbers.
    one_thread = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    locator = Node(
        package="sub_acoustics",
        executable="pinger_locator",
        name="pinger_locator",
        output="both",
        parameters=[{"use_sim_time": False}],
        additional_env=one_thread,
    )
    if not simulates_samples:  # but the pings that the detector would find in them
        return [hydrophones, locator]
    frequency, _ = SECTIONS[scenario.truth.area[0]]
    detector = Node(
        package="sub_acoustics",
        executable="ping_detector",
        name="ping_detector",
        output="both",
        parameters=[
            {
                "frequency": float(frequency),
                # x, y, z of the four simulated hydrophones, one after another
                "positions": [coordinate for place in SQUARE for coordinate in place],
            }
        ],
        additional_env=one_thread,
    )
    return [hydrophones, locator, detector]


def prepare_scenario(context: LaunchContext) -> list:
    """The scenario depends on the arguments, and what the vehicle is told depends on the scenario."""
    config = context.launch_configurations
    if config["headless"] == "true":
        for camera in ("depth_camera", "segmentation_camera"):
            if config[camera] == "true":
                raise ValueError(f"{camera}:=true needs a GPU, which headless:=true does without")
    scenario = prepare(config)
    context.extend_locals({"scenario": scenario})
    return [
        LogInfo(msg=f"Using seed {scenario.seed} in {config['conditions']} conditions"),
        RegisterEventHandler(OnShutdown(on_shutdown=lambda *_: scenario.remove_files())),
        SetLaunchConfiguration("start_heading", scenario.start_heading),
        SetLaunchConfiguration("left_role", scenario.left_role),
        SetLaunchConfiguration("course_map", scenario.course_map),
        SetLaunchConfiguration("capabilities", str([*scenario.capabilities] or [""])),
        SetLaunchConfiguration("vision_device", "auto"),
        SetLaunchConfiguration("bag_exclude", BAG_EXCLUDE),
    ]


def start_simulator(context: LaunchContext) -> list:
    config, scenario = context.launch_configurations, context.locals.scenario
    return [
        stonefish(config, scenario),
        sensors(config, scenario),
        referee(config, scenario),
        *([perception(config, scenario)] if config["vision"] == "simulated" else []),
        *(acoustics(config, scenario) if config["pinger"] != "off" else []),
    ]


def generate_launch_description():
    common = FindPackageShare("sub_bringup") / "launch" / "common_launch.py"
    description = LaunchDescription(
        [
            *ARGUMENTS,
            # Its kill switch would start whatever listens to it on the network: the vehicle too
            SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
            UnsetEnvironmentVariable("ROS_STATIC_PEERS"),
            # These two are for all that is started after them.
            PushROSNamespace(load_vehicle().name),
            SetParameter("use_sim_time", True),
            OpaqueFunction(function=prepare_scenario),
            IncludeLaunchDescription(common),
            OpaqueFunction(function=start_simulator),
        ]
    )
    return refuse_unknown_arguments(description)
