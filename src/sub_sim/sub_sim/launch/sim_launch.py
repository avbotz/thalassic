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
from launch_ros.actions import Node, PushROSNamespace, SetParameter
from launch_ros.substitutions import FindPackageShare

from sub_bringup.launch_arguments import refuse_unknown_arguments
from sub_description.vehicle import load_vehicle
from sub_sim.scenario import SIMULATION_RATE, Scenario, prepare

AFTER_THE_GATE = ("slalom", "bins", "torpedoes", "octagon", "home")
BOOLEAN = ["true", "false"]
# Only compressed images, but for the depth camera's: JPEG cannot hold its floats
BAG_EXCLUDE = (
    "/(compressedDepth|theora|zstd|clock|(front|down)_camera/image_raw"
    "|sim/depth_camera/image_depth/compressed|sim/segment/image_(raw|color.*))$"
)

ARGUMENTS = [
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
        "course",
        default_value="D1",
        description="The dock that it starts from (config/courses.yaml), R and a number for a course "
        "drawn at random, or random for the seed's",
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
        choices=["off", "random"],
        description="Whether the referee gives the points for a random pinger",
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
        "rendering_quality",
        default_value="medium",
        choices=["low", "medium", "high", "ultra"],
        description="ultra traces the light: far slower, for pictures and not for driving",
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
                # [s] Above real time the simulator waits for a command younger than this, just
                # less than sub_control's cycle.
                "max_setpoint_age": 0.019 if realtime_factor > 1.0 else 0.0,
            },
        ],
        # The profile sets up localhost discovery itself, so rmw must not
        additional_env={
            "FASTDDS_DEFAULT_PROFILES_FILE": FindPackageShare("sub_sim")
            / "config"
            / "stonefish_fastdds.xml",
            "ROS_AUTOMATIC_DISCOVERY_RANGE": "SYSTEM_DEFAULT",
        },
    )


def sub_low() -> Node:
    vehicle = load_vehicle()
    return Node(
        package="sub_sim_drivers",
        executable="sim_sub_low",
        name="sim_sub_low",
        output="both",
        parameters=[
            {
                "robot": vehicle.name,
                "torpedoes_open": list(vehicle.servos["torpedoes"].open),
                "droppers_open": list(vehicle.servos["droppers"].open),
                "depth_frame_id": vehicle.frame("odom"),
                "depth_child_frame_id": vehicle.frame("base_link"),
                "depth_z_variance": vehicle.depth.z_variance,
                "depth_sensor_position": list(vehicle.depth_position),
            }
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
                "gate_passed": Path(config["mission"]).stem in AFTER_THE_GATE,
                "output_dir": config["score_dir"],
            }
        ],
    )


def perception(config: dict, scenario: Scenario) -> Node:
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


def prepare_scenario(context: LaunchContext) -> list:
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
        sub_low(),
        referee(config, scenario),
        *([perception(config, scenario)] if config["vision"] == "simulated" else []),
    ]


def generate_launch_description():
    common = FindPackageShare("sub_bringup") / "launch" / "common_launch.py"
    description = LaunchDescription(
        [
            *ARGUMENTS,
            # Its kill switch would also start a vehicle on the network
            SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
            UnsetEnvironmentVariable("ROS_STATIC_PEERS"),
            # For all that is started after them
            PushROSNamespace(load_vehicle().name),
            SetParameter("use_sim_time", True),
            OpaqueFunction(function=prepare_scenario),
            IncludeLaunchDescription(common),
            OpaqueFunction(function=start_simulator),
        ]
    )
    return refuse_unknown_arguments(description)
