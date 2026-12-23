import math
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

from sub_acoustics.simulate import SECTIONS
from sub_bringup.entities import (
    common_launch_arguments,
    find_course_map,
    known_arguments_only,
    recorder,
)
from sub_description.vehicle import load_vehicle
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.randomize_locs import randomize_scenario_locations, truth_file, vary_limited
from sub_sim.truth import Truth

# The scenario's docks: the eight of the finals' map, those of the semifinals' and practice courses,
# which have no board and no octagon, and the courses of the event as Ohio State measured them
COURSES = [f"{area}{dock}" for area in "ABCD" for dock in "12"]
COURSES += ["semi_A", "practice_B1", "practice_B2", "M1", "M2", "M3", "M4"]
# The missions of one task, which start at the dock but leave the gate out
AFTER_THE_GATE = ("slalom", "bins", "torpedoes", "octagon", "home")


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

    # The handbook's coin flip: heads starts parallel to the gate (either way), tails facing away
    start_turn = {"none": 0.0, "heads": look_rng.choice([-0.5, 0.5]) * math.pi, "tails": math.pi}[
        config["coin_flip"]
    ]

    rendered: list[Path] = []

    def render_robot(**pose) -> str:
        """Called by the scenario template with the robot's pose."""
        rendered.append(
            render_robot_scenario(
                vehicle,
                **pose,
                segmentation_camera=flag("segmentation_camera"),
                depth_camera=flag("depth_camera"),
                cameras=not headless,
                battery_voltage=float(config["battery_voltage"]),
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
        start_turn=start_turn,
        coin_flip=config["coin_flip"],
        pinger=config["pinger"],
        game=config["game"],
        robot_name=vehicle.name,
        **{k: float(config[k]) for k in ("DX", "DY", "DZ", "DYAW")},
    )
    truth = truth_file(scenario)
    rendered += [scenario, truth]

    def remove_rendered(*_):
        for path in rendered:
            path.unlink(missing_ok=True)

    return [
        LogInfo(msg=f"Using seed {seed} to render scenario"),
        SetLaunchConfiguration("seed", seed),
        SetLaunchConfiguration("scenario_file", scenario.as_posix()),
        SetLaunchConfiguration("truth_file", truth.as_posix()),
        RegisterEventHandler(OnShutdown(on_shutdown=remove_rendered)),
    ]


def _simulated(context: LaunchContext):
    """What depends on the other arguments, for common_launch.py."""
    config = context.launch_configurations
    headless = IfCondition(LaunchConfiguration("headless")).evaluate(context)
    vision = config["vision"]
    if vision == "auto":
        vision = "simulated" if headless else "models"
    notes = []
    try:
        course_map = find_course_map(
            f"sim_{config['course']}" if config["course_map"] == "auto" else config["course_map"]
        )
    except ValueError as e:
        if config["course_map"] != "auto":
            raise
        course_map = ""
        notes.append(LogInfo(msg=f"without a course map: {e}"))
    truth = Truth.load(config["truth_file"])
    listens = config["pinger"] != "off"
    frequency, _ = SECTIONS[truth.area[0]]
    # Not on the vehicle, or not yet
    devices = {
        "grabber": IfCondition(LaunchConfiguration("grabber")).evaluate(context),
        "hydrophones": listens,
    }
    # What the team would type in once the coin has fallen
    heading = config["start_heading"]
    if heading == "auto":
        heading = f"{truth.start_heading:.4f}"
    return [
        *notes,
        SetLaunchConfiguration("vision", vision),
        # sim_perception and sub_vision alike take a path.
        SetLaunchConfiguration("course_map", course_map),
        SetLaunchConfiguration("start_heading", heading),
        SetLaunchConfiguration(
            "simulated_capabilities", " ".join(name for name, there in devices.items() if there)
        ),
        SetLaunchConfiguration("hydrophones", config["hydrophones"] if listens else ""),
        SetLaunchConfiguration("pinger_frequency", str(frequency if listens else 0.0)),
    ]


def _ground_truth(context: LaunchContext):
    """What works from the simulator's truth: the props without cameras, the hydrophones and the
    judges."""
    config = context.launch_configurations
    common = {
        "package": "sub_sim",
        "namespace": config["robot_name"],
        "output": "both",
    }
    truth = {"truth_file": config["truth_file"], "robot_name": config["robot_name"]}
    alone = config["mission"] in AFTER_THE_GATE
    nodes = [
        Node(
            executable="sim_referee",
            name="sim_referee",
            parameters=[
                truth,
                {
                    "role": config["role"],
                    "random_role": ParameterValue(
                        LaunchConfiguration("random_role"), value_type=bool
                    ),
                    "gate_passed": {"true": True, "false": False}.get(config["gate_passed"], alone),
                    "output_dir": config["score_dir"],
                },
            ],
            **common,
        )
    ]
    if config["vision"] == "simulated":
        nodes.append(
            Node(
                executable="sim_perception",
                name="sim_perception",
                parameters=[
                    truth,
                    {
                        "course_map": config["course_map"],
                        "start_heading": float(config["start_heading"]),
                        "quality": config["quality"],
                        "networks": config["networks"],
                    },
                ],
                **common,
            )
        )
    if config["pinger"] != "off":
        nodes.append(
            Node(
                executable="sim_hydrophones",
                name="sim_hydrophones",
                parameters=[truth, {"samples": config["hydrophones"] == "samples"}],
                **common,
            )
        )
    return nodes


def _sim_sensors(context: LaunchContext):
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))

    def bridge(name: str, plugin: str, **parameters) -> ComposableNode:
        return ComposableNode(
            package="sub_sim_sensors",
            plugin=plugin,
            name=name,
            namespace=vehicle.name,
            parameters=[parameters],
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
                    child_frame_id=vehicle.frame("base_link"),
                    sensor_position=list(vehicle.depth_position),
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
                    grasp_point=list(vehicle.pose("grasp_link", "base_link_ned").xyz),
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
            default_value="D1",
            choices=COURSES,
            description=(
                "The dock the robot starts from on the RoboSub 2026 course map, 2 being across the "
                "pool from 1; or a course of the event as Ohio State measured it, M1 the finals'"
            ),
        ),
        DeclareLaunchArgument(
            "random_role",
            default_value="false",
            description="The role was drawn by lot before the run, which scores",
        ),
        DeclareLaunchArgument(
            "gate_passed",
            default_value="auto",
            choices=["auto", "true", "false"],
            description=(
                "The referee takes the gate as passed on the role's side, as nothing scores before "
                "it; auto does for the missions of one later task"
            ),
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
            description=(
                "What the simulated ones publish: their raw samples, for ping_detector; or the "
                "pings it would find in them, which costs next to nothing"
            ),
        ),
        DeclareLaunchArgument(
            "grabber",
            default_value="true",
            description=(
                "The vehicle has a gripper that works and reaches the table's objects, which it "
                "has not yet; false leaves the objects out, as it would today"
            ),
        ),
        DeclareLaunchArgument(
            "quality",
            default_value="good",
            choices=["perfect", "good", "poor"],
            description="How well simulated vision sees",
        ),
        DeclareLaunchArgument(
            "networks",
            default_value="all",
            choices=["all", "configured"],
            description=(
                "What simulated vision finds: everything, as networks trained for it would, or only "
                "what those in sub_vision's models.yaml can"
            ),
        ),
        DeclareLaunchArgument(
            "score_dir",
            default_value="",
            description="Folder for the referee's score.json; empty for none",
        ),
        DeclareLaunchArgument(
            "coin_flip",
            default_value="none",
            choices=["none", "heads", "tails"],
            description="Start turned from the dock's heading: heads a quarter turn, tails a half",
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
            "realtime_factor",
            default_value="1.0",
            description=(
                "How many times faster than real time to simulate, if the computer keeps up; "
                "everything runs on /clock, so only a headless simulation gains from it"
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
                "realtime_factor": ParameterValue(
                    LaunchConfiguration("realtime_factor"), value_type=float
                ),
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

    return known_arguments_only(
        LaunchDescription(
            [
                *common_launch_arguments(
                    use_sim_time="true",
                    foxglove_compression="false",
                    gains="control/gains_sim.yaml",
                    vision="auto",
                    course_map="auto",
                    start_heading="auto",
                ),
                *sim_launch_arguments(),
                OpaqueFunction(function=_render_scn),
                OpaqueFunction(function=_simulated),
                IncludeLaunchDescription(
                    FindPackageShare("sub_bringup") / "launch" / "common_launch.py"
                ),
                stonefish,
                OpaqueFunction(function=_sim_sensors),
                OpaqueFunction(function=_ground_truth),
                # After _render_scn, which sets the seed it records.
                recorder(
                    exclude=[
                        # Recorded as image_raw/compressed (JPEG) instead.
                        "front_camera/image_raw",
                        "down_camera/image_raw",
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
    )
