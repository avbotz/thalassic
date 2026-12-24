import sys

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction
from launch.launch_context import LaunchContext
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from sub_bringup.entities import (
    common_launch_arguments,
    known_arguments_only,
    only_stack,
    recorder,
)
from sub_description.vehicle import Vehicle, load_vehicle

# [s] Without the board or the IMU the thrusters are off, and the hull floats up. sub_low has to be back within
# 3 s, as a kill and its release in a longer gap would go unheard: it then asks for another one.
RESPAWN_DELAY = 0.5


def camera_entities(vehicle: Vehicle) -> list[Node]:
    down, front = vehicle.devices["down_camera"], vehicle.devices["front_camera"]
    config = FindPackageShare("sub_bringup") / "config"
    devices = config / "devices"
    common = {
        "output": "both",
        # usb_cam ends on any error of its camera, a second's loose plug included.
        "respawn": True,
        "respawn_delay": 1.0,
        "additional_env": {"FASTRTPS_DEFAULT_PROFILES_FILE": config / "camera_fastdds.xml"},
    }

    def calibration(role: str, parameter: str) -> dict[str, str]:
        """Without one a camera's own in ~/.ros/camera_info counts, else sub_vision goes by its field of view."""
        path = vehicle.calibration(role)
        return {parameter: path.as_uri()} if path else {}

    # The S: the plain Blackfly's has some of its settings elsewhere.
    blackfly = FindPackageShare("spinnaker_camera_driver") / "config" / "blackfly_s.yaml"
    return [
        Node(
            package="spinnaker_camera_driver",
            executable="camera_driver_node",
            # Publishes ~/image_raw
            name="down_camera",
            namespace=vehicle.name,
            # Ends it when its camera has rebooted, which it would not notice.
            prefix=f"{sys.executable} -m sub_bringup.watch_camera"
            f" /{vehicle.name}/down_camera/camera_info --",
            parameters=[
                devices / "flir_blackfly_s.yaml",
                {
                    "frame_id": down.frame,
                    "frame_rate": down.camera.rate,
                    "parameter_file": blackfly,
                    **calibration("down_camera", "camerainfo_url"),
                },
            ],
            **common,
        ),
        Node(
            package="usb_cam",
            executable="usb_cam_node_exe",
            name="logitech_c922_driver",
            # Publishes image_raw in its namespace
            namespace=f"{vehicle.name}/front_camera",
            parameters=[
                devices / "logitech_c922.yaml",
                {
                    "frame_id": front.frame,
                    "image_width": front.camera.width,
                    "image_height": front.camera.height,
                    "framerate": front.camera.rate,
                    # The topic relative to the node's namespace, dots for slashes.
                    ".image_raw.compressed.jpeg_quality": ParameterValue(
                        LaunchConfiguration("jpeg_quality"), value_type=int
                    ),
                    **calibration("front_camera", "camera_info_url"),
                },
            ],
            **common,
        ),
    ]


def driver_entities(vehicle: Vehicle) -> list[Node]:
    dvl, imu = vehicle.devices["dvl"], vehicle.devices["imu"]
    return [
        # Configures and activates itself, and reconnects by itself: the respawn is for a crash.
        Node(
            package="waterlinked_dvl_driver",
            executable="waterlinked_dvl_driver",
            name="waterlinked_dvl_driver",
            namespace=vehicle.name,
            output="both",
            respawn=True,
            respawn_delay=1.0,
            parameters=[
                FindPackageShare("sub_bringup") / "config" / "devices" / "waterlinked_dvl_a50.yaml",
                {"frame_id": dvl.frame},
            ],
            remappings=[("~/velocity", "dvl/velocity"), ("~/altitude", "altitude")],
        ),
        Node(
            package="sub_serial_drivers",
            executable="naviguider_imu_driver",
            name="naviguider_imu_driver",
            namespace=vehicle.name,
            output="both",
            respawn=True,
            respawn_delay=RESPAWN_DELAY,
            parameters=[{"device": "/dev/naviguider_imu", "frame_id": imu.frame}],
        ),
        Node(
            package="sub_serial_drivers",
            executable="sub_low",
            name="sub_low",
            namespace=vehicle.name,
            output="both",
            respawn=True,
            respawn_delay=RESPAWN_DELAY,
            parameters=[
                {
                    "device": "/dev/maritime",
                    "depth_frame_id": vehicle.frame("odom"),
                    "depth_child_frame_id": vehicle.frame("base_link"),
                    "depth_z_variance": vehicle.depth.z_variance,
                    # From what the board calls zero to base_link's depth
                    "depth_afloat": vehicle.depth.afloat,
                    "depth_sensor_position": list(vehicle.depth_position),
                }
            ],
        ),
    ]


def _vehicle_entities(context: LaunchContext):
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))
    return [*driver_entities(vehicle), *camera_entities(vehicle)]


def generate_launch_description():
    return known_arguments_only(
        LaunchDescription(
            [
                *common_launch_arguments(restart="true", vision_device="gpu"),
                only_stack(),
                IncludeLaunchDescription(
                    FindPackageShare("sub_bringup") / "launch" / "common_launch.py"
                ),
                OpaqueFunction(function=_vehicle_entities),
                recorder(
                    exclude=[
                        # Recorded as image_raw/compressed (JPEG) instead.
                        "front_camera/image_raw",
                        # Bayer images lose their colour as JPEG, so they are recorded raw.
                        "down_camera/image_raw/compressed",
                    ]
                ),
            ]
        )
    )
