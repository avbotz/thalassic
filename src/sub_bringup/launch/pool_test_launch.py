from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction
from launch.launch_context import LaunchContext
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from sub_bringup.entities import common_launch_arguments, recorder
from sub_description.vehicle import Vehicle, load_vehicle


def camera_entities(vehicle: Vehicle) -> list[Node]:
    down, front = vehicle.devices["down_camera"], vehicle.devices["front_camera"]
    devices = FindPackageShare("sub_bringup") / "config" / "devices"
    blackfly = FindPackageShare("spinnaker_camera_driver") / "config" / "blackfly.yaml"
    return [
        Node(
            package="spinnaker_camera_driver",
            executable="camera_driver_node",
            # Publishes ~/image_raw.
            name="down_camera",
            namespace=vehicle.name,
            output="both",
            parameters=[
                devices / "flir_blackfly_s.yaml",
                {
                    "serial_number": down.serial_number,
                    "frame_id": down.frame,
                    "frame_rate": down.camera.rate,
                    "parameter_file": blackfly,
                },
            ],
        ),
        Node(
            package="usb_cam",
            executable="usb_cam_node_exe",
            name="logitech_c922_driver",
            # Publishes image_raw in its namespace.
            namespace=f"{vehicle.name}/front_camera",
            output="log",
            parameters=[
                devices / "logitech_c922.yaml",
                {
                    "video_device": front.video_device,
                    "frame_id": front.frame,
                    "image_width": front.camera.width,
                    "image_height": front.camera.height,
                    "framerate": front.camera.rate,
                    # The topic relative to the node's namespace, dots for slashes.
                    ".image_raw.compressed.jpeg_quality": ParameterValue(
                        LaunchConfiguration("jpeg_quality"), value_type=int
                    ),
                },
            ],
        ),
    ]


def driver_entities(vehicle: Vehicle) -> list[Node]:
    dvl, imu = vehicle.devices["dvl"], vehicle.devices["imu"]
    return [
        LifecycleNode(
            package="waterlinked_dvl_driver",
            executable="waterlinked_dvl_driver",
            name="waterlinked_dvl_driver",
            namespace=vehicle.name,
            output="both",
            autostart=True,
            parameters=[
                FindPackageShare("sub_bringup") / "config" / "devices" / "waterlinked_dvl_a50.yaml",
                {"ip_address": dvl.ip_address, "frame_id": dvl.frame},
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
            respawn_delay=1.0,
            parameters=[{"device": imu.serial_port, "frame_id": imu.frame}],
        ),
        Node(
            package="sub_serial_drivers",
            executable="sub_low",
            name="sub_low",
            namespace=vehicle.name,
            output="both",
            respawn=True,
            respawn_delay=1.0,
            parameters=[
                {
                    "device": vehicle.devices["maritime_mcu"].serial_port,
                    "depth_frame_id": vehicle.frame("odom"),
                    "depth_child_frame_id": vehicle.depth.frame,
                    "depth_z_variance": vehicle.depth.z_variance,
                }
            ],
        ),
    ]


def _vehicle_entities(context: LaunchContext):
    vehicle = load_vehicle(LaunchConfiguration("robot_name").perform(context))
    return [*driver_entities(vehicle), *camera_entities(vehicle)]


def generate_launch_description():
    return LaunchDescription(
        [
            *common_launch_arguments(restart="true", vision_device="gpu"),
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
                    # About 6 MB a frame.
                    "sub_vision.*/depth(/color)?",
                ]
            ),
        ]
    )
