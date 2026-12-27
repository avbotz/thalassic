"""The stack on the vehicle: its drivers, and what common_launch.py starts."""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.actions import Node, PushROSNamespace
from launch_ros.substitutions import FindPackageShare

from sub_bringup.launch_arguments import refuse_unknown_arguments
from sub_description.vehicle import load_vehicle

# [s] Without the board or the IMU the hull floats up. After 3 s without the board, which may hide a
# kill and its release, sub_low says killed until the switch is pulled and released again.
RESPAWN_DELAY = 0.5


def generate_launch_description():
    vehicle = load_vehicle()
    front_camera, down_camera = vehicle.devices["front_camera"], vehicle.devices["down_camera"]
    share = FindPackageShare("sub_bringup")
    devices = share / "config" / "devices"
    camera_environment = {"FASTRTPS_DEFAULT_PROFILES_FILE": share / "config" / "camera_fastdds.xml"}

    def calibration_url(camera: str) -> str:
        """Empty if it is not calibrated: sub_vision then goes by its field of view."""
        path = vehicle.calibration(camera)
        return path.as_uri() if path else ""

    description = LaunchDescription(
        [
            PushROSNamespace(vehicle.name),
            IncludeLaunchDescription(share / "launch" / "common_launch.py"),
            Node(
                package="sub_serial_drivers",
                executable="sub_low",
                name="sub_low",
                output="both",
                respawn=True,
                respawn_delay=RESPAWN_DELAY,
                parameters=[
                    {
                        "device": "/dev/maritime",
                        "depth_frame_id": vehicle.frame("odom"),
                        "depth_child_frame_id": vehicle.frame("base_link"),
                        "depth_z_variance": vehicle.depth.z_variance,
                        # The sensor's depth with the vehicle afloat, which the board calls zero
                        "depth_afloat": vehicle.depth.afloat,
                        "depth_sensor_position": list(vehicle.depth_position),
                    }
                ],
            ),
            Node(
                package="sub_serial_drivers",
                executable="naviguider_imu_driver",
                name="naviguider_imu_driver",
                output="both",
                respawn=True,
                respawn_delay=RESPAWN_DELAY,
                parameters=[
                    {"device": "/dev/naviguider_imu", "frame_id": vehicle.devices["imu"].frame}
                ],
            ),
            Node(
                package="waterlinked_dvl_driver",
                executable="waterlinked_dvl_driver",
                name="waterlinked_dvl_driver",
                output="both",
                respawn=True,
                respawn_delay=1.0,
                parameters=[
                    devices / "waterlinked_dvl_a50.yaml",
                    {"frame_id": vehicle.devices["dvl"].frame},
                ],
                remappings=[("~/velocity", "dvl/velocity"), ("~/altitude", "altitude")],
            ),
            Node(
                package="usb_cam",
                executable="usb_cam_node_exe",
                name="logitech_c922_driver",
                # Publishes image_raw in its namespace
                namespace="front_camera",
                output="both",
                # It ends on any error of its camera, a second's loose plug included.
                respawn=True,
                respawn_delay=1.0,
                parameters=[
                    devices / "logitech_c922.yaml",
                    {
                        "frame_id": front_camera.frame,
                        "image_width": front_camera.camera.width,
                        "image_height": front_camera.camera.height,
                        "framerate": front_camera.camera.rate,
                        "camera_info_url": calibration_url("front_camera"),
                    },
                ],
                additional_env=camera_environment,
            ),
            Node(
                package="spinnaker_camera_driver",
                executable="camera_driver_node",
                # Publishes ~/image_raw
                name="down_camera",
                output="both",
                respawn=True,
                respawn_delay=1.0,
                parameters=[
                    devices / "flir_blackfly_s.yaml",
                    {
                        "frame_id": down_camera.frame,
                        "frame_rate": down_camera.camera.rate,
                        # The S: the plain Blackfly's has some of its settings elsewhere.
                        "parameter_file": FindPackageShare("spinnaker_camera_driver")
                        / "config"
                        / "blackfly_s.yaml",
                        "camerainfo_url": calibration_url("down_camera"),
                    },
                ],
                additional_env=camera_environment,
            ),
        ]
    )
    return refuse_unknown_arguments(description)
