"""The stack on the vehicle: its drivers, and what common_launch.py starts."""

from functools import partial

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.actions import Node, PushROSNamespace
from launch_ros.substitutions import FindPackageShare

from sub_bringup.launch_arguments import refuse_unknown_arguments
from sub_description.vehicle import load_vehicle

RESPAWN_DELAY = 0.5  # [s]

driver = partial(Node, output="both", respawn=True)


def generate_launch_description():
    vehicle = load_vehicle()
    front_camera, down_camera = vehicle.cameras["front_camera"], vehicle.cameras["down_camera"]
    share = FindPackageShare("sub_bringup")
    devices = share / "config" / "devices"
    camera_environment = {"FASTDDS_DEFAULT_PROFILES_FILE": share / "config" / "camera_fastdds.xml"}

    def calibration_url(camera: str) -> str:
        """Empty if it is not calibrated: sub_vision then goes by its field of view."""
        path = vehicle.calibration(camera)
        return path.as_uri() if path else ""

    description = LaunchDescription(
        [
            PushROSNamespace(vehicle.name),
            IncludeLaunchDescription(share / "launch" / "common_launch.py"),
            driver(
                package="sub_serial_drivers",
                executable="sub_low",
                name="sub_low",
                respawn_delay=RESPAWN_DELAY,
                parameters=[
                    {
                        "device": "/dev/maritime",
                        "depth_frame_id": vehicle.frame("odom"),
                        "depth_child_frame_id": vehicle.frame("base_link"),
                        "depth_z_variance": vehicle.depth.z_variance,
                        "depth_afloat": vehicle.depth.afloat,
                        "depth_sensor_position": list(vehicle.depth_position),
                    }
                ],
            ),
            driver(
                package="sub_serial_drivers",
                executable="naviguider_imu_driver",
                name="naviguider_imu_driver",
                respawn_delay=RESPAWN_DELAY,
                parameters=[
                    {"device": "/dev/naviguider_imu", "frame_id": vehicle.devices["imu"].frame}
                ],
            ),
            driver(
                package="waterlinked_dvl_driver",
                executable="waterlinked_dvl_driver",
                name="waterlinked_dvl_driver",
                respawn_delay=1.0,
                parameters=[
                    devices / "waterlinked_dvl_a50.yaml",
                    {"frame_id": vehicle.devices["dvl"].frame},
                ],
                remappings=[("~/velocity", "dvl/velocity"), ("~/altitude", "altitude")],
            ),
            driver(
                package="usb_cam",
                executable="usb_cam_node_exe",
                name="logitech_c922_driver",
                namespace="front_camera",
                respawn_delay=1.0,
                parameters=[
                    devices / "logitech_c922.yaml",
                    {
                        "frame_id": vehicle.devices["front_camera"].frame,
                        "image_width": front_camera.width,
                        "image_height": front_camera.height,
                        "framerate": front_camera.rate,
                        "camera_info_url": calibration_url("front_camera"),
                    },
                ],
                additional_env=camera_environment,
            ),
            driver(
                package="spinnaker_camera_driver",
                executable="camera_driver_node",
                name="down_camera",
                respawn_delay=1.0,
                parameters=[
                    devices / "flir_blackfly_s.yaml",
                    {
                        "frame_id": vehicle.devices["down_camera"].frame,
                        "frame_rate": down_camera.rate,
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
