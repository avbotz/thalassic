import csv
import math
import tempfile
from collections.abc import Mapping
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from jinja2 import Environment, StrictUndefined

from sub_description.vehicle import Transform, Vehicle
from sub_sim.truth import EXACT, Errors, at, turned

# Tuned to real Woollett footage: [EV], and gains (red, green, blue) or None for as rendered
DEFAULT_CAMERA_LOOK = {"exposure_compensation": -0.7, "white_balance": None}

# [m] from its tail, where a torpedo is the thickest
TORPEDO_MIDDLE = 0.065


def thrust_curve() -> dict[str, str]:
    path = Path(get_package_share_directory("sub_control")) / "data" / "t200_thrust.csv"
    with open(path, newline="") as f:
        rows = list(csv.reader(line for line in f if not line.startswith("#")))
    header, data = rows[0], rows[1:]
    return {
        "commands": " ".join(row[0] for row in data),
        "voltages": " ".join(name.removesuffix("V") for name in header[1:]),
        "forces": "  ".join(" ".join(row[k] for row in data) for k in range(1, len(header))),
    }


def true_frames(vehicle: Vehicle, errors: Errors) -> dict[str, Transform]:
    """In base_link_ned."""
    middle = at(TORPEDO_MIDDLE, 0.0)

    def shot(left: float, up: float) -> Transform:
        """Turned about its middle: about their tails the two jam."""
        turn = turned(0.0, errors.tubes_up + up, -errors.tubes_left - left)
        return middle @ turn @ middle.inverse()

    off = {
        "front_camera_optical": turned(errors.front_x, errors.front_y, errors.front_z),
        "down_camera_optical": turned(errors.down_x, errors.down_y, errors.down_z),
        "dvl_link": turned(0.0, 0.0, errors.dvl_turn),
        "torpedo_0_link": shot(errors.shot_0_left, errors.shot_0_up),
        "torpedo_1_link": shot(errors.shot_1_left, errors.shot_1_up),
    }
    return {
        name: pose @ off[name] if name in off else pose
        for name, pose in vehicle.poses("base_link_ned").items()
    }


def render_robot_scenario(
    vehicle: Vehicle,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    segmentation_camera: bool = False,
    depth_camera: bool = False,
    cameras: bool = True,
    battery_voltage: float = 16.0,
    camera_look: Mapping = DEFAULT_CAMERA_LOOK,
    errors: Errors = EXACT,
) -> Path:
    """At a pose in the world (NED). Without a GPU Stonefish takes no `cameras`."""
    robot_template_file = vehicle.directory / "stonefish" / "layout.scn.j2"
    robot = Transform.from_xyz_rpy((x, y, z), (roll, pitch, yaw))

    def world_pose(pose: Transform) -> Transform:
        return robot @ pose

    template = Environment(undefined=StrictUndefined).from_string(robot_template_file.read_text())

    rendered = template.render(
        PI=math.pi,
        x=x,
        y=y,
        z=z,
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        vehicle=vehicle,
        frames=true_frames(vehicle, errors),
        errors=errors,
        meshes=(vehicle.directory / "meshes").as_posix(),
        world_pose=robot.__matmul__,
        segmentation_camera=segmentation_camera and cameras,
        depth_camera=depth_camera and cameras,
        cameras=cameras,
        thrust=thrust_curve(),
        battery_voltage=battery_voltage,
        camera_look=camera_look,
    )

    with tempfile.NamedTemporaryFile(
        "w", prefix=f"{vehicle.name}_", suffix=".scn", delete=False
    ) as f:
        f.write(rendered)
    return Path(f.name)
