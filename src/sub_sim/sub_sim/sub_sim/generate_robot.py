import csv
import math
import tempfile
from collections.abc import Mapping
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from jinja2 import StrictUndefined, Template

from sub_description.vehicle import Transform, Vehicle
from sub_sim.truth import EXACT, Errors, at, turned

# Tuned to real Woollett footage: [EV], and gains (red, green, blue) or None for as rendered
DEFAULT_CAMERA_LOOK = {"exposure_compensation": -0.7, "white_balance": None}

# [m] from its tail
TORPEDO_MIDDLE = 0.065


def thrust_curve() -> dict[str, str]:
    path = Path(get_package_share_directory("sub_control")) / "data" / "t200_thrust.csv"
    lines = path.read_text().splitlines()
    rows = csv.reader(line for line in lines if not line.startswith("#"))
    commands, *curves = zip(*rows, strict=True)
    return {
        "commands": " ".join(commands[1:]),
        "voltages": " ".join(curve[0].removesuffix("V") for curve in curves),
        "forces": "  ".join(" ".join(curve[1:]) for curve in curves),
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
    robot = Transform.from_xyz_rpy((x, y, z), (roll, pitch, yaw))
    template = Template(
        (vehicle.directory / "stonefish" / "layout.scn.j2").read_text(), undefined=StrictUndefined
    )
    rendered = template.render(
        PI=math.pi,
        pose={"xyz": (x, y, z), "rpy": (roll, pitch, yaw)},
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
