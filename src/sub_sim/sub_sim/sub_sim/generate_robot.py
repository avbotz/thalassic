"""Renders a vehicle's Stonefish model (sub_description's vehicles/<name>/stonefish/layout.scn.j2)."""

import csv
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from jinja2 import Environment, StrictUndefined

from sub_description.vehicle import Transform, Vehicle
from sub_sim.truth import EXACT, Errors, at, turned

# Tuned to real Woollett footage
DEFAULT_CAMERA_LOOK = {"exposure_compensation": -0.7, "white_balance": None}

# [m] from its tail, where a torpedo is the thickest
TORPEDO_MIDDLE = 0.065


def thrust_curve(path: Path | str | None = None) -> dict[str, str]:
    """sub_control's data/t200_thrust.csv as the template takes it, space separated: `commands`,
    supply `voltages` [V], and the `forces` [N] of every voltage one after another."""
    if path is None:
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
    """Each frame's pose in base_link_ned: the cameras' and the torpedoes' as they really are, which
    the vehicle does not know."""
    middle = at(TORPEDO_MIDDLE, 0.0)

    def shot(left: float, up: float) -> Transform:
        """x is along the tube, y to its right, z down. Turned about its middle: about their tails the
        two, which lie 4 mm apart, would push into each other, and one gets stuck."""
        turn = turned(0.0, errors.tubes_up + up, -errors.tubes_left - left)
        return middle @ turn @ middle.inverse()

    off = {
        "front_camera_optical": turned(errors.front_x, errors.front_y, errors.front_z),
        "down_camera_optical": turned(errors.down_x, errors.down_y, errors.down_z),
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
    thrust: dict[str, str] | None = None,
    battery_voltage: float = 16.0,
    camera_look: Mapping | None = None,
    errors: Errors = EXACT,
) -> Path:
    """Render the vehicle's Stonefish model at a pose (in the world, NED).

    The template gets `vehicle`, `frames` (true_frames: base_link_ned is the simulated robot's base
    link) and `meshes` (absolute, as Stonefish takes paths as is).
    `segmentation_camera` labels the front camera's images for training data. Without `cameras`
    (Stonefish without a GPU cannot render one) there is no camera at all.

    `thrust` defaults to thrust_curve(); `battery_voltage` is the supply voltage at start.
    `camera_look` is the front camera's `exposure_compensation` [EV] and `white_balance` gains
    (red, green, blue; None leaves colours as rendered).

    The template's world_pose(*poses, offset, rpy) places a free body that starts attached to the
    robot (a torpedo): `poses`, in base_link_ned, chained onto the robot's pose, then moved by
    `offset` and turned by `rpy` in its own frame.
    """
    robot_template_file = vehicle.directory / "stonefish" / "layout.scn.j2"
    robot = Transform.from_xyz_rpy((x, y, z), (roll, pitch, yaw))

    def world_pose(
        *poses: Transform,
        offset: Sequence[float] = (0.0, 0.0, 0.0),
        rpy: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Transform:
        transform = robot
        for pose in (*poses, Transform.from_xyz_rpy(tuple(offset), tuple(rpy))):
            transform = transform @ pose
        return transform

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
        meshes=(vehicle.directory / "meshes").as_posix(),
        world_pose=world_pose,
        segmentation_camera=segmentation_camera and cameras,
        depth_camera=depth_camera and cameras,
        cameras=cameras,
        thrust=thrust or thrust_curve(),
        battery_voltage=battery_voltage,
        camera_look={**DEFAULT_CAMERA_LOOK, **(camera_look or {})},
    )

    fd, temp_path = tempfile.mkstemp(
        prefix=f"{vehicle.name}_",
        suffix=".scn",
    )
    with os.fdopen(fd, "w") as f:
        f.write(rendered)

    return Path(temp_path)
