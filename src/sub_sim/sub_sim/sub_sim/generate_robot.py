"""Renders a vehicle's Stonefish model, sub_description's vehicles/<name>/stonefish/layout.scn.j2,
from its description."""

import csv
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from sub_description.vehicle import Transform, Vehicle

# The front camera as tuned to the July 2026 Woollett footage.
DEFAULT_CAMERA_LOOK = {"exposure_compensation": -0.7, "white_balance": None}


def thrust_curve(path: Path | str | None = None) -> dict[str, str]:
    """The thrusters' measured thrust curves as the thruster template takes them:
    `commands`, the supply `voltages` [V] and the `forces` [N] of every voltage one
    after another, space separated. From sub_control's data/t200_thrust.csv, the
    only copy of the curve, which sub_control builds its own lookup table from."""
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


def render_robot_scenario(
    vehicle: Vehicle,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    sensor_noise: bool = True,
    segmentation_camera: bool = False,
    depth_camera: bool = False,
    cameras: bool = True,
    thrust: dict[str, str] | None = None,
    battery_voltage: float = 16.0,
    camera_effects: bool = True,
    camera_look: Mapping | None = None,
) -> Path:
    """Render the vehicle's Stonefish model at a pose (in the world, NED).

    The template gets the `vehicle` itself (its name, thrusters and devices),
    `frames`, the pose of each of its frames in base_link_ned, the simulated robot's
    base link, and `meshes`, the absolute path of its meshes (Stonefish takes an
    absolute path as it is). `sensor_noise` gives the DVL, IMU and pressure sensor
    the noise of the real ones. `segmentation_camera` adds that sensor, whose
    images label the front camera's for training data (recorded for remora), and
    `depth_camera` the depth camera, which nothing in the stack reads yet. Without
    `cameras` the robot has no camera at all (Stonefish without a GPU cannot render
    one), and neither of those either.

    `thrust` is the thrusters' thrust curve (thrust_curve(), sub_control's own by
    default) and `battery_voltage` the supply voltage they start at.

    `camera_effects` gives the cameras what real ones do to an image: motion blur,
    sensor noise and, for the front camera, MJPEG artifacts. `camera_look` is the
    front camera's `exposure_compensation` [EV] and `white_balance` gains (red,
    green, blue; None leaves the colours as rendered); DEFAULT_CAMERA_LOOK by
    default.

    The template's world_pose(*poses, offset, rpy) places a free body (a torpedo,
    the dropper's ball) that starts attached to the robot: it chains `poses`, given
    in the robot's base link, onto the robot's pose and then moves the result by
    `offset` and turns it by `rpy` in its own frame.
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

    # Let Jinja resolve `{% from "thruster.j2" import ... %}`. A variable the template uses but
    # is not given raises rather than rendering as an empty attribute.
    env = Environment(
        loader=FileSystemLoader(str(robot_template_file.parent)), undefined=StrictUndefined
    )

    template = env.get_template(robot_template_file.name)

    rendered = template.render(
        PI=math.pi,
        x=x,
        y=y,
        z=z,
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        vehicle=vehicle,
        frames=vehicle.poses("base_link_ned"),
        meshes=(vehicle.directory / "meshes").as_posix(),
        world_pose=world_pose,
        sensor_noise=sensor_noise,
        segmentation_camera=segmentation_camera and cameras,
        depth_camera=depth_camera and cameras,
        cameras=cameras,
        thrust=thrust or thrust_curve(),
        battery_voltage=battery_voltage,
        camera_effects=camera_effects,
        camera_look={**DEFAULT_CAMERA_LOOK, **(camera_look or {})},
    )

    fd, temp_path = tempfile.mkstemp(
        prefix=f"{vehicle.name}_",
        suffix=".scn",
    )
    with os.fdopen(fd, "w") as f:
        f.write(rendered)

    return Path(temp_path)
