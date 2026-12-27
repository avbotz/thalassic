import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tf_transformations as tft
import yaml
from ament_index_python.packages import get_package_share_directory

DEFAULT_VEHICLE = "marlin_v3"
Vec3 = tuple[float, float, float]


@dataclass(frozen=True, eq=False)
class Transform:
    """A rigid transform as a 4x4 homogeneous matrix."""

    M: np.ndarray

    @staticmethod
    def identity() -> "Transform":
        return Transform(np.identity(4))

    @staticmethod
    def from_xyz_rpy(xyz: Vec3, rpy: Vec3) -> "Transform":
        """Metres; radians, fixed-axis R = Rz(yaw) Ry(pitch) Rx(roll), as URDF and Stonefish."""
        M = tft.euler_matrix(*rpy, axes="sxyz")
        M[:3, 3] = xyz
        return Transform(M)

    @property
    def xyz(self) -> Vec3:
        return tuple(self.M[:3, 3].tolist())

    @property
    def rpy(self) -> Vec3:
        """Yaw is 0 at pitch ±90°. Not tft.euler_from_matrix: near ±90° it reads noise."""
        R = self.M
        cp = math.hypot(R[0, 0], R[1, 0])
        pitch = math.atan2(-R[2, 0], cp)
        if cp < 1e-9:
            return (math.atan2(-R[1, 2], R[1, 1]), pitch, 0.0)
        return (math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0]))

    def rotate(self, v: Vec3) -> Vec3:
        return tuple((self.M[:3, :3] @ v).tolist())

    def __matmul__(self, other: "Transform") -> "Transform":
        return Transform(self.M @ other.M)

    def inverse(self) -> "Transform":
        return Transform(tft.inverse_matrix(self.M))


@dataclass(frozen=True)
class Mount:
    """Frame names are not namespaced."""

    parent: str
    child: str
    xyz: Vec3 = (0.0, 0.0, 0.0)
    rpy: Vec3 = (0.0, 0.0, 0.0)

    @property
    def transform(self) -> Transform:
        return Transform.from_xyz_rpy(self.xyz, self.rpy)


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    rate: float  # Hz
    horizontal_fov: float  # deg


@dataclass(frozen=True)
class Device:
    frame: str  # namespaced
    camera: Camera | None = None
    positions: tuple[Vec3, ...] = ()  # of an array's elements in its frame [m], by channel


@dataclass(frozen=True)
class DepthSensor:
    frame: str  # namespaced
    z_variance: float  # m^2
    afloat: float = 0.0  # m, its depth with the vehicle afloat


@dataclass(frozen=True)
class Thruster:
    """+X is the push of a right-hand propeller on a positive command; left-hand pushes -X."""

    name: str
    frame: str
    left_hand: bool


@dataclass(frozen=True)
class Actuators:
    torpedoes: int = 0
    droppers: int = 0
    grabber: bool = False


@dataclass(frozen=True)
class Vehicle:
    name: str
    directory: Path
    mounts: tuple[Mount, ...]
    devices: dict[str, Device]
    depth: DepthSensor
    thrusters: tuple[Thruster, ...] = ()
    actuators: Actuators = Actuators()

    def frame(self, name: str) -> str:
        return f"{self.name}/{name}"

    def _top(self, frame: str) -> tuple[str, Transform]:
        """The root of the frame's tree, and the frame's pose in it."""
        by_child = {mount.child: mount for mount in self.mounts}
        pose = Transform.identity()
        while frame in by_child:
            mount = by_child[frame]
            pose = mount.transform @ pose
            frame = mount.parent
        return frame, pose

    def pose(self, frame: str, root: str = "base_link") -> Transform:
        frame_top, in_frame_top = self._top(frame)
        root_top, in_root_top = self._top(root)
        if frame_top != root_top:
            raise ValueError(f"{self.name}'s description has no transforms from {root} to {frame}")
        return in_root_top.inverse() @ in_frame_top

    def poses(self, root: str) -> dict[str, Transform]:
        return {mount.child: self.pose(mount.child, root) for mount in self.mounts}

    def calibration(self, device: str) -> Path | None:
        """What was measured of a device, in `calibration/<device>.yaml` beside the description, if it was."""
        path = self.directory / "calibration" / f"{device}.yaml"
        return path if path.is_file() else None

    @property
    def depth_position(self) -> tuple[float, float, float]:
        """Of the pressure sensor in base_link [m]: what its drivers take off to give base_link's depth."""
        return self.pose(self.depth.frame.removeprefix(f"{self.name}/")).xyz

    @property
    def capabilities(self) -> tuple[str, ...]:
        """What a mission can count on: the actuators fitted, and hydrophones."""
        fitted = [name for name, count in vars(self.actuators).items() if count]
        return (*fitted, *(["hydrophones"] if "hydrophones" in self.devices else []))

    def thruster_layout(self) -> dict[str, list]:
        """sub_control's thruster parameters, in base_link."""
        positions, directions = [], []
        for thruster in self.thrusters:
            pose = self.pose(thruster.frame)
            positions.extend(pose.xyz)
            directions.extend(pose.rotate((1.0, 0.0, 0.0)))
        return {
            "thruster_names": [t.name for t in self.thrusters],
            "allocation.thruster_positions": positions,
            "allocation.thruster_directions": directions,
            "allocation.thruster_reversed": [t.left_hand for t in self.thrusters],
        }

    @classmethod
    def from_yaml(cls, name: str, description: dict[str, Any], directory: Path) -> "Vehicle":
        def frame(f: str) -> str:
            return f"{name}/{f}"

        # mount_from and device take keyword arguments only, so an unknown key raises.
        def mount_from(parent, child, x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0) -> Mount:
            return Mount(
                str(parent),
                str(child),
                (float(x), float(y), float(z)),
                (math.radians(roll), math.radians(pitch), math.radians(yaw)),
            )

        def device(
            mount: dict, camera: dict | None = None, positions: Sequence = ()
        ) -> tuple[Mount, Device]:
            device_mount = mount_from(**mount)
            return device_mount, Device(
                frame(device_mount.child),
                Camera(**camera) if camera else None,
                tuple((float(x), float(y), float(z)) for x, y, z in positions),
            )

        devices, device_mounts = {}, []
        for role, entry in description.get("devices", {}).items():
            device_mount, devices[role] = device(**entry)
            device_mounts.append(device_mount)

        thrusters, thruster_mounts = [], []
        for i, entry in enumerate(description.get("thrusters", [])):
            pose = dict(entry)
            thruster_name = pose.pop("name", None)
            if not thruster_name:
                raise ValueError(f"thruster {i} has no name")
            propeller = pose.pop("propeller", None)
            if propeller not in ("right", "left"):
                raise ValueError(f"thruster {thruster_name}: propeller must be right or left")
            thruster_mounts.append(mount_from("base_link_ned", f"thruster_{i}_link", **pose))
            thrusters.append(
                Thruster(str(thruster_name), f"thruster_{i}_link", propeller == "left")
            )

        names = [t.name for t in thrusters]
        if len(set(names)) != len(names):
            raise ValueError(f"thruster names must be unique, not {names}")

        mounts = (
            *(mount_from(**entry) for entry in description.get("transforms", [])),
            *device_mounts,
            *thruster_mounts,
        )
        children = [m.child for m in mounts]
        if duplicates := sorted({c for c in children if children.count(c) > 1}):
            raise ValueError(f"frames with more than one parent: {duplicates}")

        depth = dict(description["depth"])
        if depth["frame"] not in {f for m in mounts for f in (m.parent, m.child)}:
            raise ValueError(f"depth frame {depth['frame']!r} is not a frame in the description")
        depth = DepthSensor(**{**depth, "frame": frame(depth["frame"])})

        actuators = Actuators(**description.get("actuators", {}))
        vehicle = cls(name, directory, mounts, devices, depth, tuple(thrusters), actuators)
        # The URDF holds only the frames below base_link.
        if detached := sorted(m.child for m in mounts if vehicle._top(m.child)[0] != "base_link"):
            raise ValueError(f"frames not below base_link: {detached}")
        return vehicle

    @classmethod
    def from_file(cls, path: Path) -> "Vehicle":
        path = Path(path)
        try:
            description = yaml.safe_load(path.read_text()) or {}
            return cls.from_yaml(path.parent.name, description, path.parent)
        except KeyError as e:
            raise ValueError(f"{path}: missing key {e}") from e
        except (TypeError, ValueError, yaml.YAMLError) as e:
            raise ValueError(f"{path}: {e}") from e


def load_vehicle(robot_name: str = DEFAULT_VEHICLE) -> Vehicle:
    share = Path(get_package_share_directory("sub_description"))
    path = share / "vehicles" / robot_name / "vehicle.yaml"
    if not path.is_file():
        raise ValueError(f"no vehicle {robot_name!r} in sub_description")

    return Vehicle.from_file(path)
