import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tf_transformations as tft
import yaml
from ament_index_python.packages import get_package_share_directory

Vec3 = tuple[float, float, float]


@dataclass(frozen=True, eq=False)
class Transform:
    """A rigid transform as a read-only 4x4 homogeneous matrix."""

    M: np.ndarray

    @staticmethod
    def identity() -> "Transform":
        return Transform(np.identity(4))

    @staticmethod
    def from_xyz_rpy(xyz: Vec3, rpy: Vec3) -> "Transform":
        """Fixed-axis roll, pitch, yaw in radians, R = Rz(yaw) Ry(pitch) Rx(roll): tf's 'sxyz',
        as tf2's setRPY, URDF's origin and Stonefish's rpy."""
        M = tft.euler_matrix(*rpy, axes="sxyz")
        M[:3, 3] = xyz
        return Transform(M)

    @property
    def t(self) -> Vec3:
        """The translation [m]."""
        return tuple(self.M[:3, 3].tolist())

    @property
    def xyz(self) -> Vec3:
        """The translation [m], rounded to 1e-9."""
        return self.t

    @property
    def rpy(self) -> Vec3:
        """Roll, pitch and yaw [rad], rounded to 1e-9. At pitch ±90°, where only their sum or
        difference is defined, yaw is 0. Not tft.euler_from_matrix: it only treats pitch as ±90°
        within 4 eps of it, below the noise of chained transforms, and past that reads roll
        and yaw from noise."""
        R = self.M
        cp = math.hypot(R[0, 0], R[1, 0])
        pitch = math.atan2(-R[2, 0], cp)
        if cp < 1e-9:
            return (math.atan2(-R[1, 2], R[1, 1]), pitch, 0.0)
        return (math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0]))

    def quaternion(self) -> tuple[float, float, float, float]:
        return tft.quaternion_from_matrix(self.M)

    def rotate(self, v: Vec3) -> Vec3:
        return tuple((self.M[:3, :3] @ v).tolist())

    def __matmul__(self, other: "Transform") -> "Transform":
        return Transform(self.M @ other.M)

    def inverse(self) -> "Transform":
        return Transform(tft.inverse_matrix(self.M))


@dataclass(frozen=True)
class Mount:
    """One static transform of the description, its frame names as written (not namespaced).

    `xyz` in metres and `rpy` in radians, fixed-axis and applied Z-Y-X, as in the file.
    """

    parent: str
    child: str
    xyz: Vec3 = (0.0, 0.0, 0.0)
    rpy: Vec3 = (0.0, 0.0, 0.0)

    @property
    def transform(self) -> Transform:
        """The child frame's pose in the parent frame."""
        return Transform.from_xyz_rpy(self.xyz, self.rpy)


@dataclass(frozen=True)
class Camera:
    """What a camera delivers: its image size [px], its frame rate [Hz] and its lens's
    horizontal field of view [deg]."""

    width: int
    height: int
    rate: float
    horizontal_fov: float


@dataclass(frozen=True)
class Device:
    """One device on the vehicle: how to reach this unit, and where it is mounted.

    A device is reached by exactly one of serial_number, video_device, serial_port
    or ip_address.
    """

    name: str
    frame: str | None = None
    """The frame the device reports in (its mount's child frame), namespaced."""
    serial_number: str | None = None
    video_device: str | None = None
    serial_port: str | None = None
    ip_address: str | None = None
    camera: Camera | None = None


@dataclass(frozen=True)
class DepthSensor:
    """The depth reading: the frame of the pressure sensor (namespaced) and the reading's
    variance [m^2]."""

    frame: str
    z_variance: float


@dataclass(frozen=True)
class Thruster:
    """One thruster: its name, its frame and whether it turns a left-hand (mirrored) propeller.

    The frame's +X is the way a right-hand propeller pushes on a positive command;
    a left-hand one pushes the other way.
    """

    name: str
    frame: str
    left_hand: bool


@dataclass(frozen=True)
class Vehicle:
    """One vehicle's description."""

    name: str
    directory: Path
    """vehicles/<name>, which holds its meshes and its simulator model too."""
    global_frames: frozenset[str]
    """Frames shared between vehicles, which frame() leaves un-namespaced."""
    mounts: tuple[Mount, ...]
    """Every static transform: the listed ones, device mounts and thrusters."""
    devices: dict[str, Device]
    depth: DepthSensor
    thrusters: tuple[Thruster, ...] = ()

    def frame(self, name: str) -> str:
        """Namespace a frame name, leaving the frames shared between vehicles alone."""
        return name if name in self.global_frames else f"{self.name}/{name}"

    def _top(self, frame: str) -> tuple[str, Transform]:
        """The top of the frame's tree of mounts, and the frame's pose in it."""
        by_child = {mount.child: mount for mount in self.mounts}
        pose = Transform.identity()
        while frame in by_child:
            mount = by_child[frame]
            pose = mount.transform @ pose
            frame = mount.parent
        return frame, pose

    def tree(self, root: str) -> tuple[Mount, ...]:
        """The mounts in the same tree as `root`."""
        top = self._top(root)[0]
        return tuple(mount for mount in self.mounts if self._top(mount.child)[0] == top)

    def pose(self, frame: str, root: str = "base_link") -> Transform:
        """The pose of `frame` in `root`, through the description's static transforms."""
        frame_top, in_frame_top = self._top(frame)
        root_top, in_root_top = self._top(root)
        if frame_top != root_top:
            raise ValueError(f"{self.name}'s description has no transforms from {root} to {frame}")
        return in_root_top.inverse() @ in_frame_top

    def poses(self, root: str) -> dict[str, Transform]:
        """The pose in `root` of every frame in its tree, by name."""
        return {mount.child: self.pose(mount.child, root) for mount in self.tree(root)}

    def thruster_layout(self) -> dict[str, list]:
        """The sub_control allocation parameters: each thruster's name, and its position and +X
        in base_link (FLU)."""
        positions, directions = [], []
        for thruster in self.thrusters:
            pose = self.pose(thruster.frame)
            positions.extend(pose.t)
            directions.extend(pose.rotate((1.0, 0.0, 0.0)))
        return {
            "thruster_names": [t.name for t in self.thrusters],
            "allocation.thruster_positions": positions,
            "allocation.thruster_directions": directions,
            "allocation.thruster_reversed": [t.left_hand for t in self.thrusters],
        }

    @classmethod
    def from_yaml(cls, name: str, description: dict[str, Any], directory: Path) -> "Vehicle":
        global_frames = frozenset(description.get("global_frames", []))

        def frame(f: str) -> str:
            return f if f in global_frames else f"{name}/{f}"

        def mount(entry: dict[str, Any]) -> Mount:
            """Takes keyword arguments only from the file, so an unknown key raises rather than
            silently reading as zero."""

            def read(parent, child, x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0):
                return Mount(
                    str(parent),
                    str(child),
                    (float(x), float(y), float(z)),
                    (math.radians(roll), math.radians(pitch), math.radians(yaw)),
                )

            return read(**entry)

        devices = {}
        device_mounts = []
        for role, entry in description.get("devices", {}).items():
            entry = dict(entry)
            device_mount = mount(entry.pop("mount")) if "mount" in entry else None
            camera = Camera(**entry.pop("camera")) if "camera" in entry else None
            identity = {key: str(value) for key, value in entry.items()}
            if len(identity) != 1:
                raise ValueError(f"device {role!r} needs exactly one address, has {identity}")
            if device_mount is not None:
                device_mounts.append(device_mount)
            devices[role] = Device(
                role,
                frame(device_mount.child) if device_mount else None,
                camera=camera,
                **identity,
            )

        thrusters, thruster_mounts = [], []
        for i, entry in enumerate(description.get("thrusters", [])):
            pose = dict(entry)

            thruster_name = pose.pop("name", None)
            if not thruster_name:
                raise ValueError(f"thruster {i} has no name")

            propeller = pose.pop("propeller", None)
            if propeller not in ("right", "left"):
                raise ValueError(f"thruster {thruster_name}: propeller must be right or left")

            if "parent" in pose or "child" in pose:
                raise ValueError(
                    f"thruster {thruster_name}: thrusters are always base_link_ned to "
                    "thruster_<i>_link, so take no parent or child"
                )

            thruster_mounts.append(
                mount({"parent": "base_link_ned", "child": f"thruster_{i}_link", **pose})
            )
            thrusters.append(
                Thruster(str(thruster_name), f"thruster_{i}_link", propeller == "left")
            )

        names = [t.name for t in thrusters]
        if len(set(names)) != len(names):
            raise ValueError(f"thruster names must be unique, not {names}")

        mounts = (
            *(mount(entry) for entry in description.get("transforms", [])),
            *device_mounts,
            *thruster_mounts,
        )
        children = [m.child for m in mounts]
        if duplicates := sorted({c for c in children if children.count(c) > 1}):
            raise ValueError(f"frames with more than one parent: {duplicates}")

        # Unknown keys raise, as for transforms.
        depth_entry = dict(description["depth"])
        depth_frame = depth_entry.pop("frame")
        depth = DepthSensor(
            frame=frame(depth_frame),
            z_variance=float(depth_entry.pop("z_variance")),
            **depth_entry,
        )
        if depth_frame not in {f for m in mounts for f in (m.parent, m.child)}:
            raise ValueError(f"depth frame {depth_frame!r} is not a frame in the description")

        return cls(
            name=name,
            directory=directory,
            global_frames=global_frames,
            mounts=mounts,
            devices=devices,
            depth=depth,
            thrusters=tuple(thrusters),
        )

    @classmethod
    def from_file(cls, path: Path) -> "Vehicle":
        path = Path(path)

        # Launch prints only an exception's message, so it has to say which file and key.
        try:
            description = yaml.safe_load(path.read_text()) or {}

            return cls.from_yaml(path.parent.name, description, path.parent)
        except KeyError as e:
            raise ValueError(f"{path}: missing key {e}") from e
        except (TypeError, ValueError, yaml.YAMLError) as e:
            raise ValueError(f"{path}: {e}") from e


def load_vehicle(robot_name: str) -> Vehicle:
    share = Path(get_package_share_directory("sub_description"))
    path = share / "vehicles" / robot_name / "vehicle.yaml"

    if not path.is_file():
        raise ValueError(f"no vehicle {robot_name!r} in sub_description")

    return Vehicle.from_file(path)
