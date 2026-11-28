import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from sub_description.urdf import urdf
from sub_description.vehicle import Transform, Vehicle

VEHICLES = sorted((Path(__file__).parents[1] / "vehicles").glob("*/vehicle.yaml"))


@pytest.fixture(params=VEHICLES, ids=lambda p: p.parent.name)
def vehicle(request) -> Vehicle:
    return Vehicle.from_file(request.param)


def joints(vehicle: Vehicle) -> dict[str, tuple[str, Transform]]:
    """The URDF's fixed joints, child link to (parent link, origin)."""
    root = ET.fromstring(urdf(vehicle))
    result = {}
    for joint in root.iter("joint"):
        assert joint.get("type") == "fixed"
        origin = joint.find("origin")
        transform = Transform.from_xyz_rpy(
            tuple(float(v) for v in origin.get("xyz").split()),
            tuple(float(v) for v in origin.get("rpy").split()),
        )
        result[joint.find("child").get("link")] = (joint.find("parent").get("link"), transform)
    return result


def in_base_link(urdf_joints, link: str) -> Transform:
    pose = Transform.identity()
    while link != "base_link":
        link, origin = urdf_joints[link]
        pose = origin @ pose
    return pose


def test_it_is_a_tree_of_every_frame_below_base_link(vehicle):
    root = ET.fromstring(urdf(vehicle))
    links = [link.get("name") for link in root.iter("link")]
    assert len(links) == len(set(links))
    assert set(links) == {"base_link", *(m.child for m in vehicle.tree("base_link"))}
    # The frames above base_link (map, odom) are not the robot's.
    assert not {"map", "odom"} & set(links)


def test_it_places_the_thrusters_where_the_allocator_does(vehicle):
    """The allocation sub_control gets and the thruster frames TF gets agree."""
    urdf_joints = joints(vehicle)
    layout = vehicle.thruster_layout()
    for i, thruster in enumerate(vehicle.thrusters):
        pose = in_base_link(urdf_joints, thruster.frame)
        assert pose.t == pytest.approx(layout["allocation.thruster_positions"][3 * i : 3 * i + 3])
        direction = pose.rotate((1.0, 0.0, 0.0))
        assert direction == pytest.approx(
            layout["allocation.thruster_directions"][3 * i : 3 * i + 3]
        )


def test_every_frame_is_where_the_description_puts_it(vehicle):
    urdf_joints = joints(vehicle)
    for mount in vehicle.tree("base_link"):
        expected = vehicle.pose(mount.child)
        pose = in_base_link(urdf_joints, mount.child)
        assert pose.t == pytest.approx(expected.t, abs=1e-9), mount.child
        assert pose.M[:3, :3] == pytest.approx(expected.M[:3, :3], abs=1e-9), mount.child


def test_its_meshes_exist(vehicle):
    prefix = f"package://sub_description/vehicles/{vehicle.name}/"
    meshes = [m.get("filename") for m in ET.fromstring(urdf(vehicle)).iter("mesh")]
    assert meshes, "nothing to show"
    for mesh in meshes:
        assert mesh.startswith(prefix)
        assert (vehicle.directory / mesh.removeprefix(prefix)).is_file(), mesh


def test_base_link_ned_points_down(vehicle):
    """The mechanical drawings' frame: X right, Y back, Z down in base_link (FLU)."""
    pose = vehicle.pose("base_link_ned")
    assert pose.rotate((0.0, 0.0, 1.0)) == pytest.approx((0.0, 0.0, -1.0))
    assert pose.rotate((0.0, 1.0, 0.0)) == pytest.approx((-1.0, 0.0, 0.0))
