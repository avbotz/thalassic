"""Generates URDF of vehicle from vehicle.yaml at launch."""

import xml.etree.ElementTree as ET

from sub_description.vehicle import Vehicle


def _numbers(values) -> str:
    """Each the shortest that reads back as the same float, so no precision is lost."""
    return " ".join(repr(float(v) + 0.0) for v in values)


def _mesh_visual(link: ET.Element, uri: str) -> None:
    visual = ET.SubElement(link, "visual")
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(geometry, "mesh", filename=uri)


def urdf(vehicle: Vehicle, root: str = "base_link") -> str:
    """The URDF of the frames below `root`."""
    meshes = vehicle.directory / "meshes"
    uri = f"package://sub_description/vehicles/{vehicle.name}/meshes"
    thruster_frames = {thruster.frame for thruster in vehicle.thrusters}

    robot = ET.Element("robot", name=vehicle.name)
    mounts = vehicle.tree(root)

    for name in (root, *(mount.child for mount in mounts)):
        link = ET.SubElement(robot, "link", name=name)
        if name == "base_link_ned" and (meshes / f"{vehicle.name}.glb").is_file():
            _mesh_visual(link, f"{uri}/{vehicle.name}.glb")
        if name in thruster_frames and (meshes / "thruster" / "thruster.glb").is_file():
            _mesh_visual(link, f"{uri}/thruster/thruster.glb")

    for mount in mounts:
        joint = ET.SubElement(robot, "joint", name=f"{mount.child}_joint", type="fixed")
        ET.SubElement(joint, "parent", link=mount.parent)
        ET.SubElement(joint, "child", link=mount.child)
        ET.SubElement(joint, "origin", xyz=_numbers(mount.xyz), rpy=_numbers(mount.rpy))

    ET.indent(robot)
    return '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode") + "\n"
