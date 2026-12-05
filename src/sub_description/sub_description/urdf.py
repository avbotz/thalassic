import xml.etree.ElementTree as ET

from sub_description.vehicle import Vehicle


def _mesh_visual(link: ET.Element, uri: str) -> None:
    visual = ET.SubElement(link, "visual")
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(geometry, "mesh", filename=uri)


def urdf(vehicle: Vehicle) -> str:
    uri = f"package://sub_description/vehicles/{vehicle.name}/meshes"
    thruster_frames = {thruster.frame for thruster in vehicle.thrusters}

    robot = ET.Element("robot", name=vehicle.name)
    for name in ("base_link", *(mount.child for mount in vehicle.mounts)):
        link = ET.SubElement(robot, "link", name=name)
        if name == "base_link_ned":
            _mesh_visual(link, f"{uri}/{vehicle.name}.glb")

        if name in thruster_frames:
            _mesh_visual(link, f"{uri}/thruster/thruster.glb")

    for mount in vehicle.mounts:
        joint = ET.SubElement(robot, "joint", name=f"{mount.child}_joint", type="fixed")
        ET.SubElement(joint, "parent", link=mount.parent)
        ET.SubElement(joint, "child", link=mount.child)
        ET.SubElement(
            joint, "origin", xyz=" ".join(map(str, mount.xyz)), rpy=" ".join(map(str, mount.rpy))
        )

    ET.indent(robot)
    return '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode") + "\n"
