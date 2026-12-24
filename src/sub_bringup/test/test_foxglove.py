import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from sub_description.urdf import urdf
from sub_description.vehicle import load_vehicle

LAYOUTS = sorted((Path(__file__).resolve().parents[1] / "foxglove").glob("*.json"))


def panels(node):
    """The panels a layout, or a tab's, places."""
    if isinstance(node, dict):
        yield from panels(node["first"])
        yield from panels(node["second"])
    elif node:
        yield node


@pytest.mark.parametrize("path", LAYOUTS, ids=lambda p: p.stem)
def test_a_layout_places_the_panels_it_configures(path):
    """Foxglove shows an empty panel for one without the other, and says nothing."""
    layout = json.loads(path.read_text())
    config = layout["configById"]
    placed = list(panels(layout["layout"]))
    for name, settings in config.items():
        if name.startswith("Tab!"):
            for tab in settings["tabs"]:
                placed += panels(tab.get("layout"))
    assert sorted(placed) == sorted(config)


@pytest.mark.parametrize("path", LAYOUTS, ids=lambda p: p.stem)
def test_the_map_shows_the_vehicle_and_all_that_is_found(path):
    """Foxglove shows a frame that a layout does not name, with a label over the vehicle, and leaves
    out such a topic."""
    links = ElementTree.fromstring(urdf(load_vehicle("marlin_v3"))).iter("link")
    frames = {f"frame:marlin_v3/{name}" for name in ("odom", *(link.get("name") for link in links))}
    found = ("vision/props", "acoustics/props", "vision/detections", "vision/detections_down")
    for name, panel in json.loads(path.read_text())["configById"].items():
        if name.startswith("3D!"):
            assert set(panel["transforms"]) == frames, name
            assert all(panel["topics"][f"/marlin_v3/{topic}"]["visible"] for topic in found), name
