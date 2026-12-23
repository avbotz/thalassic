import json
from pathlib import Path

import pytest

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
