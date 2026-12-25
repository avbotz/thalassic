import sys
import tempfile
from pathlib import Path

import pytest
from ament_index_python.packages import get_package_share_directory

from sub_sim.randomize_locs import randomize_scenario_locations, truth_file
from sub_sim.truth import Truth

PACKAGE = Path(__file__).parents[1]
SHARES = {"sub_sim": PACKAGE, "sub_vision": PACKAGE.parents[1] / "sub_vision" / "sub_vision"}


@pytest.fixture(autouse=True)
def in_the_source_tree(tmp_path, monkeypatch):
    """No test needs these two installed, or leaves a scenario behind."""

    def share(package: str) -> Path | str:
        return SHARES.get(package) or get_package_share_directory(package)

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    for name, module in list(sys.modules.items()):
        if name.startswith(("sub_sim.", "sub_vision.")) and hasattr(
            module, "get_package_share_directory"
        ):
            monkeypatch.setattr(module, "get_package_share_directory", share)


def render(course="D1", seed=0, **options) -> tuple[Path, Truth]:
    """A scenario in what ideal.yaml has for the props, and its truth."""
    scenario = randomize_scenario_locations(
        **{
            **{"DX": 0.25, "DY": 0.25, "DZ": 0.10, "DYAW": 0.10},
            **{"render_robot": lambda **_: "robot.scn", "robot_name": "marlin_v3"},
            **options,
        },
        seed=seed,
        course=course,
    )
    return scenario, Truth.load(truth_file(scenario))
