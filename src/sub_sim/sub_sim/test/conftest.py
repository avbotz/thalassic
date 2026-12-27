import sys
import tempfile
from pathlib import Path

import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory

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


@pytest.fixture
def world(tmp_path):
    """Makes a World of topics around a node."""
    from topics import World

    worlds = []

    def make(*args, **parameters) -> World:
        worlds.append(World(*args, tmp_path, **parameters))
        return worlds[-1]

    yield make
    for each in worlds:
        each.close()
    rclpy.try_shutdown()  # also after one that did not get to its end
