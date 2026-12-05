"""Per-task post-processing. Add a task's processor to PROCESSORS."""

from sub_vision.post_processors.base import TaskPostProcessor
from sub_vision.post_processors.gate import GatePostProcessor
from sub_vision.post_processors.octagon import (
    OctagonSearchImagePostProcessor,
    OctagonTablePostProcessor,
)
from sub_vision.post_processors.path_marker import PathMarkerPostProcessor
from sub_vision.post_processors.slalom import SlalomPostProcessor
from sub_vision.post_processors.torp import TorpPostProcessor

PROCESSORS: dict[str, type[TaskPostProcessor]] = {
    "gate": GatePostProcessor,
    "octagon_table": OctagonTablePostProcessor,
    "octagon_search_image": OctagonSearchImagePostProcessor,
    "path": PathMarkerPostProcessor,
    "path_marker": PathMarkerPostProcessor,
    "slalom": SlalomPostProcessor,
    "slalom_redpoles_osu": SlalomPostProcessor,
    "torp": TorpPostProcessor,
    "torp_find": TorpPostProcessor,
}
