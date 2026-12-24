"""Opens what the recorder writes."""

from pathlib import Path

import rosbag2_py

from sub_bringup.workspace import task


def open_bag(bag: Path) -> rosbag2_py.SequentialReader:
    """`bag`: its folder, or one of its files. Raises ValueError, saying what to do, if it has no
    end: rosbag2 only says that no storage could be initialized."""
    if not bag.exists():
        raise ValueError(f"there is no bag {bag}")
    if bag.is_dir() and not (bag / "metadata.yaml").exists():
        raise ValueError(
            f"{bag} is still being recorded, or was cut off. If it is being recorded, "
            f"{task('run_config')} no-record finishes it, and record then starts the next. "
            f"If it was cut off: ros2 bag reindex {bag}"
        )
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=""),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    return reader
