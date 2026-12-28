"""Records a bag until its standard input closes. `ros2 bag record` deadlocks if it is told to end twice."""

import argparse
import sys

from ament_index_python.packages import get_package_share_path
from rosbag2_py import Recorder, RecordOptions, StorageOptions

STORAGE_CONFIG = get_package_share_path("sub_bringup") / "config" / "mcap_writer.yaml"
CACHE = 100 * 2**20  # [bytes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag")
    parser.add_argument("--exclude-regex", default="")
    parser.add_argument("--version", default="")
    parser.add_argument("--use-sim-time", action="store_true")
    args = parser.parse_args()

    storage = StorageOptions(
        uri=args.bag,
        storage_id="mcap",
        storage_config_uri=str(STORAGE_CONFIG),
        max_cache_size=CACHE,
        custom_data={"version": args.version},
    )
    options = RecordOptions()
    options.all_topics = True
    options.exclude_regex = args.exclude_regex
    options.use_sim_time = args.use_sim_time
    options.disable_keyboard_controls = True

    recorder = Recorder(storage, options)
    recorder.start_spin()
    try:
        recorder.record()
        sys.stdin.read()
    finally:
        recorder.stop()
        recorder.stop_spin()


if __name__ == "__main__":
    main()
