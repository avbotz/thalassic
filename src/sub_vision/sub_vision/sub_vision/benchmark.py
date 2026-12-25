"""Times the networks of models.yaml on this computer. The first thing to run on the vehicle's:

    ros2 run sub_vision benchmark
    ros2 run sub_vision benchmark --only gate_pose --images footage/

Frames come at the cameras' rates, as they do in the water: back to back, a GPU would run at a
higher clock. Files beside a network's own called <network>.<variant>.onnx are timed as well. What is
faster is worth an entry in models.yaml, as are ONNX Runtime's options there.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from ament_index_python.packages import get_package_share_directory

from sub_description.game import load_game
from sub_description.vehicle import load_vehicle
from sub_vision import detector
from sub_vision.detector import Picture
from sub_vision.models import CAMERAS, Config, Network, Spec, workspace_path
from sub_vision.schedule import Schedule

FEWEST = 3  # runs timed
# The tasks of sub_mission's trees, by what each focuses on
TASKS = {
    "gate": ["gate"],
    "slalom": ["slalom_*", "path_1"],
    "bins": ["bin_*", "path_2"],
    "torpedoes": ["torpedo_board", "opening_*"],
    "octagon": ["octagon", "image_*", "table", "object_*", "basket_*"],
    "home": ["gate", "slalom_*"],
}


def paced(network: Network, images: Sequence[np.ndarray], rate: float, seconds: float):
    """How long [s] each frame took, coming at ``rate`` for so many ``seconds``."""
    took = []
    begun = due = time.perf_counter()
    while due < begun + seconds or len(took) < FEWEST:
        time.sleep(max(0.0, due - time.perf_counter()))
        start = time.perf_counter()
        network.infer(Picture(images[len(took) % len(images)]))
        took.append(time.perf_counter() - start)
        due = max(due + 1.0 / rate, time.perf_counter())
    return took


def loads(costs: dict[str, float], config: Config, rates: dict[str, float]) -> None:
    """What share of the time each task's networks take, at the times measured [s]."""
    networks = [_Timed(s, costs[s.file]) for s in config.networks if s.file in costs]
    schedule = Schedule(networks, load_game())
    print("The networks each task needs, on every frame:")
    for task, focus in TASKS.items():
        schedule.focus_on(focus)
        load, needed = 0.0, []
        for camera in CAMERAS:
            names = schedule.needed(camera)
            load += rates[camera] * sum(n.cost for n in names)
            needed += [f"{camera}: {', '.join(n.name for n in names)}"] if names else []
        verdict = f"{load:.0%} of the time" if load < 1 else f"only 1 frame in {load:.1f}"
        print(f"  {task}: {verdict} ({'; '.join(needed)})")


class _Timed:
    """As much of a Network as the schedule needs."""

    def __init__(self, spec: Spec, cost: float):
        self.spec, self.name, self.cost = spec, Path(spec.file).stem, cost


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    share = Path(get_package_share_directory("sub_vision"))
    parser.add_argument("--only", nargs="+", metavar="NETWORK", help="just these, by file name")
    parser.add_argument("--images", type=Path, help="a folder of photographs to look at, not noise")
    parser.add_argument("--seconds", type=float, default=10.0, help="of frames for each file")
    parser.add_argument("--device", default="auto", choices=detector.DEVICES)
    parser.add_argument("--networks", type=Path, default=share / "config" / "models.yaml")
    parser.add_argument("--model-dir", type=Path, default=workspace_path("weights"))
    parser.add_argument("--robot", default="marlin_v3", help="whose cameras to stand in for")
    args = parser.parse_args(argv)

    config = Config.load(args.networks)
    vehicle = load_vehicle(args.robot)
    cameras = {name: vehicle.devices[f"{name}_camera"].camera for name in CAMERAS}
    photographs = []
    if args.images:
        photographs = [cv2.imread(str(p)) for p in sorted(args.images.iterdir())]
        photographs = [image for image in photographs if image is not None]
        if not photographs:
            parser.error(f"no images in {args.images}")
    costs = {}
    for spec in config.networks:
        stem = Path(spec.file).stem
        if args.only and stem not in args.only:
            continue
        if not (args.model_dir / spec.file).exists():
            print(f"{stem}: missing, pixi run fetch-weights", file=sys.stderr)
            continue
        camera = cameras[spec.cameras[0]]
        noise = np.random.default_rng(0).integers(
            0, 255, (camera.height, camera.width, 3), np.uint8
        )
        print(f"{stem} at {camera.rate:g} Hz:", flush=True)
        for path in (args.model_dir / spec.file, *sorted(args.model_dir.glob(f"{stem}.*.onnx"))):
            network = Network(
                replace(spec, file=path.name), args.model_dir, args.device, config.providers, print
            )
            took = paced(network, photographs or [noise], camera.rate, args.seconds)
            p50, p95 = np.percentile(took, (50, 95)) * 1e3
            print(f"  {path.name} ({network.provider}): {p50:.1f} ms, p95 {p95:.1f}")
            costs.setdefault(spec.file, p50 * 1e-3)
            network.close()
    if costs and not args.only:
        loads(costs, config, {name: camera.rate for name, camera in cameras.items()})
    return 0 if costs else 1


if __name__ == "__main__":
    sys.exit(main())
