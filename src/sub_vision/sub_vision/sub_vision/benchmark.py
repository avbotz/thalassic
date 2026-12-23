"""Times the networks of models.yaml on this computer, with the options that may make them faster,
and checks that they still find the same. The first thing to run on the vehicle's computer:

    ros2 run sub_vision benchmark
    ros2 run sub_vision benchmark --only gate_pose --images footage/

Frames come at the cameras' rates, as they do in the water: back to back, a GPU would run at a
higher clock. Files beside a network's own called <network>.<variant>.onnx are timed as well. This
makes one of half precision:

    uv run --no-project --with onnx --with onnxruntime python -c "
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    model = onnx.load('weights/gate_pose.onnx')
    onnx.save(convert_float_to_float16(model, keep_io_types=True), 'weights/gate_pose.fp16.onnx')"

Choose the fastest that shifts nothing by more than half a pixel or 0.02 of score. Options go into
models.yaml's providers, another file into its networks.
"""

from __future__ import annotations

import argparse
import itertools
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
from sub_vision.detection import Detection
from sub_vision.detector import Detector, Picture, Runner, open_runner
from sub_vision.models import CAMERAS, INPUT_SHAPE, Config, Spec, workspace_path
from sub_vision.schedule import Schedule

# What to try on each provider, on top of models.yaml's options
VARIATIONS = {
    "CUDAExecutionProvider": [
        {"prefer_nhwc": nhwc, "enable_cuda_graph": graph}
        for nhwc, graph in itertools.product("01", "01")
    ]
}
WARM_UP = 20  # runs, unless they take longer than all that is timed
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


class Stopwatch:
    """A runner that notes how long each run takes [s]."""

    def __init__(self, runner: Runner):
        self._runner = runner
        self.seconds: list[float] = []

    def __getattr__(self, name):
        return getattr(self._runner, name)

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        start = time.perf_counter()
        out = self._runner.run(x)
        self.seconds.append(time.perf_counter() - start)
        return out


def paced(network: Detector, images: Sequence[np.ndarray], rate: float, seconds: float):
    """How long [s] each frame took, coming at ``rate`` for so many ``seconds``."""
    for _ in range(WARM_UP):
        start = time.perf_counter()
        network.infer(Picture(images[0]))
        if (time.perf_counter() - start) * WARM_UP > seconds:
            break
    took = []
    begun = due = time.perf_counter()
    while due < begun + seconds or len(took) < FEWEST:
        time.sleep(max(0.0, due - time.perf_counter()))
        start = time.perf_counter()
        network.infer(Picture(images[len(took) % len(images)]))
        took.append(time.perf_counter() - start)
        due = max(due + 1.0 / rate, time.perf_counter())
    return took


def shift(reference: Sequence[Detection], other: Sequence[Detection]) -> tuple[float, float]:
    """How far [px] the points of the reference's detections, and by how much their scores, are off
    in the others at worst; infinitely if one is not there."""
    pixels = scores = 0.0
    for wanted in reference:
        same = [found for found in other if found.label == wanted.label]
        if not same:
            return np.inf, np.inf
        found = min(same, key=lambda f: np.abs(f.box - wanted.box).max())
        pixels = max(pixels, np.abs(found.box - wanted.box).max())
        if wanted.keypoints is not None:
            seen = wanted.keypoints[:, 2] > 0.5
            off = np.abs(found.keypoints - wanted.keypoints)[seen, :2]
            pixels = max(pixels, off.max(initial=0.0))
        scores = max(scores, abs(found.score - wanted.score))
    return pixels, scores


def scene(size: tuple[int, int]) -> np.ndarray:
    """Something to look at when there are no photographs: props' pictures and coloured bars."""
    width, height = size
    rng = np.random.default_rng(0)
    waves = cv2.resize(rng.random((18, 32), np.float32), size, interpolation=cv2.INTER_CUBIC)
    image = np.empty((height, width, 3), np.uint8)
    image[:] = (170, 130, 40)
    image = cv2.convertScaleAbs(image * (0.8 + 0.4 * waves[..., None]))
    templates = Path(get_package_share_directory("sub_vision")) / "templates"
    pictures = sorted(templates.glob("*.png"))
    row = height / len(pictures)
    for i, path in enumerate(pictures):
        for j, part in enumerate((0.25, 0.5, 0.9)):
            side = int(min(part * row, 0.23 * width))
            x, y = int(width * (0.08 + 0.3 * j)), int(row * (i + 0.05))
            image[y : y + side, x : x + side] = cv2.resize(cv2.imread(str(path)), (side, side))
    for x, colour in ((0.3, (30, 30, 190)), (0.62, (235, 235, 235)), (0.94, (20, 110, 230))):
        x = int(width * x)
        image[height // 4 : height // 4 * 3, x : x + width // 90] = colour
    return image


def measure(
    spec: Spec, path: Path, device: str, config: Config, images, rate, seconds
) -> list[dict]:
    """A row for each variation of the options, the first being models.yaml's own."""
    rows = []

    def run(name: str, options: dict[str, dict[str, str]]) -> str:
        """Returns the provider it ran on."""
        try:
            runner = Stopwatch(open_runner(str(path), device, INPUT_SHAPE, print, options))
            network = Detector(runner, spec.classes, spec.keypoints)
            runner.seconds.clear()
            took = paced(network, images, rate, seconds)
            inside = runner.seconds[-len(took) :]
            # Every detection counts for this, however unsure
            unsure = tuple(replace(c, threshold=0.05) for c in spec.classes)
            found = [Detector(runner, unsure, spec.keypoints).infer(Picture(i)) for i in images]
        except Exception as error:  # some options need what the model or the build lacks
            rows.append({"name": name, "refused": str(error)})
            return ""
        rows.append(
            {
                "name": f"{name} ({runner.name})",
                "all": np.percentile(took, (50, 95, 99)) * 1e3,
                "network": np.median(inside) * 1e3,
                "left": runner.on_cpu.total(),
                "found": found,
            }
        )
        runner.close()
        return runner.provider

    provider = run(path.name, config.providers)
    own = config.providers.get(provider, {})
    for variation in VARIATIONS.get(provider, ()):
        if variation.items() <= own.items():
            continue
        name = path.name + "".join(f" {k}={v}" for k, v in variation.items())
        run(name, {**config.providers, provider: {**own, **variation}})
    return rows


def report(rows: list[dict]) -> None:
    reference = rows[0].get("found", [])
    for row in rows:
        if "refused" in row:
            print(f"  {row['name']}: refused: {row['refused']}")
            continue
        p50, p95, p99 = row["all"]
        line = f"  {row['name']}: {p50:.1f} ms, p95 {p95:.1f}, p99 {p99:.1f}, "
        line += f"{row['network']:.1f} of it in the network"
        if row is not rows[0] and (count := sum(map(len, reference))):
            pairs = zip(reference, row["found"], strict=False)
            pixels, scores = np.max([shift(a, b) for a, b in pairs], axis=0, initial=0.0)
            line += f"; off by {pixels:.2f} px and {scores:.3f} of score in {count} detections"
        elif row is not rows[0]:
            line += "; nothing found to compare: give it --images that show props"
        if row["left"]:
            line += f"; {row['left']} operators on the CPU"
        print(line)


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
    parser.add_argument("--images", type=Path, help="a folder of photographs to look at")
    parser.add_argument("--seconds", type=float, default=10.0, help="of frames for each setting")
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
        own = args.model_dir / spec.file
        if not own.exists():
            print(f"{stem}: missing, pixi run fetch-weights", file=sys.stderr)
            continue
        camera = cameras[spec.cameras[0]]
        images = photographs or [scene((camera.width, camera.height))]
        print(f"{stem} at {camera.rate:g} Hz:", flush=True)
        rows = []
        for path in (own, *sorted(args.model_dir.glob(f"{stem}.*.onnx"))):
            rows += measure(spec, path, args.device, config, images, camera.rate, args.seconds)
        report(rows)
        if "all" in rows[0]:
            costs[spec.file] = rows[0]["all"][0] * 1e-3
    if costs and not args.only:
        loads(costs, config, {name: camera.rate for name, camera in cameras.items()})
    return 0 if costs else 1


if __name__ == "__main__":
    sys.exit(main())
