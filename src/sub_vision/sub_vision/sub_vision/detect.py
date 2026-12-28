"""What the networks of models.yaml see in pictures from a pool, without the vehicle:

    ros2 run sub_vision detect footage/ --out seen/
    ros2 run sub_vision detect bin.jpg --camera down

Writes a copy of each picture with what was found drawn on it, and all of it to detections.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np
from ament_index_python.packages import get_package_share_directory

from sub_description.game import DEFAULT_GAME, load_game
from sub_vision import crops, detector, look
from sub_vision.camera import nominal_matrix
from sub_vision.detection import CAMERAS, Detection, View
from sub_vision.models import Config, Network, workspace_path
from sub_vision.schedule import Look, Schedule

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
# From the optical frame to a level vehicle's; the down image has ahead at its top
LEVEL = {
    "front": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    "down": np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
}


def level_view(camera: str, size: tuple[int, int], horizontal_fov: float) -> View:
    matrix = nominal_matrix(size, horizontal_fov)
    return View(camera, 0.0, LEVEL[camera], np.zeros(3), matrix, np.zeros(5), size)


def looks_at(view: View, networks: Sequence[Network], only_whole: bool) -> list[Look]:
    looks = [Look(network) for network in networks]
    if only_whole:
        return looks
    return looks + [
        Look(network, region)
        for network in networks
        if network.spec.spans
        for region in crops.sweep(view, network.input_size)
    ]


def draw(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = image.copy()
    thick = max(1, round(max(image.shape) / 800))
    for d in detections:
        hue = np.uint8([[[sum(map(ord, d.label)) * 37 % 180, 255, 255]]])
        colour = tuple(int(c) for c in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
        for x, y, score in () if d.keypoints is None else d.keypoints:
            if score > 0.5:
                cv2.circle(out, (int(round(x)), int(round(y))), 3 * thick, colour, -1)
        at = (max(0, x1), max(14 * thick, y1 - 4 * thick))
        cv2.putText(out, f"{d.label} {d.score:.2f}", at, 0, 0.5 * thick, colour, thick, cv2.LINE_AA)
    return out


def as_json(d: Detection) -> dict:
    keypoints = {} if d.keypoints is None else {"keypoints": d.keypoints.round(2).tolist()}
    box = np.round(d.box, 1).tolist()
    return {"label": d.label, "score": round(d.score, 3), "box": box, **keypoints}


def find_pictures(paths: Iterable[Path]) -> list[Path]:
    files = []
    for path in paths:
        found = sorted(path.iterdir()) if path.is_dir() else [path]
        files += [f for f in found if f.suffix.lower() in SUFFIXES]
    return files


def open_networks(args: argparse.Namespace) -> list[Network]:
    config = Config.load(args.networks)
    networks = []
    for spec in config.networks:
        if args.camera not in spec.cameras or (args.only and Path(spec.file).stem not in args.only):
            continue
        try:
            networks.append(Network(spec, args.model_dir, args.device, config.providers, print))
        except FileNotFoundError as error:
            print(f"{error}: pixi run fetch-weights", file=sys.stderr)
    return networks


def parse_arguments(
    argv: Sequence[str] | None,
) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    share = Path(get_package_share_directory("sub_vision"))
    parser.add_argument("pictures", type=Path, nargs="+", help="files, or folders of them")
    parser.add_argument("--out", type=Path, default=Path("detected"), help="folder to write to")
    parser.add_argument("--camera", default="front", choices=CAMERAS, help="which one took them")
    parser.add_argument(
        "--fov", type=float, default=70.0, help="its horizontal field of view [deg]"
    )
    parser.add_argument("--only", nargs="+", metavar="NETWORK", help="just these, by file name")
    parser.add_argument(
        "--whole",
        action="store_true",
        help="only look at whole pictures, not also closer along the horizon as for distant props",
    )
    parser.add_argument("--device", default="auto", choices=detector.DEVICES)
    parser.add_argument("--networks", type=Path, default=share / "config" / "models.yaml")
    parser.add_argument("--model-dir", type=Path, default=workspace_path("weights"))
    parser.add_argument("--game", default=DEFAULT_GAME)
    return parser, parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    parser, args = parse_arguments(argv)
    if not (files := find_pictures(args.pictures)):
        parser.error("no pictures there")
    if args.out.resolve() in {file.resolve().parent for file in files}:
        parser.error(f"the copies in {args.out} would replace the pictures")
    if not (networks := open_networks(args)):
        parser.error("no networks to look with")

    game = load_game(args.game)
    labels = Schedule(networks, game).labels(args.camera)
    args.out.mkdir(parents=True, exist_ok=True)
    seen, totals, has_failed = {}, Counter(), False
    for file in files:
        image = cv2.imread(str(file))
        if image is None:
            print(f"{file}: not a picture", file=sys.stderr)
            has_failed = True
            continue
        view = level_view(args.camera, (image.shape[1], image.shape[0]), math.radians(args.fov))
        looks = looks_at(view, networks, args.whole)
        detections, _, errors = look.detect(view, image, looks, labels, game, None)
        for error in errors:
            print(f"{file}: a network failed: {error}", file=sys.stderr)
            has_failed = True
        name = file.name if file.name not in seen else str(file).replace("/", "_")
        cv2.imwrite(str(args.out / name), draw(image, detections))
        seen[name] = [as_json(d) for d in detections]
        found = Counter(d.label for d in detections)
        totals += found
        print(f"{file}: " + (", ".join(f"{n} {label}" for label, n in found.items()) or "nothing"))
    (args.out / "detections.json").write_text(json.dumps(seen, indent=1))
    print(f"In all: {dict(totals.most_common())}. See {args.out}/")
    return 1 if has_failed else 0


if __name__ == "__main__":
    sys.exit(main())
