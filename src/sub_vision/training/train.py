# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "ultralytics==8.4.254", "torch", "torchvision", "numpy", "pyyaml", "opencv-python-headless",
# ]
# [tool.uv]
# override-dependencies = ["opencv-python; python_version < '3'"]  # needs a screen's libraries
# # PyPI's PyTorch for Windows does without a GPU
# [tool.uv.sources]
# torch = { index = "pytorch", marker = "sys_platform == 'win32'" }
# torchvision = { index = "pytorch", marker = "sys_platform == 'win32'" }
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu132"
# explicit = true
# ///
"""Trains the one network for both cameras and everything in detection.py, on a computer with a GPU:

    uv run train.py --synthetic sets/synthetic --real sets/april sets/may --hold-out "may/*"

First on the synthetic pictures with a few real ones in between, then for a short while on as many
real ones as synthetic, at a tenth of the rate. A session is learnt from or tested on, never both:
neighbouring frames of a video are the same picture. Started again after it was stopped, it goes on
where it was; with other pictures it wants another --name. The result is runs/<name>/best.pt, which
says what it was made of; export.py makes the vehicle's files from it.

Ultralytics is AGPL-3.0, and says that this covers what is trained with it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from fnmatch import fnmatch
from pathlib import Path

import cv2
import dataset
import numpy as np
import yaml
from sources import SOURCE

MOST_OFTEN = 20  # times that a real picture is shown in an epoch, or it is learnt by heart
# Ultralytics' settings
COMMON = {
    "imgsz": dataset.INPUT[0],
    "batch": 16,
    "pose": 24.0,  # corners matter more than boxes here
    "rle": 1.0,
    # A mirrored compass or SOS does not exist, and a gate's left is not its right
    "fliplr": 0.0,
    "flipud": 0.0,
    "degrees": 8.0,
    "hsv_h": 0.01,  # colours tell a red pole from a white one, as far as the water leaves any
    "mixup": 0.0,
    "optimizer": "MuSGD",  # on auto, lr0 is ignored
    "close_mosaic": 20,
}
# And see `mixed`
STAGES = {
    "stage1": {
        "share": 0.18,
        "thin": False,
        "epochs": 150,
        "lr0": 0.01,
        "scale": 0.6,
        "mosaic": 0.7,
    },
    "stage2": {
        "share": 0.50,
        "thin": True,
        "epochs": 25,
        "lr0": 0.001,
        "scale": 0.4,
        "mosaic": 0.0,
        "warmup_epochs": 1.0,
        "warmup_bias_lr": 0.0,  # 0.1 is for networks that know nothing yet
    },
}


def pictures(root: Path) -> dict[str, list[Path]]:
    """By session."""
    found: dict[str, list[Path]] = {}
    for file in dataset.pictures(root):
        found.setdefault(file.parent.name, []).append(file.resolve())
    if not found:
        raise SystemExit(f"no labelled pictures in {root}")
    return found


def prepare(synthetic: list[Path], real: list[Path]) -> None:
    """Sees to labels that would teach nothing, or the wrong thing, without a word."""
    now = dataset.geometry()
    for root in synthetic:
        dataset.check_names(root)
        about = yaml.safe_load(file.read_text()) if (file := root / "data.yaml").is_file() else {}
        if about.get("geometry", now) != now:
            print(f"WARNING: {root} was drawn before the game file was changed: draw it again")
    for root in real:
        if changed := dataset.complete(root):
            print(f"{root}: made {changed} files of labels fit to learn from")


def split(sets: list[Path], held_out: list[str]) -> tuple[list[Path], list[Path], list[str]]:
    """What to learn from, what to test on, and the sessions of that. Those held out are named, or
    patterns with a *, as <session> or <set>/<session>."""
    learn, test, sessions = [], [], []
    for root in sets:
        for session, files in pictures(root).items():
            name = f"{root.name}/{session}"
            if any(fnmatch(session, p) or fnmatch(name, p) for p in held_out):
                test += files
                sessions.append(name)
            else:
                learn += files
    return learn, test, sessions


@dataclass
class Shares:
    synthetic: list[Path]
    real: list[Path]
    tests: list[Path]
    sessions: list[str]  # the tests'
    in_water: bool  # some of the tests are real


def share_out(synthetic: list[Path], real: list[Path], held_out: list[str]) -> Shares:
    """The pictures to learn from and those to test on. If none are held out, every tenth synthetic
    session is, of two one: which of the real ones can be spared, if any, only people know."""
    drawn, tests, sessions = split(synthetic, held_out)
    taken, real_tests, real_sessions = split(real, held_out)
    if held_out and not tests + real_tests:
        raise SystemExit(f"no session is called {' or '.join(held_out)}")
    if not tests + real_tests:
        some = drawn or taken
        folders = sorted({file.parent for file in some})
        kept = set(folders[:: max(2, min(10, len(folders)))])
        held = [file for file in some if file.parent in kept]
        learn = [file for file in some if file.parent not in kept]
        names = [f"{folder.parent.parent.name}/{folder.name}" for folder in sorted(kept)]
        if drawn:
            drawn, tests, sessions = learn, held, names
        else:
            taken, real_tests, real_sessions = learn, held, names
    if not drawn + taken:
        raise SystemExit("every session is held out, or there is only one: nothing to learn from")
    if not real_tests:
        print("WARNING: tested on no real session: how good it is in water stays unknown")
    return Shares(drawn, taken, tests + real_tests, sessions + real_sessions, bool(real_tests))


def as_seen(files: list[Path], into: Path) -> list[Path]:
    """The pictures as the vehicle's network sees them. Ultralytics makes the longer side of each as
    long as the input's, but sub_vision fits the whole picture in: what is in the down camera's,
    which are squarer than the input, would be learnt 1.4 times too large. So of those there are
    copies in ``into`` with grey on both sides."""
    seen, across = [], dataset.INPUT[0] / dataset.INPUT[1]
    for file in files:
        # An eighth of a picture has its shape
        width, height = dataset.size_of(file, cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if width > 0.98 * across * height:
            seen.append(file)
            continue
        root, _, name = file.as_posix().rpartition("/images/")
        labels = Path(root, "labels", name).with_suffix(".txt")
        copy = into / Path(root).name / "images" / f"{name}.jpg"
        its_labels = into / Path(root).name / "labels" / f"{name}.txt"
        changed = max(file.stat().st_mtime, labels.stat().st_mtime)
        if not (its_labels.is_file() and its_labels.stat().st_mtime > changed):
            image, found = _widened(cv2.imread(str(file)), labels.read_text(), across)
            for folder in (copy.parent, its_labels.parent):
                folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(copy), image, (cv2.IMWRITE_JPEG_QUALITY, 95))
            its_labels.write_text(found)
        seen.append(copy)
    return seen


def _widened(image: np.ndarray, labels: str, across: float) -> tuple[np.ndarray, str]:
    """So many times as wide as high, with as much of sub_vision's grey on the left and right, and
    its labels."""
    height, width = image.shape[:2]
    missing = max(0, round(across * height) - width)
    left, grey = missing // 2, (114, 114, 114)
    wide = cv2.copyMakeBorder(image, 0, 0, left, missing - left, cv2.BORDER_CONSTANT, value=grey)
    moved = []
    for label in dataset.parse(labels, (width, height)):
        points = label.keypoints
        points = None if points is None else points + np.array([left, 0.0, 0.0])
        moved.append(replace(label, box=label.box + np.array([left, 0, left, 0]), keypoints=points))
    return wide, dataset.text(moved, wide.shape[1::-1])


def mixed(synthetic: list[Path], real: list[Path], share: float, thin: bool) -> list[Path]:
    """Real ones again and again until they are ``share`` of all, but none too often: then ``thin``
    leaves synthetic ones out, or the share is less. If the synthetic ones are too few it is those
    that come again."""
    if not synthetic or not real:
        return synthetic + real
    ratio = share / (1.0 - share)
    again = max(len(real), min(round(ratio * len(synthetic)), MOST_OFTEN * len(real)))
    fitting = round(again / ratio)
    others = _spread(synthetic, fitting if thin else max(fitting, len(synthetic)))
    return others + _spread(real, again)


def _spread(files: list[Path], count: int) -> list[Path]:
    return [files[i * len(files) // count] for i in range(count)]


def origin(sets: list[Path], held_out: list[str]) -> dict[str, str]:
    """What a model should say about itself, years later."""
    describe = ["git", "describe", "--always", "--dirty", "--exclude", "*"]
    said = subprocess.run(describe, cwd=SOURCE, capture_output=True, text=True, check=False)
    return {
        "datasets": json.dumps({root.name: dataset.digest(root) for root in sets}),
        "held_out": json.dumps(held_out),
        "commit": said.stdout.strip() or "unknown",
        "geometry": dataset.geometry(),
    }


def same_as_before(run: Path, about: dict[str, str]) -> None:
    """A run goes on with what it began with. Else a network of last week's pictures would come out
    at once, and say that it had learnt from today's."""
    file = run / "about.json"
    if any(run.glob("*/weights/last.pt")) and file.is_file():
        before = json.loads(file.read_text())
        for key in ("datasets", "held_out"):
            if before[key] != about[key]:
                raise SystemExit(
                    f"{run} began with other pictures ({key}: {before[key]}, now {about[key]}). "
                    "Choose another --name, or delete it."
                )
    file.write_text(json.dumps(about, indent=1))


def is_finished(checkpoint: dict) -> bool:
    """Ultralytics drops what training needs from the last one. Resumed, that would silently begin
    a new training, with its own settings."""
    return checkpoint.get("optimizer") is None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--synthetic", type=Path, nargs="*", default=[], metavar="SET")
    add("--real", type=Path, nargs="*", default=[], metavar="SET")
    add("--hold-out", nargs="+", default=[], metavar="SESSION", help="to test on: [<set>/]<name>")
    add("--model", type=Path, default=Path("yolo26s-pose.pt"), help="to start from")
    add("--name", default="everything", help="of the run")
    add("--runs", type=Path, default=Path("runs"))
    add("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    add("--set", nargs="+", default=[], metavar="KEY=VALUE", help="Ultralytics' settings: batch=32")
    args = parser.parse_args(argv)
    if not args.synthetic + args.real:
        parser.error("nothing to learn from")
    try:
        prepare(args.synthetic, args.real)
    except ValueError as error:
        raise SystemExit(error) from None
    shares = share_out(args.synthetic, args.real, args.hold_out)
    about = origin(args.synthetic + args.real, shares.sessions)
    run = (args.runs / args.name).resolve()
    run.mkdir(parents=True, exist_ok=True)
    same_as_before(run, about)
    print(f"To learn from: {len(shares.synthetic)} synthetic and {len(shares.real)} real pictures")
    print(f"To test on: {len(shares.tests)} of {', '.join(shares.sessions)}")
    print(f"Those squarer than the vehicle's input get copies with grey sides in {run / 'fitted'}")
    synthetic, real, tests = (
        as_seen(files, run / "fitted") for files in (shares.synthetic, shares.real, shares.tests)
    )

    # Before Ultralytics is loaded: its settings go into the run's folder, and it reports to nobody
    os.environ["YOLO_CONFIG_DIR"] = str(run / "ultralytics")
    import torch
    from ultralytics import YOLO, settings

    settings.update({"sync": False, "runs_dir": str(run)})
    pairs = [pair.partition("=") for pair in args.set]
    chosen = {key: yaml.safe_load(value) for key, _, value in pairs}
    if "device" not in chosen and not torch.cuda.is_available():
        raise SystemExit(
            "PyTorch finds no NVIDIA GPU here, and without a GPU this takes weeks. For a Mac's: "
            "--set device=mps. To train on the processor all the same: --set device=cpu"
        )

    # Which epoch did best on synthetic pictures says nothing of real ones: then it is the last
    result = Path("weights", "best.pt" if shares.in_water else "last.pt")
    # One of Ultralytics' own is fetched to where it is looked for
    weights = args.model if args.model.is_file() else args.runs.resolve() / args.model
    for stage in args.stages:
        folder, done = run / stage, run / stage / "done"
        if done.is_file():
            weights = folder / result
            print(f"{stage} is done: {weights}")
            continue
        given = dict(STAGES[stage])
        learn = mixed(synthetic, real, given.pop("share"), given.pop("thin"))
        lists = {"train": learn, "val": tests}
        for name, files in lists.items():
            (run / f"{stage}-{name}.txt").write_text("".join(f"{file}\n" for file in files))
        data = run / f"{stage}.yaml"
        dataset.describe(data, run / f"{stage}-train.txt", run / f"{stage}-val.txt")
        last = folder / "weights" / "last.pt"
        if last.is_file():
            if not is_finished(torch.load(last, map_location="cpu", weights_only=False)):
                YOLO(last).train(resume=True, **chosen)
        else:
            place = {"data": str(data), "project": str(run), "name": stage, "exist_ok": True}
            YOLO(weights).train(**{**COMMON, **given, **chosen, **place})
        weights = folder / result
        done.touch()

    best = run / "best.pt"
    shutil.copy(weights, best)
    checkpoint = torch.load(best, map_location="cpu", weights_only=False)
    checkpoint["thalassic"] = about
    torch.save(checkpoint, best)
    print(f"{best}, trained on {about}")
    print(f"Next: uv run export.py {best} --pictures {(args.real + args.synthetic)[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
