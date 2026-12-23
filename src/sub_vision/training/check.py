"""Looks over the labels of a set before anything learns from them:

    python check.py sets/march --sheet look.jpg --flat flat.jpg

In a set without any labels yet it writes data.yaml, with the classes and corners in their order,
for the tool to label with. Then it says how many there are of each thing by camera and range, makes
them fit to learn from (dataset.py), and names those whose corners cannot be right. What only a
person can tell is in the two pictures: look.jpg has the labels drawn in, with a ring around the
first corner; flat.jpg shows everything that has four corners as those say that it is meant to be
looked at. What lies on its side there, or stands on its head, has its corners in the wrong order.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import dataset
import evaluate
import numpy as np
import props
import sources  # noqa: F401
import synth
from dataset import Frame, Label
from props import SYMMETRY

from sub_description.game import Game
from sub_vision.detection import CORNERS, KEYPOINTS, LABELS
from sub_vision.prints import flatten

SIDE = 128  # [px] of a thing laid flat
ACROSS = 12  # of them
WIDEST = 9600  # [px] of the sheet
ROLES = Game.from_file(props.GAME).roles.values()
STAND = {"gate", "torpedo_board", *(image for role in ROLES for image in role.images)}


def wrong_with(label: Label, camera: str) -> str:
    """What cannot be right about its corners, or nothing."""
    points = label.keypoints
    if points is None:
        return ""
    if label.label.endswith("pole"):
        whole = points[:, 2].all()
        return "its top is below its bottom" if whole and points[0, 1] >= points[1, 1] else ""
    seen = points[points[:, 2] > 0, :2]
    if len(seen) > 2 and (
        (seen.min(axis=0) > label.box[2:]).any() or (seen.max(axis=0) < label.box[:2]).any()
    ):
        return "its corners are not where its box is"
    # The gate has three times four
    firsts, fours = KEYPOINTS[label.label][:: len(CORNERS)], np.split(points, len(points) // 4)
    for name, four in zip(firsts, fours, strict=True):
        if not four[:, 2].all():
            continue
        of = name.removesuffix(CORNERS[0]).replace("_", " ")
        # Edge on, what a pixel decides says nothing
        x, y = (four[:, :2] / np.ptp(four[:, :2], axis=0).max()).T
        if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() < -0.05:
            return f"its {of}corners do not go round clockwise"
        # A picture that lies may be turned any way
        least = 0.3 if camera == "front" and label.label in STAND else -0.02
        higher = y[2:].mean() - y[:2].mean()
        if (label.label in STAND or label.label in SYMMETRY) and higher < least:
            return f"its upper {of}corners are not above the lower ones"
    if label.label == "gate" and points[[4, 8], 2].all() and points[4, 0] >= points[8, 0]:
        return "its left panel is right of the right one"
    return ""


def fours(frame: Frame, image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The pictures and boards of which all corners are seen, and the gate's panels, laid flat."""
    found = []
    for label in frame.labels:
        if label.keypoints is None or label.label in SYMMETRY or label.label.endswith("pole"):
            continue
        fours = np.split(label.keypoints, len(label.keypoints) // 4)
        for four in fours[1:] if label.label == "gate" else fours:
            if four[:, 2].all():
                found.append((label.label, flatten(image, four[:, :2], SIDE)))
    return found


def grid(cells: list[tuple[str, np.ndarray]]) -> np.ndarray:
    rows = -(-len(cells) // ACROSS)
    out = np.zeros((rows * (SIDE + 16), ACROSS * (SIDE + 4), 3), np.uint8)
    for i, (name, cell) in enumerate(sorted(cells, key=lambda c: LABELS.index(c[0]))):
        x, y = i % ACROSS * (SIDE + 4), i // ACROSS * (SIDE + 16)
        out[y : y + SIDE, x : x + SIDE] = cell
        cv2.putText(out, name, (x + 2, y + SIDE + 12), 0, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("set", type=Path)
    add("--sheet", type=Path, help="picture of all of them with their labels")
    add("--flat", type=Path, help="picture of everything with four corners, laid flat")
    add("--camera", choices=("front", "down"), default="front", help="of pictures that do not say")
    args = parser.parse_args(argv)

    if not (args.set / "images").is_dir():
        raise SystemExit(f"{args.set} has no folder images, with one for each session in it")
    if not (about := args.set / "data.yaml").is_file():
        dataset.describe(about, *[(args.set / "images").resolve()] * 2)
        print(f"{about} has the classes and corners to label, in their order")
    try:
        if changed := dataset.complete(args.set):
            print(f"Made {changed} files of labels fit to learn from")
        frames, _ = dataset.read(args.set, args.camera)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(error) from None
    counts, wrong, drawn, flat = Counter(), 0, [], []
    wide = min(synth.LONG_SIDE, WIDEST / max(1.0, len(frames) ** 0.5))
    for frame in map(evaluate.measured, frames):
        where = "" if frame.camera == "front" else f", {frame.camera}"
        for number, label in enumerate(frame.labels, 1):
            counts[label.label + where, evaluate._bin(label.range)] += 1
            if what := wrong_with(label, frame.camera):
                print(f"{dataset.label_file(frame.image)}, line {number}: a {label.label}, {what}")
                wrong += 1
        if args.sheet or args.flat:
            image = cv2.imread(str(args.set / frame.image))
            flat += fours(frame, image)
            scale = wide / max(frame.size)
            labels = [
                Label(
                    x.label,
                    scale * x.box,
                    None if x.keypoints is None else x.keypoints * (scale, scale, 1.0),
                    x.range,
                )
                for x in frame.labels
            ]
            smaller = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            drawn.append((smaller, Frame(frame.image, frame.session, frame.camera, (0, 0), labels)))

    bins = sorted({i for _, i in counts})
    names = sorted({name for name, _ in counts}, key=lambda n: (LABELS.index(n.split(",")[0]), n))
    rows = ((n, [str(counts[n, i] or "-") for i in bins]) for n in names)
    evaluate.table("labels, by range", [evaluate._span(i) for i in bins], rows)
    empty = sum(not frame.labels for frame in frames)
    print(f"\n{len(frames)} pictures of {len({f.session for f in frames})} sessions, {empty} empty")
    if missing := [label for label in LABELS if not any(n.split(",")[0] == label for n in names)]:
        print(f"Nothing is labelled as {', '.join(missing)}")
    if args.sheet:
        cv2.imwrite(str(args.sheet), synth.sheet(drawn))
    if args.flat and flat:
        cv2.imwrite(str(args.flat), grid(flat))
    print(f"{wrong} labels that cannot be right" if wrong else "No label is plainly wrong")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
