"""Makes a synthetic twin of every labelled real picture: the same props in the same places from the
same view, as large and as much compressed.

    python twins.py sets/pool-day sets/pool-day-twins --pairs pairs.jpg
    python evaluate.py sets/pool-day sets/pool-day-twins

What synth.py makes is only worth training on if a network that finds little in real pictures finds
as little in their twins. The pictures need a view, as from_bag.py gives them. Props stand where
sessions.json says or, if it does not, where the labels of the whole session put them; poles where
their own labels do.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import dataset
import evaluate
import numpy as np
import pool
import props
import sources  # noqa: F401
import synth
from dataset import Frame, Label, Session
from props import Prop

from sub_description.game import Game
from sub_vision.detection import View


def there(frame: Frame, session: Session, game: Game, rng: np.random.Generator) -> list[Prop]:
    """The props that the picture's labels or its session's map tell of, in the views' frame."""
    objects = [name for name in session.props if name.startswith("object_")]
    make = {
        "gate": lambda facts: props.gate(
            game, facts.get("left_panel", next(iter(game.roles))), rng
        ),
        "torpedo_board": lambda facts: props.torpedo_board(
            game, facts.get("layout", game.layouts[0]), rng
        ),
        "octagon": lambda _: props.octagon(game, rng),
        "table": lambda _: props.table(game, rng, objects=not objects),
        "path": lambda _: props.path(game, rng),
    }
    placed = []
    for name, (x, y, z, yaw) in session.props.items():
        kind, _, number = name.rpartition("_")
        what, _, role = kind.partition("_")
        if name in make or kind in make:
            one = make[name if name in make else kind](session.facts.get(name, {}))
        elif what == "picture":  # by hand, where only one of the octagon's is known
            one = props.hung_picture(game, name.removeprefix("picture_"))
        elif what == "bin":  # its place is its rim's, turned as the pipeline is
            it = [c for c in game.crates if game.role_of[c.art] == role][int(number) - 1]
            middle = -np.array([*it.at, it.rim])
            one = props.crate(game, it, rng, rng.uniform(0.88, 1.0), True).at(*middle, 0.0)
        elif what == "object":
            art = game.roles[role].objects[int(number) - 1]
            size = game.props["table"]["objects"][game.props["table"]["object_shapes"][art]]
            one = props.table_object(game, art).at(0.0, 0.0, -size["height"], 0.0)
        else:  # it is on one of the others
            continue
        placed.append(one.at(x, y, z, yaw))
    slalom = game.props["slalom"]
    for label in frame.labels:
        if label.label in ("red_pole", "white_pole") and label.range is not None:
            top, bottom = _ends(label, frame.view, slalom["pole_height"])
            foot = np.array([*bottom[:2], -game.pool_depth])
            placed.append(props.pole(label.label, top, bottom, slalom["pole_diameter"] / 2, foot))
    return placed


def _ends(pole: Label, view: View, height: float) -> np.ndarray:
    """At the label's range. A pole that the picture cuts goes on beyond it."""
    whole = pole.keypoints is not None and pole.keypoints[:, 2].all()
    x0, y0, x1, y1 = pole.box
    ends = pole.keypoints[:, :2] if whole else np.array([(x0 + x1, 2 * y0), (x0 + x1, 2 * y1)]) / 2
    rays = np.c_[cv2.undistortPoints(ends[:, None], view.matrix, view.distortion)[:, 0], np.ones(2)]
    far = pole.range / np.linalg.norm(rays.mean(axis=0))
    points = far * rays @ view.rotation.T + view.position
    if whole:
        return points
    along = (points[0] - points[1]) / np.linalg.norm(points[0] - points[1])
    return points.mean(axis=0) + np.array([[0.75], [-0.75]]) * height * along


def twin(
    frame: Frame, session: Session, game: Game, style: str, rng: np.random.Generator
) -> tuple[np.ndarray, list[Label]]:
    """The picture, so many times larger that it is as wide as the networks' input, and its labels
    in the real one's pixels."""
    placed = there(frame, session, game, rng)
    # In a pool that has room for them and the camera, with its walls a few metres away
    middles = [t.outline[:, :2].mean(axis=0) for prop in placed for t in prop.things]
    inside = np.array([frame.view.position[:2], *middles])
    low, high = inside.min(axis=0), inside.max(axis=0)
    before, behind = rng.uniform((3.0, 5.0), (8.0, 10.0)), rng.uniform((2.5, 5.0), (7.0, 10.0))
    size = *(high - low + before + behind).tolist(), game.pool_depth
    shift = *(before - low).tolist(), 0.0
    placed = [prop.at(*shift, 0.0) for prop in placed]
    position = np.add(frame.view.position, shift)
    position[2] = np.clip(position[2], 0.15 - size[2], -0.05)
    larger = int(np.ceil(synth.LONG_SIDE / max(frame.size)))
    view = replace(
        frame.view,
        position=position,
        matrix=frame.view.matrix * [[larger], [larger], [1.0]],
        distortion=np.zeros(5),
        size=tuple(larger * n for n in frame.size),
    )
    like, _ = synth.world(rng, game)
    look = like.water, like.sun, like.direct, like.contrast, like.white, like.gloss, like.glow
    made = pool.World(size, placed, *look, pale=like.pale).build(rng)
    canvas = made.see(view)  # another vehicle's shadow would be another one, and none is seen
    image = synth.camera(rng, style, rng, made.reddest(position[2])).develop(canvas.light)
    labels = []
    for label in synth.label(made, canvas, image):
        points = None if label.keypoints is None else label.keypoints / (larger, larger, 1.0)
        labels.append(replace(label, box=label.box / larger, keypoints=points))
    return image, labels


def side_by_side(pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Real and twin, real and twin."""
    rows = [
        np.hstack([cv2.resize(p, (480, 480 * p.shape[0] // p.shape[1])) for p in pair])
        for pair in pairs
    ]
    height, width = max(r.shape[0] for r in rows) + 4, rows[0].shape[1] + 6
    cells = np.zeros((len(rows) + len(rows) % 2, height, width, 3), np.uint8)
    for cell, row in zip(cells, rows, strict=False):
        cell[: row.shape[0], : row.shape[1]] = row
    return np.vstack([np.hstack(cells[i : i + 2]) for i in range(0, len(cells), 2)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("real", type=Path)
    add("out", type=Path)
    add("--style", choices=sorted(pool.STYLES), default="cold", help="of the front camera")
    add("--seed", type=int, default=0)
    add("--quality", type=int, default=75, help="of the JPEG compression")
    add("--pairs", type=Path, help="picture of both side by side")
    args = parser.parse_args(argv)

    cv2.setNumThreads(1)  # more only wait for each other
    game = Game.from_file(props.GAME)
    frames, sessions = dataset.read(args.real)
    for name, session in sessions.items():
        if not session.props:
            seen = [f for f in frames if f.session == name and f.view]
            sessions[name] = replace(session, props=evaluate.reference(seen, game))
    lines, pairs = [], []
    for n, frame in enumerate(frames):
        if frame.view is None:
            continue
        frame = evaluate.measured(frame)
        rng = np.random.default_rng((args.seed, n))
        style = args.style if frame.camera == "front" else "blue"
        image, labels = twin(frame, sessions[frame.session], game, style, rng)
        image = cv2.resize(image, frame.size, interpolation=cv2.INTER_AREA)
        encoded = cv2.imencode(".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, args.quality))[1]
        made = replace(frame, image=str(Path(frame.image).with_suffix(".jpg")), labels=labels)
        lines.append(dataset.write(args.out, made, encoded.tobytes()))
        if args.pairs:
            real = cv2.imread(str(args.real / frame.image))
            pairs.append((real, cv2.imdecode(encoded, cv2.IMREAD_COLOR)))
    if not lines:
        parser.error(f"no picture in {args.real} has a view")
    dataset.save(args.out, lines, {f.session: sessions[f.session] for f in frames if f.view})
    if args.pairs:
        cv2.imwrite(str(args.pairs), side_by_side(pairs))
    print(f"{len(lines)} twins in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
