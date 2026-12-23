"""Labelled pictures, as synth.py, from_sim.py and people make them and train.py and evaluate.py
read them:

    <set>/images/<session>/<frame>.jpg   a session is a visit to a pool, or a made-up one
    <set>/labels/<session>/<frame>.txt   Ultralytics' pose labels: what a network learns
    <set>/frames.jsonl                   the same exactly, with the view and how far things are
    <set>/sessions.json                  where our course's props are in each session, for drives

The first two are enough: whatever tool labels pictures that way will do. A picture without a file
of labels does not count; one with an empty file shows nothing. A label is a line with the number of
its class, the box's middle and size, and x, y and visibility of every keypoint, or of none, all in
fractions of the picture. data.yaml, which from_bag.py and synth.py write, has the classes and the
keypoints in their order, as most tools can read it. Pixels are counted from the image's upper left
corner, not from the middle of the first pixel.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import sources
import yaml

from sub_vision.detection import KEYPOINTS, LABELS, View

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
KEYPOINT_COUNT = max(len(names) for names in KEYPOINTS.values())
INPUT = 960, 544  # [px] what the network looks at: sub_vision fits every picture into it
# A network's boxes get no thinner than this, of the image's longer side: a pole is two pixels wide
THINNEST = 16 / 960
Pose = tuple[float, float, float, float]  # x, y, z [m] and yaw [rad]
# What frames.jsonl has of a view besides its camera, stamp and size: digits after the point
VIEW = {"rotation": 6, "position": 4, "matrix": 3, "distortion": 6}


@dataclass(frozen=True)
class Label:
    """``keypoints`` are rows of x, y and 2 or, where the point is hidden, out of the picture or has
    no meaning, 0: a network learns to score those marked 1 as if they were seen. ``range`` [m] and
    ``angle``, how far off straight on it is seen [deg], are None if nobody knows; ``on`` is the
    kind of prop it is on."""

    label: str
    box: np.ndarray
    keypoints: np.ndarray | None = None
    range: float | None = None
    angle: float | None = None
    on: str = ""


@dataclass(frozen=True)
class Frame:
    """``image`` is relative to the set. ``labels`` is None if the picture still has to be labelled,
    and ``view`` if nobody knows where the camera was."""

    image: str
    session: str
    camera: str
    size: tuple[int, int]
    labels: list[Label] | None
    view: View | None = None
    stamp: float = 0.0


@dataclass(frozen=True)
class Session:
    """Where the props are, by the names that missions use: x, y, z and yaw in the frame of the
    views, and ``facts``, what they show: the role on each of the gate's panels, the board's layout.
    ``others`` are the same props of the courses beside ours, and ``floor`` is the pool's z, if not
    the game's."""

    props: Mapping[str, Pose] = field(default_factory=dict)
    facts: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    others: Mapping[str, Sequence[Pose]] = field(default_factory=dict)
    floor: float | None = None


def text(labels: Iterable[Label], size: tuple[int, int]) -> str:
    """The labels as Ultralytics reads them: a line each with the class, the box's middle and size
    and every keypoint, in fractions of the image."""
    lines = []
    scale = np.array(size, dtype=float)
    least = THINNEST * max(size) / scale
    for label in labels:
        low, high = label.box[:2] / scale, label.box[2:] / scale
        middle, extent = (low + high) / 2.0, np.maximum(high - low, least)
        keypoints = np.zeros((KEYPOINT_COUNT, 3))
        if label.keypoints is not None:
            seen = label.keypoints[:, 2] > 0
            rows = np.flatnonzero(seen)
            keypoints[rows, :2], keypoints[rows, 2] = label.keypoints[seen, :2] / scale, 2.0
        numbers = [*middle, *extent, *keypoints.ravel()]
        lines.append(" ".join([str(LABELS.index(label.label)), *(f"{n:.6g}" for n in numbers)]))
    return "\n".join(lines) + "\n" * bool(lines)


def parse(lines: str, size: tuple[int, int]) -> list[Label]:
    """Raises ValueError, naming the line, for what is no label of ours."""
    labels = []
    for number, line in enumerate(lines.splitlines(), 1):
        if not line.strip():
            continue
        try:
            name, values = _numbers(line)
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
        middle, extent = values[:2] * size, values[2:4] * size
        keypoints = None
        if KEYPOINTS[name] and len(values) > 4:
            keypoints = values[4:].reshape(-1, 3)[: len(KEYPOINTS[name])] * (*size, 1.0)
        labels.append(Label(name, np.r_[middle - extent / 2.0, middle + extent / 2.0], keypoints))
    return labels


def _numbers(line: str) -> tuple[str, np.ndarray]:
    index, *numbers = line.split()
    values = np.array(numbers, dtype=float)
    if not index.isdecimal() or int(index) >= len(LABELS):
        raise ValueError(f"there is no class {index} in detection.py")
    name = LABELS[int(index)]
    corners, rest = divmod(len(values) - 4, 3)
    if rest or corners < 0 or 0 < corners < len(KEYPOINTS[name]):
        wanted = f"4 for its box and 3 for each of {len(KEYPOINTS[name])} keypoints or more"
        raise ValueError(f"a {name} with {len(values)} numbers, not {wanted}")
    points = values[4:].reshape(-1, 3)
    values[4:] = np.where(points[:, 2:] > 0.0, points, 0.0).ravel()  # wherever a tool left them
    places = np.r_[values[:4], points[points[:, 2] > 0.0, :2].ravel()]
    if not (np.abs(places - 0.5) <= 0.51).all():  # nor is nan
        raise ValueError(f"a {name} that is not in fractions of the picture, or outside of it")
    return name, values


def to_json(frame: Frame) -> str:
    """Without labels where only their file has them."""
    line = {
        "image": frame.image,
        "session": frame.session,
        "camera": frame.camera,
        "size": frame.size,
        "stamp": round(frame.stamp, 4),
    }
    if frame.view is not None:
        for name, digits in VIEW.items():
            line[name] = np.round(getattr(frame.view, name), digits).tolist()
    if frame.labels is not None:
        line["labels"] = [_known(label) for label in frame.labels]
    return json.dumps(line)


def _known(label: Label) -> dict:
    line = {"label": label.label, "box": np.round(label.box, 2).tolist()}
    if label.keypoints is not None:
        line["keypoints"] = np.round(label.keypoints, 2).tolist()
    for name in ("range", "angle"):
        if (value := getattr(label, name)) is not None:
            line[name] = round(value, 3)
    return line | ({"on": label.on} if label.on else {})


def _from_json(line: str, root: Path) -> Frame:
    data = json.loads(line)
    image, camera, size, stamp = data["image"], data["camera"], tuple(data["size"]), data["stamp"]
    view, labels = None, None
    if "rotation" in data:
        arrays = (np.array(data[name], dtype=float) for name in VIEW)
        view = View(camera, stamp, *arrays, size)
    if "labels" in data:
        labels = []
        for known in data["labels"]:
            arrays = {k: np.array(known[k], float) for k in ("box", "keypoints") if k in known}
            labels.append(Label(**(known | arrays)))
    elif (root / label_file(image)).is_file():
        labels = _labels_of(root, image, size)
    return Frame(image, data["session"], camera, size, labels, view, stamp)


def write(root: Path, frame: Frame, encoded: bytes) -> str:
    """The picture, already compressed, and its labels. Returns the line for frames.jsonl."""
    files = {frame.image: encoded}
    if frame.labels is not None:
        files[label_file(frame.image)] = text(frame.labels, frame.size).encode()
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    return to_json(frame)


def label_file(image: str) -> str:
    """Where Ultralytics looks for a picture's labels."""
    return str(Path(image.replace("images/", "labels/", 1)).with_suffix(".txt"))


def save(root: Path, lines: Iterable[str], sessions: Mapping[str, Session]) -> None:
    """Adds to what the set has, in place of the same sessions."""
    index, places = root / "frames.jsonl", root / "sessions.json"
    kept = index.read_text().splitlines() if index.is_file() else []
    kept = [line for line in kept if json.loads(line)["session"] not in sessions]
    before = json.loads(places.read_text()) if places.is_file() else {}
    index.write_text("".join(f"{line}\n" for line in [*kept, *lines]))
    now = {name: asdict(session) for name, session in sessions.items()}
    places.write_text(json.dumps(before | now, indent=1))


def read(
    root: Path, camera: str = "front", unlabelled: bool = False
) -> tuple[list[Frame], dict[str, Session]]:
    """Every labelled picture, or those that are not as well. ``camera`` took them, where the set
    does not say."""
    root, frames, sessions = Path(root), [], {}
    if (root / "frames.jsonl").is_file():
        frames = [_from_json(line, root) for line in (root / "frames.jsonl").open()]
        # People throw some away when they choose what to label
        frames = [frame for frame in frames if (root / frame.image).is_file()]
        known = json.loads((root / "sessions.json").read_text())
        sessions = {name: Session(**session) for name, session in known.items()}
    # A diver's video may have joined the vehicle's recordings
    names = {frame.image for frame in frames}
    for file in pictures(root):
        if (name := file.relative_to(root).as_posix()) not in names:
            size = size_of(file)
            found = _labels_of(root, name, size)
            frames.append(Frame(name, file.parent.name, camera, size, found))
    labelled = [frame for frame in frames if frame.labels is not None]
    if not labelled:
        raise FileNotFoundError(
            f"no labelled pictures in {root}: one counts once its labels are in {root}/labels"
        )
    return frames if unlabelled else labelled, sessions


def pictures(root: Path) -> list[Path]:
    """Those that have a file of labels, if only an empty one."""
    found = sorted(p for p in (root / "images").rglob("*") if p.suffix.lower() in SUFFIXES)
    return [p for p in found if (root / label_file(p.relative_to(root).as_posix())).is_file()]


def _labels_of(root: Path, image: str, size: tuple[int, int]) -> list[Label]:
    file = root / label_file(image)
    try:
        return parse(file.read_text(), size)
    except ValueError as error:
        raise ValueError(f"{file}, {error}") from None


def complete(root: Path) -> int:
    """Makes the labels that people or other tools wrote fit to learn from, and returns how many
    files that changed: Ultralytics leaves out a whole picture if one of its labels has no
    keypoints or a hidden one somewhere outside, and a pole's box as thin as the pole is lost.
    Raises ValueError, naming the file, for what is no label of ours."""
    check_names(root)
    changed = 0
    for picture in pictures(root):
        # An eighth of it tells its shape, which is all that matters here
        shape = size_of(picture, cv2.IMREAD_REDUCED_GRAYSCALE_8)
        name = picture.relative_to(root).as_posix()
        file, fit = root / label_file(name), text(_labels_of(root, name, shape), shape)
        before, after = (
            [np.array(row.split(), dtype=float) for row in rows.splitlines() if row.strip()]
            for rows in (file.read_text(), fit)
        )
        if any(
            len(a) != len(b) or np.abs(a - b).max() > 1e-3
            for a, b in zip(before, after, strict=True)
        ):
            file.write_text(fit)
            changed += 1
    return changed


def size_of(picture: Path, how: int = cv2.IMREAD_COLOR) -> tuple[int, int]:
    if (image := cv2.imread(str(picture), how)) is None:
        raise ValueError(f"{picture} is not a picture")
    return image.shape[1::-1]


def check_names(root: Path) -> None:
    """Labels are numbers: a tool that counts the classes in another order mixes them all up."""
    if not (file := root / "data.yaml").is_file():
        return
    names = yaml.safe_load(file.read_text()).get("names") or {}
    names = names if isinstance(names, dict) else dict(enumerate(names))
    for i, label in enumerate(LABELS):
        if (other := names.get(i)) != label:
            raise ValueError(f"{file}: class {i} is {other}, but in detection.py it is {label}")


def describe(file: Path, train: Path | str, val: Path | str, drawn: bool = False) -> None:
    """What Ultralytics wants to know of a set, train and val being folders of pictures or lists of
    them. Of one that was ``drawn``, also from which geometry."""
    padded = {
        i: [*KEYPOINTS[n], *(["unused"] * (KEYPOINT_COUNT - len(KEYPOINTS[n])))]
        for i, n in enumerate(LABELS)
    }
    data = {
        "train": str(train),
        "val": str(val),
        "names": dict(enumerate(LABELS)),
        "kpt_shape": [KEYPOINT_COUNT, 3],
        "kpt_names": padded,
        # As near as this, of a prop's size, is right. By default 1/12: tens of pixels
        "kpt_oks_sigmas": [0.025] * KEYPOINT_COUNT,
        **({"geometry": geometry()} if drawn else {}),
    }
    file.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))


def geometry() -> str:
    """Tells one state of what says where the props' corners are, and which is which, from
    another."""
    about: list = [KEYPOINTS]
    for file in sorted((sources.SOURCE / "sub_description/games").glob("*.yaml")):
        game = yaml.safe_load(file.read_text())
        about.append({key: game.get(key) for key in ("roles", "props", "art", "pool")})
    return hashlib.sha256(json.dumps(about).encode()).hexdigest()[:16]


def digest(root: Path) -> str:
    """What the set holds, for a model to say what it was trained on: its pictures with their
    labels, and nothing else that is there, such as what Ultralytics notes beside them."""
    found = hashlib.sha256()
    for picture in pictures(Path(root)):
        name = picture.relative_to(root).as_posix()
        for file in (picture, Path(root) / label_file(name)):
            found.update(file.relative_to(root).as_posix().encode())
            found.update(hashlib.sha256(file.read_bytes()).digest())
    return found.hexdigest()[:16]
