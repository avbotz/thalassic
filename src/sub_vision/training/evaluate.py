"""Whether networks are good enough for a mission, by running them as the vehicle does: through
sub_vision's own detector and, for drives with a known view, its Perception.

    python evaluate.py sets/march                                         # what models.yaml has
    python evaluate.py sets/march sets/drives --networks models.yaml next.yaml
    python evaluate.py sets/april --networks next.yaml --lowest 0.05 --believe next.yaml

Every set gets its own columns, and so does every list of networks: put real pictures first and
judge by them. The last one looks from which score on each label can be believed, and writes that
into the file. In the pixi environment, after a build. Tables:

- found: of the things labelled that a mission looks for in this camera's pictures, how many were,
  by label and range, and how far off their corners. A range that nobody knows is told from how
  large the thing looks, to a fifth or so
- wrong: finds in pictures without any labels, and those that match no label where there are some
- believe: from which score on at most one find in 20 is wrong, and how many things are found then
- drives, every network looking at every picture and one of them closer at a part of it: how far
  away a prop was when Perception was sure of it and right, what it was sure of that is not there,
  how far off it puts them, and whether it read the pictures right
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import cv2
import dataset
import numpy as np
import props
import sources
import yaml
from dataset import Frame, Label, Pose, Session
from synth import SIZES

from sub_description.game import Game
from sub_vision import crops, look
from sub_vision.detect import level_view
from sub_vision.detection import LABELS, Detection, View
from sub_vision.models import Config, Network
from sub_vision.perception import MAYBE_A_BIN, Perception
from sub_vision.schedule import Look, Schedule

RANGES = (1.5, 3.0, 5.0, 8.0, 12.0, math.inf)  # [m] ends of the bins
# Two boxes are of the same thing if they overlap by this much, each grown by so much of the image's
# longer side: a pole is as narrow as the error of its box
SAME, GROWN = 0.3, 8 / 960
DRIVE = 10  # pictures of a session with a view, or it is not one
# [m] from where a prop is, or it is another one; but as far as the estimate says that it may be
# off, such as that of an octagon by one of its pictures, up to so much
NEAR, NEAR_ENOUGH = 1.0, 2.5
GATE_WITHIN = 12.0  # [m] of where a drive starts: it may be longer than a mission's way to the gate
KEYPOINT_SCORE = 0.5
# Of the finds at a score to believe at most so many are wrong; but no less is believed than this,
# and it takes so many right ones to say anything
WRONG, LEAST, FEW = 0.05, 0.2, 10


@dataclass
class Candidate:
    """Some networks that would run on the vehicle together."""

    name: str
    networks: list[Network]

    @classmethod
    def load(
        cls, file: Path, models: Path, device: str, only: list[str], lowest: float | None
    ) -> Candidate:
        config, networks = Config.load(file), []
        for spec in config.networks:
            if only and Path(spec.file).stem not in only:
                continue
            if lowest is not None:
                classes = tuple(replace(c, threshold=lowest) for c in spec.classes)
                spec = replace(spec, classes=classes)
            try:
                networks.append(Network(spec, models, device, config.providers, complain))
            except FileNotFoundError as error:
                complain(f"{error}: skipped")
        if not networks:
            raise SystemExit(f"none of {file}'s networks is in {models}: pixi run fetch-weights")
        return cls("+".join(only) or file.stem, networks)

    def looks(self, view: View, closer: bool) -> list[Look]:
        """At a picture of who knows where: at all of it, and ``closer`` along the horizon."""
        looks = [Look(n) for n in self.networks if view.camera in n.spec.cameras]
        if closer:
            some = [each.network for each in looks if each.network.spec.spans]
            looks += [Look(n, part) for n in some for part in crops.sweep(view, n.input_size)]
        return looks


def detect(
    view: View, image: np.ndarray, looks: list[Look], schedule: Schedule, game: Game, floor=None
) -> tuple[list[Detection], frozenset[str]]:
    """As sub_vision's node does it."""
    labels = schedule.labels(view.camera)
    found, looked_for, errors = look.detect(view, image, 1, looks, labels, game, floor)
    if errors:
        raise errors[0]
    return found, looked_for


def complain(text: str) -> None:
    print(text, file=sys.stderr)


# Pictures


@dataclass
class Found:
    """What became of the labels of a set. What the down camera sees counts by itself: a fire in a
    bin is not one on the board."""

    of: Counter = field(default_factory=Counter)  # (label and camera, range) -> labelled
    found: Counter = field(default_factory=Counter)
    # By label: the best score at each thing, 0 if none, and its range; and those of wrong finds
    best: dict = field(default_factory=lambda: defaultdict(list))
    wrong: dict = field(default_factory=lambda: defaultdict(list))
    off: dict = field(default_factory=lambda: defaultdict(list))  # keypoints, of the thing's size
    mistaken: Counter = field(default_factory=Counter)  # (label, what it was taken for)
    empty: Counter = field(default_factory=Counter)  # finds in pictures without labels
    extra: Counter = field(default_factory=Counter)  # and that match none where there are some
    pictures: Counter = field(default_factory=Counter)  # with labels?
    looked_for: set = field(default_factory=set)

    def take(self, frame: Frame, detections: list[Detection], looked_for: frozenset[str]) -> None:
        if not looked_for:  # no network looks at this camera's
            return
        where = "" if frame.camera == "front" else f", {frame.camera}"
        self.looked_for |= {label + where for label in looked_for}
        self.pictures[bool(frame.labels)] += 1
        pairs = match(frame.labels, detections, frame.size)
        for i, label in enumerate(frame.labels):
            name, bin_, found = label.label + where, _bin(label.range), None
            self.of[name, bin_] += 1
            if i in pairs:
                found = detections[pairs[i]]
                self.found[name, bin_] += 1
                self.off[name] += _keypoint_errors(label, found)
            self.best[label.label].append((found.score if found else 0.0, label.range))
        rest = [d for j, d in enumerate(detections) if j not in pairs.values()]
        for d in rest:
            self.wrong[d.label].append(d.score)
        others = match(frame.labels, rest, frame.size, any_label=True)
        for i, j in others.items():
            if i not in pairs:
                self.mistaken[frame.labels[i].label, rest[j].label] += 1
        left = [d.label for j, d in enumerate(rest) if j not in others.values()]
        (self.extra if frame.labels else self.empty).update(left)

    def believe(self, label: str) -> tuple[float, int] | None:
        """The lowest score at which hardly any find is wrong, and how many are right then."""
        right = np.array([score for score, _ in self.best[label] if score > 0.0])
        wrong = np.array(self.wrong[label])
        for score in np.unique(right):
            count = int((right >= score).sum())
            if (wrong >= score).sum() <= WRONG * (count + (wrong >= score).sum()):
                return float(score), count
        return None


def believe(file: Path, found: Found, out: Path) -> None:
    """Writes a file of networks again, with the scores to believe from."""
    networks = yaml.safe_load(file.read_text())
    classes = [entry for network in networks["networks"] for entry in network["classes"]]
    known_by = Counter(entry[1] for entry in classes)
    for entry in classes:
        # Of two networks that know a label nobody can tell whose find it was
        best = found.believe(entry[1]) if known_by[entry[1]] == 1 else None
        if best is not None and best[1] >= FEW:
            entry[2] = max(LEAST, math.floor(100.0 * best[0]) / 100.0)
        elif entry[1] is not None:
            complain(f"{entry[1]}: too few finds to tell, still believed from {entry[2]} on")
    out.write_text(yaml.safe_dump(networks, sort_keys=False, default_flow_style=None, width=100))


def match(
    labels: Sequence[Label], detections: Sequence[Detection], size, any_label: bool = False
) -> dict[int, int]:
    """The detection of each label, the likeliest first."""
    grow = GROWN * max(size) * np.array([-1.0, -1.0, 1.0, 1.0])
    pairs = []
    for i, label in enumerate(labels):
        for j, d in enumerate(detections):
            if label.label != d.label and not any_label:
                continue
            a, b = label.box + grow, d.box + grow
            both = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0.0, None).prod()
            share = both / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - both)
            if share > SAME:
                pairs.append((-d.score, -share, i, j))
    taken: dict[int, int] = {}
    for *_, i, j in sorted(pairs):
        if i not in taken and j not in taken.values():
            taken[i] = j
    return taken


def _keypoint_errors(label: Label, detection: Detection) -> list[float]:
    if label.keypoints is None or detection.keypoints is None:
        return []
    seen = (label.keypoints[:, 2] > 0) & (detection.keypoints[:, 2] > KEYPOINT_SCORE)
    away = np.linalg.norm(label.keypoints[seen, :2] - detection.keypoints[seen, :2], axis=1)
    return (away / np.max(label.box[2:] - label.box[:2])).tolist()


def _bin(distance: float | None) -> int:
    """Of RANGES, or -1 if nobody knows."""
    return -1 if distance is None else int(np.searchsorted(RANGES, distance))


def measured(frame: Frame) -> Frame:
    """With a view, if only a level vehicle's, and with ranges."""
    fov = math.radians(SIZES[frame.camera][2])
    view = frame.view or level_view(frame.camera, frame.size, fov)
    labels = [x if x.range else replace(x, range=_range(x, view)) for x in frame.labels]
    return replace(frame, view=view, labels=labels)


def _range(label: Label, view: View) -> float | None:
    """By how large the thing looks. None if the picture cuts it."""
    low, high = label.box[:2], label.box[2:]
    if low.min() < 2.0 or (np.array(view.size) - high).min() < 2.0:
        return None
    if label.label not in (sizes := _sizes()[view.camera]):
        return None
    size, upright = sizes[label.label]
    # How far a thing that stands is turned changes only its width
    seen = (high - low)[1] if upright else (high - low).max()
    ray = np.linalg.inv(view.matrix) @ (*(low + high) / 2.0, 1.0)
    return float(view.matrix[0, 0] * size / seen * np.linalg.norm(ray))


@lru_cache
def _sizes() -> dict[str, dict[str, tuple[float, bool]]]:
    """By camera and label: how high a thing stands [m] or how long the box is of one that lies,
    turned any way, and which. The game has some in two sizes: between them. How flat something that
    lies looks to the front camera says more of the height it is seen from than of its range: there
    it has none."""
    game, rng = Game.from_file(props.GAME), np.random.default_rng(0)
    made = [props.slalom(game, rng, 1.0), props.octagon(game, rng), props.path(game, rng)]
    made += [props.bins(game, rng), props.table(game, rng)]
    made += [props.gate(game, role, rng) for role in game.roles]
    made += [props.torpedo_board(game, layout, rng) for layout in game.layouts]
    standing, lying = defaultdict(list), defaultdict(list)
    turns = np.arange(12) * math.pi / 12
    directions = np.c_[np.cos(turns), np.sin(turns)]
    for thing in (thing for prop in made for thing in prop.things):
        up = float(np.ptp(thing.outline[:, 2]))
        if up > 0.05:
            standing[thing.label].append(up)
        if thing.normal is None or abs(thing.normal[2]) > 0.5:
            wide = np.ptp(thing.outline[:, :2] @ directions.T, axis=0)
            lying[thing.label].append(float(np.maximum(wide, np.roll(wide, 6)).mean()))
    front, down = (
        {label: (math.sqrt(min(some) * max(some)), upright) for label, some in sizes.items()}
        for sizes, upright in ((standing, True), (lying, False))
    )
    return {"front": front, "down": down}


# Drives


@dataclass
class Drives:
    """What Perception made of them, by kind of prop."""

    of: Counter = field(default_factory=Counter)  # props that were in view
    sure_at: dict = field(default_factory=lambda: defaultdict(list))  # [m] when first sure, right
    # (kind, range) -> how far off to the side [m], up [m] and in turn [rad]
    off: dict = field(default_factory=lambda: defaultdict(list))
    false: Counter = field(default_factory=Counter)  # props that are not there
    read: Counter = field(default_factory=Counter)  # (prop, right?) -> its facts, at the end
    minutes: float = 0.0

    def take(
        self,
        candidate: Candidate | None,
        root: Path,
        frames: list[Frame],
        session: Session,
        game: Game,
        found: Found,
    ) -> None:
        """Without a candidate, by the labels themselves: how good a network could at best be.
        Pictures that nobody labelled are looked at as well: they bring the props closer."""
        perception = Perception(game, gate_within=GATE_WITHIN)
        perception.floor = session.floor
        floor = -game.pool_depth if session.floor is None else session.floor
        truth = session.props or reference(frames, game)
        everywhere = [
            *truth.items(),
            *((n, at) for n, some in session.others.items() for at in some),
        ]
        # As in a mission that needs all of it, on a computer that has time for one closer look
        schedule = Schedule(candidate.networks if candidate else [], game)
        schedule.focus_on(["*"])
        in_view: set[str] = set()
        sure: dict[str, float] = {}
        false: dict[int, str] = {}
        for frame in frames:
            if candidate is None and frame.labels is None:
                continue
            image = cv2.imread(str(root / frame.image))
            frame = wanted(frame, schedule)
            detections = as_detections(frame.labels or (), frame.size)
            looked_for = schedule.labels(frame.camera)
            if candidate is not None:
                schedule.idle(math.inf)
                known = {p.name: (p.pose[:3], p.covariance[:3, :3]) for p in perception.props()}
                looks = schedule.plan(frame.view, known)
                detections, looked_for = detect(frame.view, image, looks, schedule, game, floor)
            perception.process(frame.view, detections, image, looked_for)
            if frame.labels is not None:
                in_view |= {name for name, at in truth.items() if _shows(name, at, frame)}
                if candidate is not None:
                    found.take(measured(frame), detections, looked_for)
            for p in perception.props():
                if not p.times_seen or p.name == MAYBE_A_BIN:
                    continue
                kind = kind_of(p.name)
                sigma = math.sqrt(p.covariance[:2, :2].diagonal().max())
                near = min(max(NEAR, 3.0 * sigma), NEAR_ENOUGH)
                if p.name not in truth or math.dist(p.pose[:2], truth[p.name][:2]) > near:
                    same = [at for name, at in everywhere if kind_of(name) == kind]
                    if all(math.dist(p.pose[:2], at[:2]) > near for at in same):
                        false.setdefault(p.id, kind)  # a board's openings have its number
                    continue
                x, y, z, yaw = truth[p.name]
                distance = math.dist((x, y, z), frame.view.position)
                sure.setdefault(p.name, distance)
                turn = abs(math.remainder(p.pose[3] - yaw, math.tau))
                if kind == "path":  # either way round
                    turn = min(turn, math.pi - turn)
                if p.covariance[3, 3] > 1.0:  # it does not claim to know
                    turn = math.nan
                away = math.dist(p.pose[:2], (x, y)), abs(float(p.pose[2]) - z), turn
                self.off[kind, _bin(distance)].append(away)
        if any(kind_of(name) == "image" for name in in_view):
            in_view.add("octagon")
        self.minutes += (frames[-1].stamp - frames[0].stamp) / 60.0
        self.of.update(kind_of(name) for name in in_view | set(sure))
        for name, distance in sure.items():
            self.sure_at[kind_of(name)].append(distance)
        self.false.update(false.values())
        for p in perception.props():
            for fact, value in session.facts.get(p.name, {}).items():
                if p.name in sure:
                    said = p.labels.get(fact)
                    self.read[p.name, None if said is None else said == value] += 1


FROM_ABOVE = ("bin", "basket", "object")  # what sub_vision places by the down camera alone
KINDS_ON = {
    "bins": ("bin",),
    "torpedo_board": ("torpedo_board", "opening"),
    "octagon": ("image",),
    "table": ("table", "basket", "object"),
}


def kind_of(name: str) -> str:
    return name if name == "torpedo_board" else name.split("_")[0]


def _shows(name: str, at: Pose, frame: Frame) -> bool:
    """Whether a label of this kind of prop is about where the prop is in the picture, and it could
    be found by that."""
    if frame.camera == "front" and kind_of(name) in FROM_ABOVE:
        return False
    there = (np.array(at[:3]) - frame.view.position) @ frame.view.rotation
    if there[2] < 0.2:
        return False
    pixel = (frame.view.matrix @ (there / there[2]))[:2]
    return any(
        (not label.on or kind_of(name) in KINDS_ON.get(label.on, (label.on,)))
        and (label.box[:2] - 20.0 < pixel).all()
        and (pixel < label.box[2:] + 20.0).all()
        for label in frame.labels
    )


def wanted(frame: Frame, schedule: Schedule) -> Frame:
    """Without the labels of what no mission looks for in this camera's pictures."""
    if frame.labels is None:
        return frame
    labels = schedule.labels(frame.camera)
    return replace(frame, labels=[x for x in frame.labels if x.label in labels])


def as_detections(labels: Iterable[Label], size: tuple[int, int]) -> list[Detection]:
    """What a network without any fault would find in a picture of this size."""
    found = []
    for x in labels:
        keypoints = None
        if x.keypoints is not None:
            # Nobody learns where a hidden corner is. Near the picture's edge sub_vision would take
            # it for where that cuts the thing, so it goes into the middle
            seen = x.keypoints[:, 2:] > 0
            keypoints = np.c_[np.where(seen, x.keypoints[:, :2], np.divide(size, 2)), 0.9 * seen]
        found.append(Detection(x.label, 0.9, x.box, keypoints))
    return found


def reference(frames: list[Frame], game: Game) -> dict[str, Pose]:
    """Where the props are if nobody measured them: what Perception makes of the labels of the whole
    drive. That may be few, many seconds apart: every picture is looked at three times, as if the
    vehicle had stood still there and nowhere else, which makes two of a prop enough."""
    perception = Perception(game, gate_within=GATE_WITHIN)
    labelled = [frame for frame in frames if frame.labels is not None for _ in range(3)]
    for n, frame in enumerate(labelled):
        view = replace(frame.view, stamp=1.0 + 0.6 * n)
        perception.process(view, as_detections(frame.labels, frame.size))
    found = (p for p in perception.props() if p.times_seen > 0 and p.name != MAYBE_A_BIN)
    return {p.name: tuple(p.pose) for p in found}


# Tables


def table(title: str, columns: list[str], rows: Iterable[tuple[str, list[str]]]) -> None:
    rows = [(name, cells) for name, cells in rows if set(cells) != {"-"}]
    if not rows:
        return
    first = max(len(name) for name, _ in rows)
    widths = [max(len(c), *(len(cells[i]) for _, cells in rows)) for i, c in enumerate(columns)]
    print(f"\n{title}")
    for name, cells in [("", columns), *rows]:
        cells = (c.rjust(w) for c, w in zip(cells, widths, strict=True))
        print("  ".join([name.ljust(first), *cells]))


def _span(i: int) -> str:
    if i < 0:
        return "at some range"
    start = RANGES[i - 1] if i else 0
    return f"{start:g}-{RANGES[i]:g} m" if RANGES[i] < math.inf else f"over {start:g} m"


def show_found(columns: list[str], results: list[Found]) -> None:
    def place(name: str) -> tuple[int, str]:
        return LABELS.index(name.split(",")[0]), name

    names = sorted({name for r in results for name, _ in r.of}, key=place)
    bins = sorted({key for r in results for key in r.of}, key=lambda key: (place(key[0]), key[1]))
    labels = [x for x in LABELS if any(r.best[x] for r in results)]

    def share(r: Found, label: str, bin_: int | None = None) -> str:
        some = [key for key in r.of if key[0] == label and bin_ in (None, key[1])]
        if some and label not in r.looked_for:
            return "no network" if bin_ is None else "-"
        return f"{sum(r.found[k] for k in some)}/{sum(r.of[k] for k in some)}" if some else "-"

    def errors(r: Found, label: str) -> str:
        off = 100.0 * np.array(r.off[label])
        return f"{np.median(off):.1f} / {np.percentile(off, 90):.1f} %" if len(off) else "-"

    def believe(r: Found, label: str) -> str:
        if not r.best[label] or not any(name.split(",")[0] == label for name in r.looked_for):
            return "-"
        best = r.believe(label)
        return f"{best[0]:.2f}: {best[1]}/{len(r.best[label])}" if best else "none"

    def total(count: Counter, pictures: int) -> str:
        return f"{count.total()} in {pictures}" if pictures else "-"

    table("found, of those labelled", columns, ((x, [share(r, x) for r in results]) for x in names))
    rows = ((f"{x} {_span(i)}", [share(r, x, i) for r in results]) for x, i in bins)
    table("found, by range", columns, rows)
    rows = ((x, [errors(r, x) for r in results]) for x in names)
    table("corners off, median / p90 of the thing's size", columns, rows)
    rows = ((x, [believe(r, x) for r in results]) for x in labels)
    table("believe from this score on: found then", columns, rows)

    pairs = dict.fromkeys(pair for r in results for pair, _ in r.mistaken.most_common(8))
    rows = ((f"{a} for {b}", [str(r.mistaken[a, b]) for r in results]) for a, b in pairs)
    table("mistaken", columns, rows)
    for title, counts, kind in (
        ("wrong, in pictures without labels", [r.empty for r in results], False),
        ("wrong or not labelled, in the others", [r.extra for r in results], True),
    ):
        rows = [
            ("in all", [total(c, r.pictures[kind]) for c, r in zip(counts, results, strict=True)])
        ]
        rows += [(x, [str(c[x]) for c in counts]) for x in LABELS if any(c[x] for c in counts)]
        table(title, columns, rows)


def show_drives(columns: list[str], results: list[Drives]) -> None:
    kinds = list(dict.fromkeys(kind for r in results for kind in (*r.of, *r.false)))

    def sure(r: Drives, kind: str) -> str:
        if not r.of[kind]:
            return "-"
        at = r.sure_at[kind]
        far = f", {np.median(at):.1f} m ({np.percentile(at, 10):.1f})" if at else ""
        return f"{len(at)}/{r.of[kind]}{far}"

    def off(r: Drives, kind: str, bin_: int) -> str:
        some = np.array(r.off[kind, bin_]).reshape(-1, 3) * (100.0, 100.0, math.degrees(1.0))
        if len(some) < 3:
            return "-"
        turns = some[np.isfinite(some[:, 2]), 2]

        def at(share: float) -> str:
            side, up = np.percentile(some[:, :2], share, axis=0)
            turn = f"{np.percentile(turns, share):.0f}" if len(turns) else "?"
            return f"{side:.0f} {up:.0f} cm {turn}"

        return f"{at(50)} / {at(90)}"

    def read(r: Drives, name: str) -> str:
        right, wrong, nothing = (r.read[name, said] for said in (True, False, None))
        return f"{right} right, {wrong} wrong, {nothing} not"

    title = "sure and right: props of those in view, range median (p10)"
    table(title, columns, ((k, [sure(r, k) for r in results]) for k in kinds))
    rows = [
        ("minutes", [f"{r.minutes:.1f}" for r in results]),
        ("a minute", [f"{r.false.total() / max(r.minutes, 1e-9):.1f}" for r in results]),
        *(
            (k, [str(r.false[k]) for r in results])
            for k in kinds
            if any(r.false[k] for r in results)
        ),
    ]
    table("sure, but not there", columns, rows)
    rows = (
        (f"{kind} {_span(i)}", [off(r, kind, i) for r in results])
        for kind in kinds
        for i in range(len(RANGES))
    )
    table("off: level, height [cm] and turn [deg], median / p90", columns, rows)
    names = dict.fromkeys(name for r in results for name, _ in r.read)
    table("read: roles, layout", columns, ((n, [read(r, n) for r in results]) for n in names))


# Everything


def score(
    candidate: Candidate | None,
    root: Path,
    frames: list[Frame],
    sessions: dict[str, Session],
    game: Game,
    most: int | None,
    closer: bool,
) -> tuple[Found, Drives]:
    """``most`` pictures, evenly spread, are taken of those that are not of drives."""
    name = f"{candidate.name if candidate else 'labels'} on {root.name}"
    found, drives, by_session = Found(), Drives(), defaultdict(list)
    for frame in sorted(frames, key=lambda f: f.stamp):
        by_session[frame.session].append(frame)
    for session, some in by_session.items():
        if len(some) >= DRIVE and all(f.view for f in some) and some[-1].stamp > some[0].stamp:
            complain(f"{name}: {session}, {len(some)} pictures")
            drives.take(candidate, root, some, sessions.get(session, Session()), game, found)
            frames = [f for f in frames if f.session != session]
    if candidate is None:
        return found, drives
    schedule = Schedule(candidate.networks, game)
    frames = [wanted(f, schedule) for f in frames if f.labels is not None]
    if most and len(frames) > most:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, most).astype(int)]
    for n, frame in enumerate(map(measured, frames), 1):
        image = cv2.imread(str(root / frame.image))
        looks = candidate.looks(frame.view, closer)
        found.take(frame, *detect(frame.view, image, looks, schedule, game))
        print(f"\r{name}: {n}/{len(frames)}", end="\n" * (n == len(frames)), file=sys.stderr)
    return found, drives


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add, config = parser.add_argument, sources.SOURCE / "sub_vision" / "sub_vision" / "config"
    add("sets", type=Path, nargs="+")
    add("--networks", type=Path, nargs="*", default=[config / "models.yaml"], metavar="YAML")
    add("--model-dir", type=Path, default=sources.SOURCE.parent / "weights")
    add("--only", nargs="+", default=[], metavar="NETWORK", help="just these, by file name")
    add("--each", action="store_true", help="every network by itself")
    add("--lowest", type=float, help="score to believe, instead of each network's own")
    add("--labels", action="store_true", help="also as if a network found just what is labelled")
    add("--camera", choices=("front", "down"), default="front", help="of pictures that do not say")
    add("--device", default="auto", choices=("auto", "cpu", "gpu"))
    add("--most", type=int, help="pictures of each set, besides drives")
    add("--closer", action="store_true", help="look at parts of them too, as for what is far away")
    add("--json", type=Path, help="write the best score at every label and the wrong ones too")
    add(
        "--believe", type=Path, metavar="YAML", help="write the networks with the scores to believe"
    )
    args = parser.parse_args(argv)
    if args.believe and (len(args.networks) != 1 or len(args.sets) != 1 or args.each):
        parser.error("--believe is for one list of networks on one set")

    cv2.setNumThreads(2)
    game = Game.from_file(props.GAME)
    sets = {root: dataset.read(root, args.camera, unlabelled=True) for root in args.sets}
    scores, results = {}, []

    # What to show side by side
    groups = [[(file, args.only) for file in args.networks]] if args.networks else []
    if args.each:
        every = ((f, Path(s.file).stem) for f in args.networks for s in Config.load(f).networks)
        groups = [[(file, [stem])] for file, stem in every if not args.only or stem in args.only]
    if args.labels:
        groups.append([None])
    for group in groups:
        columns, found, driven = [], [], []
        for which in group:
            candidate = None
            if which is not None:
                file, only = which
                candidate = Candidate.load(file, args.model_dir, args.device, only, args.lowest)
            for root, (frames, sessions) in sets.items():
                columns.append(f"{candidate.name if candidate else 'labels'} on {root.name}")
                one, ways = score(candidate, root, frames, sessions, game, args.most, args.closer)
                found.append(one)
                driven.append(ways)
                results.append(one)
                scores[columns[-1]] = {"found": one.best, "wrong": one.wrong}
        if any(r.pictures for r in found):
            show_found(columns, found)
        if any(r.minutes for r in driven):
            show_drives(columns, driven)
    if args.json:
        args.json.write_text(json.dumps(scores))
    if args.believe:
        believe(args.networks[0], results[0], args.believe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
