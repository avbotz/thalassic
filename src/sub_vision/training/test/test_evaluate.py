"""What evaluate.py counts, on made-up finds; and that labels alone bring sub_vision's Perception to
the props."""

import math
from dataclasses import replace
from pathlib import Path

import cv2
import dataset
import evaluate
import numpy as np
import pool
import props
import pytest
import synth
import yaml
from dataset import Label

from sub_description.game import Game
from sub_vision.detection import LABELS, Detection
from sub_vision.detector import Class
from sub_vision.models import Config, Spec
from sub_vision.perception import PropEstimate
from sub_vision.schedule import Schedule


def box(x, y, w, h):
    return np.array([x, y, x + w, y + h], dtype=float)


SIZE = (960, 540)
GAME = Game.from_file(props.GAME)


def test_a_thin_pole_is_matched_but_not_with_its_neighbour():
    pole = Label("red_pole", box(400, 100, 4, 200))

    def found(label, at, any_label=False):
        return bool(evaluate.match([pole], [Detection(label, 0.6, at)], SIZE, any_label))

    assert found("red_pole", box(396, 104, 12, 190))
    assert not found("red_pole", box(430, 100, 6, 200))
    assert not found("white_pole", box(400, 100, 4, 200))
    assert found("white_pole", box(400, 100, 4, 200), any_label=True)


def test_every_detection_is_one_things():
    things = [Label("opening", box(100, 100, 40, 40)), Label("opening", box(150, 100, 40, 40))]
    finds = [
        Detection("opening", 0.5, box(102, 101, 40, 40)),
        Detection("opening", 0.9, box(100, 100, 40, 40)),
    ]
    assert evaluate.match(things, finds, SIZE) == {0: 1}


def test_counts():
    result = evaluate.Found()
    keypoints = np.array([(0, 0, 2), (100, 0, 2), (100, 100, 2), (0, 100, 0)], float)
    frame = dataset.Frame(
        "images/s/0.jpg", "s", "front", SIZE,
        [
            Label("fire", box(200, 200, 60, 80), range=2.0),
            Label("blood", box(400, 200, 60, 80), range=2.0),
            Label("torpedo_board", box(0, 0, 100, 100), keypoints, 4.0),
        ],
    )  # fmt: skip
    seen = np.c_[keypoints[:, :2] + (3.0, 4.0), np.ones(4)]
    finds = [
        Detection("fire", 0.8, box(202, 201, 60, 80)),
        Detection("fire", 0.7, box(400, 200, 60, 80)),
        Detection("torpedo_board", 0.9, box(1, 1, 100, 100), seen),
        Detection("red_pole", 0.9, box(700, 100, 10, 200)),
    ]
    result.take(frame, finds, frozenset(("fire", "blood", "torpedo_board")))
    empty = dataset.Frame("images/s/1.jpg", "s", "front", SIZE, [])
    result.take(empty, finds[3:], frozenset(("fire",)))
    result.take(replace(empty, camera="down"), [], frozenset())  # that no network looked at
    # A fire in a bin is another task than one on the board
    bin_ = replace(frame, camera="down", labels=frame.labels[:1])
    result.take(bin_, [], frozenset(("fire",)))
    assert result.of["fire, down", 1] == 1 and not result.found["fire, down", 1]
    assert result.of["fire", 1] == result.found["fire", 1] == 1
    assert result.of["blood", 1] == 1 and not result.found["blood", 1]
    assert result.mistaken == {("blood", "fire"): 1}
    assert result.extra == {"red_pole": 1}
    assert result.empty == {"red_pole": 1}
    assert result.pictures == {True: 2, False: 1}
    assert result.best["blood"] == [(0.0, 2.0)]
    assert result.wrong == {"fire": [0.7], "red_pole": [0.9, 0.9]}
    np.testing.assert_allclose(result.off["torpedo_board"], [0.05] * 3)
    evaluate.show_found(["one", "the same"], [result, result])


def test_a_score_to_believe_lets_hardly_any_wrong_find_through():
    result = evaluate.Found()
    result.best["fire"] = [(0.0, 2.0), *((s / 100.0, 2.0) for s in range(30, 90))]
    assert result.believe("fire") == (0.3, 60)
    # Four wrong ones with the 60 right are too many, two are not
    result.wrong["fire"] = [0.2, 0.31, 0.31, 0.45, 0.55]
    assert result.believe("fire") == (0.32, 58)
    assert result.believe("blood") is None


@pytest.fixture(scope="module")
def drive():
    """To a torpedo board, twice a second."""
    task = synth.Task(None, 11, 0, 60, approach="torpedo_board", rate=1.5)
    _, sessions, pictures = synth.make(task)
    [session] = sessions.values()
    return pictures, session


def test_labels_alone_lead_to_the_board(drive, tmp_path):
    pictures, session = drive
    frames = [frame for _, frame in pictures]
    into = evaluate.Drives()
    into.take(None, tmp_path, frames, session, GAME, evaluate.Found())
    [sure_at] = into.sure_at["torpedo_board"]
    assert sure_at > 1.5
    assert into.of["torpedo_board"] == 1
    assert not into.false["torpedo_board"]
    level, height, turn = np.median(into.off["torpedo_board", evaluate._bin(1.6)], axis=0)
    assert level < 0.05 and height < 0.05 and turn < math.radians(5.0)
    evaluate.show_drives(["labels"], [into])


@pytest.mark.parametrize("every", [1, 8, 12])
def test_nobody_has_to_measure_where_the_board_is(drive, every):
    """A few labels tell, even if they are so many seconds apart that Perception, which sees them in
    passing, would not be sure of anything."""
    pictures, session = drive
    frames = [
        frame if n % every == 0 else replace(frame, labels=None)
        for n, (_, frame) in enumerate(pictures)
    ]
    found = evaluate.reference(frames, GAME)["torpedo_board"]
    np.testing.assert_allclose(found[:3], session.props["torpedo_board"][:3], atol=0.06)


@pytest.mark.parametrize(
    ("camera", "at", "counts"), [("front", (3, 0, -1), 0), ("down", (0, 0, -2), 1)]
)
def test_a_bin_that_only_the_front_camera_saw_was_not_missed(camera, at, counts):
    """sub_vision places it by the down camera alone."""
    view = synth.view_from(camera, (0.0, 0.0, -1.0), 0.0)
    crate = Label("crate", box(view.size[0] / 2 - 60, view.size[1] / 2 - 60, 120, 120), on="bins")
    frames = [
        dataset.Frame("", "s", camera, view.size, [crate], replace(view, stamp=t))
        for t in (1.0, 2.0)
    ]
    into = evaluate.Drives()
    session = dataset.Session({"bin_SURVEY_1": (*map(float, at), 0.0)})
    into.take(None, Path(), frames, session, GAME, evaluate.Found())
    assert into.of["bin"] == counts


class Perfect:
    """Stands in for a network: finds what is labelled in the picture that was last read."""

    spec = Spec(
        "perfect.onnx",
        ("front", "down"),
        tuple(Class(label, label, 0.5) for label in LABELS),
        keypoints=True,
        spans={"torpedo_board": 4.0},
    )
    name, input_size, cost = "perfect", (960, 544), 0.01

    def __init__(self):
        self.labels, self.looks = [], 0

    def infer(self, _) -> list[Detection]:
        self.looks += 1
        return evaluate.as_detections(self.labels, SIZE)


def test_a_perfect_network_is_sure_no_later_than_the_labels(drive, tmp_path, monkeypatch):
    """Of which every other picture has none."""
    pictures, session = drive
    network, read = Perfect(), cv2.imread
    there = {str(tmp_path / frame.image): (image, frame.labels) for image, frame in pictures}

    def look_up(path, *how):
        if path not in there:
            return read(path, *how)
        image, network.labels = there[path]
        return image

    monkeypatch.setattr(cv2, "imread", look_up)
    frames = [frame for _, frame in pictures]
    frames[1::2] = [replace(frame, labels=None) for frame in frames[1::2]]
    found, by_network, by_labels = evaluate.Found(), evaluate.Drives(), evaluate.Drives()
    candidate = evaluate.Candidate("perfect", [network])
    by_network.take(candidate, tmp_path, frames, session, GAME, found)
    by_labels.take(None, tmp_path, frames, session, GAME, evaluate.Found())
    assert found.of == found.found and found.pictures.total() == len(frames[::2])
    assert network.looks > len(frames)  # some of them closer
    [first], [later] = (x.sure_at["torpedo_board"] for x in (by_network, by_labels))
    assert first >= later


def test_only_what_a_mission_looks_for_in_a_cameras_pictures_counts():
    """An object that the front camera sees on the table is of no use to anybody."""
    labels = [Label("table", box(100, 300, 200, 100)), Label("pill", box(150, 300, 14, 14))]
    frame = dataset.Frame("images/s/0.jpg", "s", "front", SIZE, labels)
    schedule = Schedule([], GAME)
    assert [x.label for x in evaluate.wanted(frame, schedule).labels] == ["table"]
    assert evaluate.wanted(replace(frame, camera="down"), schedule).labels == labels
    assert evaluate.wanted(replace(frame, labels=None), schedule).labels is None


def test_what_is_not_there_counts(drive, tmp_path):
    """A board somewhere else, in every picture."""
    pictures, _ = drive
    elsewhere = dataset.Session({"torpedo_board": (30.0, 0.0, -1.2, 0.0)}, {}, {})
    into = evaluate.Drives()
    frames = [frame for _, frame in pictures]
    into.take(None, tmp_path, frames, elsewhere, GAME, evaluate.Found())
    assert into.false["torpedo_board"] >= 1
    assert not into.sure_at["torpedo_board"]


def test_what_may_be_a_crate_is_no_find():
    """sub_vision says so of the first picture that it sees in one, before it is sure."""
    view = synth.view_from("down", (0.0, 0.0, -0.9), 0.0)
    fire = Label("fire", box(view.size[0] / 2 - 40, view.size[1] / 2 - 50, 80, 100), on="bins")
    frames = [
        dataset.Frame("", "s", "down", view.size, [fire], replace(view, stamp=1.0 + 0.2 * n))
        for n in range(2)
    ]
    into, session = evaluate.Drives(), dataset.Session({"bin_SURVEY_1": (0.0, 0.0, -1.9, 0.0)})
    into.take(None, Path(), frames, session, GAME, evaluate.Found())
    assert not into.false
    assert "maybe_bin" not in evaluate.reference(frames[:1], GAME)


def test_a_range_that_nobody_measured_is_about_right(drive):
    """Such as in footage that was labelled by hand."""
    off = []
    for _, frame in drive[0]:
        known = replace(frame, labels=[replace(x, range=None) for x in frame.labels])
        for x, y in zip(frame.labels, evaluate.measured(known).labels, strict=True):
            if y.range is not None:
                off.append(y.range / x.range)
    assert len(off) > 50
    assert 0.8 < np.percentile(off, 10) and np.percentile(off, 90) < 1.2


def test_how_far_a_marker_ahead_is_its_size_does_not_tell():
    """It lies: the lower one flies, the flatter it looks. Told from its length it was 1.8 times as
    far as it is."""
    label = Label("path", box(400, 400, 160, 20))
    ahead = dataset.Frame("images/s/0.jpg", "s", "front", SIZE, [label])
    assert evaluate.measured(ahead).labels[0].range is None
    below = evaluate.measured(replace(ahead, camera="down")).labels[0].range
    assert 2.0 < below < 8.0


def over_a_marker():
    """What the down camera sees, twice a second, on its way along a marker: only at first both
    ends."""
    made = pool.World(
        (20.0, 16.0, 2.15), [props.path(GAME, np.random.default_rng(0)).at(8, 8, -1.7, 0.0)],
        synth.water(np.random.default_rng(0)), np.array([0.2, 0.1]), 0.5, 0.4,
    ).build(np.random.default_rng(0))  # fmt: skip
    for n, x in enumerate(np.linspace(-0.9, 0.7, 12)):
        there = synth.view_from("down", (8.0 + x, 8.0, -1.0), 0.03 * math.sin(n))
        labels = synth.label(made, made.see(there))
        view = replace(there, position=np.array([3.5 + x, 0.0, -1.0]), stamp=1.0 + 0.5 * n)
        yield dataset.Frame("", "s", "down", view.size, labels, view)


def test_a_marker_that_the_picture_cuts_is_not_lost():
    """Its hidden corners were taken for the picture's own, and it was not found at all."""
    frames = list(over_a_marker())
    hidden = [f for f in frames if any((x.keypoints[:, 2] == 0).any() for x in f.labels)]
    assert len(hidden) > 5
    found = evaluate.reference(frames, GAME)
    x, y, z, yaw = found["path_1"]
    np.testing.assert_allclose((x, y, z), (3.5, 0.0, -1.7), atol=0.05)
    assert abs(math.sin(yaw)) < 0.05


def test_an_estimate_that_admits_to_be_rough_is_not_wrong(monkeypatch):
    """One of the octagon's pictures only tells roughly where that is."""

    class Rough:
        floor = None

        def __init__(self, *_, **__):
            self.sigma = 0.05

        def process(self, view, *_):
            self.sigma = 0.6 if view.stamp > 2.0 else 0.05

        def props(self):
            spread = np.diag([self.sigma**2] * 2 + [0.01, 4.0])
            return [PropEstimate("octagon", np.array([6.4, 0.0, 0.0, 0.0]), spread, 5, 0.0, 1)]

    monkeypatch.setattr(evaluate, "Perception", Rough)
    view = synth.view_from("front", (0.0, 0.0, -0.5), 0.0)
    session = dataset.Session({"octagon": (5.0, 0.0, 0.0, 0.0)})
    for stamps, false in (((1.0, 2.0), 1), ((3.0, 4.0), 0)):
        frames = [dataset.Frame("", "s", "front", SIZE, [], replace(view, stamp=t)) for t in stamps]
        into = evaluate.Drives()
        into.take(None, Path(), frames, session, GAME, evaluate.Found())
        assert into.false.total() == false


def test_the_scores_to_believe_go_into_the_file(tmp_path):
    names = ["fire", "blood", "opening", "junk"]
    network = {
        "file": "a.onnx",
        "cameras": ["front"],
        "classes": [[n, n if n in LABELS else None, 0.5] for n in names],
    }
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"networks": [network], "providers": {}}))
    found = evaluate.Found()
    found.best["fire"] = [(0.31 + 0.01 * i, 2.0) for i in range(40)]
    found.wrong["fire"] = [0.35, 0.36, 0.37]
    found.best["blood"] = [(0.06 + 0.01 * i, 2.0) for i in range(40)]  # and nothing wrong
    found.best["opening"] = [(0.9, 2.0)] * 3  # too few to tell
    evaluate.believe(tmp_path / "a.yaml", found, tmp_path / "b.yaml")
    [spec] = Config.load(tmp_path / "b.yaml").networks
    fire, blood, opening, _ = (c.threshold for c in spec.classes)
    assert 0.35 < fire < 0.39
    assert blood == evaluate.LEAST and opening == 0.5
    assert spec.classes[3].label is None
