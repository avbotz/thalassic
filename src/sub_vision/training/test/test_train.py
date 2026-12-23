"""What is learnt from and what is tested on, and what export.py says of it, without any torch."""

import json
import os
from pathlib import Path

import cv2
import dataset
import export
import numpy as np
import pytest
import train
import yaml
from dataset import Frame, Label

from sub_vision.detection import KEYPOINTS, LABELS
from sub_vision.detector import letterbox
from sub_vision.models import Config


def make(root, sessions: dict[str, int]):
    for session, count in sessions.items():
        for i in range(count):
            box = np.array([10.0, 10.0, 50.0, 60.0])
            frame = Frame(
                f"images/{session}/{i}.jpg", session, "front", (64, 64), [Label("fire", box)]
            )
            dataset.write(
                root, frame, cv2.imencode(".jpg", np.full((64, 64, 3), i, np.uint8))[1].tobytes()
            )
    return root


def test_sessions_are_held_out_whole(tmp_path):
    sets = [
        make(tmp_path / "april", {"dive-1": 3, "dive-2": 2}),
        make(tmp_path / "may", {"dive-1": 4}),
    ]
    learn, test, sessions = train.split(sets, ["may/*"])
    assert (len(learn), len(test), sessions) == (5, 4, ["may/dive-1"])
    learn, test, sessions = train.split(sets, ["dive-1"])
    assert (len(learn), len(test), sessions) == (2, 7, ["april/dive-1", "may/dive-1"])
    assert not set(learn) & set(test)


def test_there_is_always_something_to_learn_from_and_something_to_test_on(tmp_path, capsys):
    one = make(tmp_path / "one", {"dive-1": 3})
    two = make(tmp_path / "two", {f"dive-{i}": 2 for i in range(20)})
    with pytest.raises(SystemExit, match="only one"):
        train.share_out([], [one], [])
    with pytest.raises(SystemExit, match="held out"):
        train.share_out([one], [], ["one/*"])
    with pytest.raises(SystemExit, match="no session is called may"):
        train.share_out([], [one], ["may"])
    shares = train.share_out([], [two], [])
    assert shares.sessions == ["two/dive-0", "two/dive-18"] and shares.in_water
    assert len(shares.tests) == 4 and len(shares.real) == 36
    capsys.readouterr()
    shares = train.share_out([two], [one], ["one/*"])
    assert (len(shares.synthetic), len(shares.real), len(shares.tests)) == (40, 0, 3)
    assert shares.sessions == ["one/dive-1"] and shares.in_water
    assert "WARNING" not in capsys.readouterr().out


def test_no_real_picture_is_held_out_unasked(tmp_path, capsys):
    """At an event there is one session, and its name comes before the synthetic ones' in the
    alphabet: it was the first to be spared, and nothing was learnt from it."""
    practice = make(tmp_path / "practice", {"dive-1": 10})
    synthetic = make(tmp_path / "synthetic", {f"s0w{i:04d}": 4 for i in range(20)})
    shares = train.share_out([synthetic], [practice], [])
    assert (len(shares.synthetic), len(shares.real), len(shares.tests)) == (72, 10, 8)
    assert all(name.startswith("synthetic/") for name in shares.sessions)
    assert not shares.in_water and "stays unknown" in capsys.readouterr().out


def test_things_are_learnt_as_large_as_the_vehicle_sees_them(tmp_path):
    """Those below were learnt 1.4 times too large: in an input of the vehicle's shape a network that
    knew its pictures by heart found nothing from above, and everything ahead."""
    root = tmp_path / "march"
    crate = np.array([(300, 200, 2), (700, 200, 2), (700, 500, 2), (0, 0, 0)], float)
    sizes = {"front": (1920, 1080), "down": (1280, 1024), "phone": (1080, 1920)}
    for name, (width, height) in sizes.items():
        image = np.zeros((height, width, 3), np.uint8)
        image[200:500, 300:700] = 255
        label = Label("crate", np.array([300.0, 200.0, 700.0, 500.0]), crate)
        frame = Frame(f"images/dive/{name}.jpg", "dive", "down", (width, height), [label])
        dataset.write(root, frame, cv2.imencode(".jpg", image)[1].tobytes())

    files = train.pictures(root)["dive"]
    seen = train.as_seen(files, tmp_path / "fitted")
    assert [new == old for new, old in zip(seen, files, strict=True)] == [False, True, False]
    for new, old in zip(seen, files, strict=True):
        image = cv2.imread(str(new))
        # Ultralytics makes the longer side as long as the input's
        learnt = dataset.INPUT[0] / max(image.shape[:2])
        _, on_the_vehicle, _ = letterbox(cv2.imread(str(old)), dataset.INPUT)
        assert learnt == pytest.approx(on_the_vehicle, rel=2e-3)
        labels = Path(str(new).replace("/images/", "/labels/")).with_suffix(".txt")
        [label] = dataset.parse(labels.read_text(), image.shape[1::-1])
        x0, y0, x1, y1 = np.round(label.box).astype(int)
        assert image[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3].min() > 240
        assert image[y0 + 9, x0 - 5].max() < 15 and image[y1 + 5, x1 - 9].max() < 15
        np.testing.assert_allclose(label.keypoints[2, :2], (x1, y1), atol=0.6)
        assert not label.keypoints[3].any()

    # A label that was put right since is learnt from as it is now
    (root / "labels/dive/down.txt").write_text("")
    os.utime(root / "labels/dive/down.txt", (2e9, 2e9))
    down = train.as_seen(files, tmp_path / "fitted")[0]
    assert Path(str(down).replace("/images/", "/labels/")).with_suffix(".txt").read_text() == ""


def test_what_a_run_began_with_is_what_it_ends_with(tmp_path):
    """Or a run that is done hands out last week's network as one that knows today's pictures."""
    root, run = make(tmp_path / "march", {"dive-1": 2}), tmp_path / "run"
    run.mkdir()
    train.same_as_before(run, train.origin([root], []))
    # So far nothing was learnt
    make(root, {"dive-2": 1})
    train.same_as_before(run, train.origin([root], []))
    (run / "stage1/weights").mkdir(parents=True)
    (run / "stage1/weights/last.pt").touch()
    (root / "labels/dive-1.cache").write_bytes(b"what Ultralytics leaves there")
    train.same_as_before(run, train.origin([root], []))
    make(root, {"dive-3": 1})
    with pytest.raises(SystemExit, match="another --name"):
        train.same_as_before(run, train.origin([root], []))


def test_a_picture_without_labels_is_one_only_with_a_file_that_says_so(tmp_path):
    root = make(tmp_path / "set", {"a": 2})
    (root / "images/a/unlabelled.jpg").write_bytes(b"")
    assert len(train.pictures(root)["a"]) == 2
    (root / "labels/a/unlabelled.txt").write_text("")
    assert len(train.pictures(root)["a"]) == 3


GATE = "0 0.5 0.5 0.4 0.4"


def test_a_set_may_hold_a_run_and_a_divers_video(tmp_path):
    """The video was learnt from, but no table had it; and a picture that somebody had thrown away
    stopped the evaluation."""
    root, size = tmp_path / "march", (64, 64)
    jpeg = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
    frames = [dataset.Frame(f"images/run/{n}.jpg", "run", "down", size, None) for n in range(3)]
    dataset.save(root, [dataset.write(root, f, jpeg) for f in frames], {"run": dataset.Session()})
    make(root, {"run": 2, "diver": 2})
    (root / "images/run/2.jpg").unlink()
    found, sessions = dataset.read(root, unlabelled=True)
    seen = [(f.session, f.camera, len(f.labels)) for f in found]
    assert seen == [("run", "down", 1)] * 2 + [("diver", "front", 1)] * 2
    assert set(sessions) == {"run"}
    assert len(train.pictures(root)["diver"]) == 2


def test_labels_of_other_tools_are_made_fit_to_learn_from(tmp_path):
    """Ultralytics would leave out the pictures, but for a line in its log."""
    root = make(tmp_path / "set", {"a": 4})
    pole = LABELS.index("red_pole")
    corners = " ".join(["0.4 0.4 2"] * 3 + ["1.3 0.4 0"])  # one is out of the picture
    for i, line in enumerate((GATE, f"{pole} 0.5 0.5 0.004 0.5 0.5 0.25 2 0.5 0.75 2")):
        (root / f"labels/a/{i}.txt").write_text(f"{line}\n\n")
    (root / "labels/a/2.txt").write_text(f"4 0.4 0.4 0.1 0.1 {corners}")
    assert dataset.complete(root) == 3
    assert dataset.complete(root) == 0
    for i in range(4):
        [row] = (root / f"labels/a/{i}.txt").read_text().splitlines()
        numbers = np.array(row.split(), float)[1:]
        assert len(numbers) == 4 + 3 * dataset.KEYPOINT_COUNT
        assert (numbers[4:].reshape(-1, 3)[:, :2] <= 1.0).all()
    frames, _ = dataset.read(root)
    assert frames[0].labels[0].label == "gate" and not frames[0].labels[0].keypoints.any()
    poles = frames[1].labels[0]
    assert poles.box[2] - poles.box[0] == pytest.approx(dataset.THINNEST * 64, rel=0.01)
    assert (poles.keypoints[:, 2] == 2).all()


@pytest.mark.parametrize(
    "line, said",
    [
        ("99 0.5 0.5 0.1 0.1", "no class 99"),
        ("-1 0.5 0.5 0.1 0.1", "no class -1"),
        ("0 320 240 50 60", "fractions"),
        ("4 0.5 0.5 0.1 0.1 0.4 0.4 2 0.6 0.4 2 0.6 0.6 2", "13 numbers"),
        ("4 0.5 0.5 0.1 0.1 1.4 0.4 2 0.6 0.4 2 0.6 0.6 2 0.4 0.6 2", "outside"),
        ("0 0.5 0.5 nan 0.1", "fractions"),
    ],
)
def test_what_is_no_label_is_named(tmp_path, line, said):
    root = make(tmp_path / "set", {"a": 1})
    (root / "labels/a/0.txt").write_text(f"{GATE}\n{line}\n")
    for read in (dataset.complete, dataset.read):
        with pytest.raises(ValueError, match=rf"a/0\.txt, line 2: .*{said}"):
            read(root)


def test_a_tool_that_counts_the_classes_its_own_way_is_found_out(tmp_path):
    root = make(tmp_path / "set", {"a": 1})
    dataset.describe(root / "data.yaml", "images", "images")
    dataset.complete(root)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": sorted(LABELS)}))
    with pytest.raises(ValueError, match=r"class 0 is ambulance, but in detection\.py it is gate"):
        dataset.complete(root)


def test_a_set_drawn_from_another_game_file_is_told(tmp_path, capsys, monkeypatch):
    root = make(tmp_path / "set", {"a": 1})
    dataset.describe(root / "data.yaml", "images", "images", drawn=True)
    train.prepare([root], [])
    assert not capsys.readouterr().out
    monkeypatch.setattr(dataset, "geometry", lambda: "something else")
    train.prepare([root], [])
    assert "draw it again" in capsys.readouterr().out


def mixed(synthetic: int, real: int, share: float, thin: bool = False) -> tuple[list, list]:
    names = [f"s{i}" for i in range(synthetic)], [f"r{i}" for i in range(real)]
    files = train.mixed(*names, share, thin)
    assert set(names[1]) <= set(files)
    return [f for f in files if f[0] == "s"], [f for f in files if f[0] == "r"]


@pytest.mark.parametrize(
    "synthetic, real, share",
    [(1000, 100, 0.2), (1000, 100, 0.5), (1000, 400, 0.18), (100, 400, 0.5)],
)
def test_shares(synthetic, real, share):
    others, ours = mixed(synthetic, real, share)
    assert len(ours) / len(others + ours) == pytest.approx(share, abs=0.01)
    assert len(set(others)) == synthetic


def test_a_few_real_pictures_are_not_learnt_by_heart():
    others, ours = mixed(9000, 2, 0.5)
    assert ours.count("r0") == 20 and len(others) == 9000
    others, ours = mixed(9000, 2, 0.5, thin=True)
    assert ours.count("r0") == 20 and len(others) == 40


def test_the_description_is_what_the_vehicle_expects(tmp_path):
    dataset.describe(tmp_path / "data.yaml", "train.txt", "val.txt")
    data = yaml.safe_load((tmp_path / "data.yaml").read_text())
    assert list(data["names"].values()) == list(LABELS)
    count, _ = data["kpt_shape"]
    assert len(data["kpt_oks_sigmas"]) == count
    for i, label in enumerate(LABELS):
        assert tuple(data["kpt_names"][i][: len(KEYPOINTS[label])]) == KEYPOINTS[label]
        assert len(data["kpt_names"][i]) == count


def test_a_model_says_where_it_comes_from(tmp_path):
    root = make(tmp_path / "set", {"a": 2})
    about = train.origin([root], ["b"])
    assert json.loads(about["datasets"]) == {"set": dataset.digest(root)}
    assert about["commit"] != ""
    before = dataset.digest(root)
    # Ultralytics notes there what it read
    (root / "labels/a.cache").write_bytes(b"")
    (root / "images/a/unlabelled.jpg").write_bytes(b"")
    assert dataset.digest(root) == before
    (root / "labels/a/0.txt").write_text("")
    assert dataset.digest(root) != before


def test_a_stage_that_ended_does_not_begin_again():
    """What Ultralytics leaves of a checkpoint when it is done cannot be resumed: it would train
    anew, with mirrored pictures."""
    assert train.is_finished({"epoch": -1, "optimizer": None})
    assert not train.is_finished({"epoch": 7, "optimizer": {"state": {}}})


def test_the_entry_is_one_for_models_yaml(tmp_path):
    names = [*LABELS, "a_shark"]
    file = tmp_path / "models.yaml"
    file.write_text(f"networks:\n{export.entry('next.onnx', names, 0.4)}providers: {{}}\n")
    [spec] = Config.load(file).networks
    assert spec.file == "next.onnx" and spec.keypoints
    assert [c.name for c in spec.classes] == names
    assert spec.labels == set(LABELS)
    assert spec.classes[-1].label is None
    # sub_vision's benchmark times the files that are called <network>.<variant>.onnx beside it
    own, *others = (Path(f"next{suffix}.onnx") for suffix in export.TOLERANCES)
    assert own.name == spec.file and others
    assert all(file.match(f"{own.stem}.*.onnx") for file in others)


def test_differences_are_between_the_same_finds():
    finds = np.zeros((30, 6 + 5 * 4))
    finds[:2, :6] = [(10, 10, 60, 50, 0.9, 0), (12, 10, 60, 50, 0.8, 1)]
    finds[2:, 0] = 500.0 + np.arange(28)  # hardly believed
    finds[:, 6:18] = np.tile((20.0, 20.0, 0.9), 4)
    finds[1, 8] = 0.1  # not seen
    other = finds[[1, 0, *range(2, 30)]].copy()  # in another order
    other[0, 0] += 0.25
    other[0, 6] += 9.0
    other[1, 6:8] += (0.0, 0.5)
    other[1, 4] -= 0.01
    other[1, 25] += 0.125
    boxes, keypoints, sigmas, scores = export.differences(finds, other, 4, 0.05, fewest=10)
    assert len(boxes) == len(scores) == 10
    np.testing.assert_allclose(boxes[:2], [0.0, 0.25])
    assert len(keypoints) == 39 and keypoints.max() == 0.5
    assert len(sigmas) == 39 and sigmas.max() == 0.125
    np.testing.assert_allclose(scores[:2], [0.01, 0.0], atol=1e-9)
    # One that is missing counts if it was believed
    assert export.differences(finds, other[2:], 4, 0.05)[0].max() > 100.0
    assert not len(export.differences(finds[2:], other[:2], 4, 0.05, fewest=10)[0])
    # In half precision it is by those alone, as the others are anywhere
    other[2:, 0] += 5.0
    assert export.differences(finds, other, 4, 0.05, fewest=10)[0].max() == 5.0
    np.testing.assert_allclose(export.differences(finds, other, 4, 0.2)[0], [0.0, 0.25])
