"""ros2 run sub_vision detect and benchmark, with stand-ins for the networks."""

import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from sub_vision import benchmark, detect
from sub_vision.detection import Detection
from sub_vision.models import Config

CONFIG = """
networks:
  - {file: fire.onnx, cameras: [front, down], classes: [[fire, fire, 0.5]], spans: {gate: 2.0}}
  - {file: path.onnx, cameras: [down], classes: [[board, path, 0.5]]}
  - {file: lost.onnx, cameras: [front], classes: [[fire, fire, 0.5]]}
providers: {CUDAExecutionProvider: {prefer_nhwc: 0, enable_cuda_graph: 0}}
"""


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "models.yaml").write_text(CONFIG)
    (tmp_path / "weights").mkdir()
    for name in ("fire.onnx", "path.onnx", "fire.half.onnx"):
        (tmp_path / "weights" / name).touch()
    (tmp_path / "pictures").mkdir()
    for name in ("b.png", "a.jpg"):
        cv2.imwrite(str(tmp_path / "pictures" / name), np.full((720, 1280, 3), 60, np.uint8))
    (tmp_path / "pictures" / "notes.txt").write_text("not a picture")
    return tmp_path


class FakeNetwork:
    looks = 0

    def __init__(self, spec, model_dir, _device, _options, _log):
        if not (model_dir / spec.file).exists():
            raise FileNotFoundError(f"Missing ONNX model: {spec.file}")
        self.spec, self.name, self.input_size, self.cost = (
            spec,
            Path(spec.file).stem,
            (640, 640),
            0.01,
        )

    def infer(self, _picture):
        FakeNetwork.looks += 1
        [label] = self.spec.labels
        return [Detection(label, 0.9, np.array([600.0, 300.0, 700.0, 420.0]))]


def run_detect(folder, monkeypatch, *arguments, out=None) -> int:
    monkeypatch.setattr(detect, "Network", FakeNetwork)
    FakeNetwork.looks = 0
    options = ["--networks", folder / "models.yaml", "--model-dir", folder / "weights"]
    options += ["--out", out or folder / "out"]
    return detect.main([str(a) for a in (*arguments, *options)])


def test_detect_draws_and_lists_what_it_sees(folder, monkeypatch, capsys):
    assert run_detect(folder, monkeypatch, folder / "pictures") == 0
    seen = json.loads((folder / "out" / "detections.json").read_text())
    assert list(seen) == ["a.jpg", "b.png"]
    assert seen["b.png"] == [{"label": "fire", "score": 0.9, "box": [600, 300, 700, 420]}]
    drawn = cv2.imread(str(folder / "out" / "b.png"))
    assert drawn.shape == (720, 1280, 3) and (drawn[300, 600:700] != 60).any()
    assert FakeNetwork.looks == 2 * (1 + 3)  # whole, and three parts along the horizon
    out = capsys.readouterr()
    assert "2" in out.out.splitlines()[-1] and "lost.onnx" in out.err


def test_detect_looks_with_the_cameras_networks(folder, monkeypatch):
    picture = folder / "pictures" / "a.jpg"
    assert (
        run_detect(folder, monkeypatch, picture, "--camera", "down", "--whole", "--only", "path")
        == 0
    )
    assert FakeNetwork.looks == 1


def test_detect_goes_on_after_a_broken_picture(folder, monkeypatch, capsys):
    (folder / "pictures" / "a.jpg").write_text("broken")
    assert run_detect(folder, monkeypatch, folder / "pictures", "--whole") == 1
    assert "a.jpg: not a picture" in capsys.readouterr().err
    assert list(json.loads((folder / "out" / "detections.json").read_text())) == ["b.png"]


def test_detect_does_not_overwrite_the_footage(folder, monkeypatch, capsys):
    before = (folder / "pictures" / "a.jpg").read_bytes()
    with pytest.raises(SystemExit):
        run_detect(folder, monkeypatch, folder / "pictures" / "a.jpg", out=folder / "pictures")
    assert "would replace the pictures" in capsys.readouterr().err
    assert (folder / "pictures" / "a.jpg").read_bytes() == before


def test_detect_wants_pictures_and_networks(folder, monkeypatch):
    with pytest.raises(SystemExit):
        run_detect(folder, monkeypatch, folder / "weights")
    with pytest.raises(SystemExit):
        run_detect(folder, monkeypatch, folder / "pictures", "--only", "lost")


def found(label="gate", x=100.0, score=0.9, keypoint=50.0) -> Detection:
    keypoints = np.array([[keypoint, 50.0, 0.9], [keypoint * 7, 0.0, 0.1]])
    return Detection(label, score, np.array([x, 100.0, 200.0, 200.0]), keypoints)


def test_shift_is_the_worst_of_all_points_that_count():
    assert benchmark.shift([], []) == (0.0, 0.0)
    pixels, scores = benchmark.shift(
        [found(), found(x=20.0)], [found(x=20.5, score=0.88), found(x=100.1)]
    )
    assert (pixels, scores) == pytest.approx((0.5, 0.02))
    assert benchmark.shift([found()], [found(keypoint=50.7)])[0] == pytest.approx(0.7)
    assert benchmark.shift([found()], [found("path")])[0] == np.inf


def test_frames_are_timed_at_the_cameras_rate():
    calls = []

    def infer(_picture):
        calls.append(time.perf_counter())
        time.sleep(0.002)

    took = benchmark.paced(SimpleNamespace(infer=infer), [None], rate=50.0, seconds=0.5)
    assert 20 <= len(took) <= 26 and 0.002 <= np.median(took) < 0.015
    assert np.median(np.diff(calls[-len(took) :])) == pytest.approx(0.02, abs=0.004)


class FakeRunner:
    input_shape, dtype, metadata = (1, 3, 640, 640), np.float32, {"names": "{0: 'fire'}"}

    def __init__(self, provider, off):
        self.provider, self.name, self.on_cpu = provider, provider[:4].lower(), Counter()
        self.output = np.array([[[100.0 + off, 200.0, 140.0, 260.0, 0.9, 0.0]]], np.float32)

    def run(self, _x):
        return [self.output]

    def close(self):
        pass


def test_benchmark_tries_every_file_and_option(folder, monkeypatch, capsys):
    tried = []

    def open_runner(path, _device, _shape, _log, options):
        options = options["CUDAExecutionProvider"]
        tried.append((Path(path).name, options["prefer_nhwc"], options["enable_cuda_graph"]))
        if options["enable_cuda_graph"] == "1":
            raise RuntimeError("all the graph nodes have not been assigned to CUDA")
        runner = FakeRunner("CUDAExecutionProvider", 0.5 if "half" in path else 0.0)
        if "half" in path and options["prefer_nhwc"] == "1":  # opens, but does not work
            runner.output[...] = np.nan
        return runner

    monkeypatch.setattr(benchmark, "open_runner", open_runner)
    options = [
        "--networks",
        folder / "models.yaml",
        "--model-dir",
        folder / "weights",
        "--seconds",
        "0.1",
    ]
    options += ["--images", folder / "pictures", "--only", "fire", "lost"]
    assert benchmark.main([str(o) for o in options]) == 0
    files = ("fire.onnx", "fire.half.onnx")
    assert tried == [
        (f, n, g) for f in files for n, g in (("0", "0"), ("0", "1"), ("1", "0"), ("1", "1"))
    ]
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert lines[0] == "fire at 24 Hz:" and len(lines) == 9
    assert sum("refused: all the graph nodes" in line for line in lines) == 4
    assert "refused: its output is not finite" in lines[7]
    # Half a pixel of the network's is a whole one of the picture's
    assert (
        "fire.half.onnx (cuda)" in lines[5]
        and "off by 1.00 px" in lines[5]
        and "2 detections" in lines[5]
    )
    assert "lost: missing" in out.err


def test_a_variant_that_was_not_compared_does_not_look_right(capsys):
    row = {"name": "fire.onnx", "all": np.ones(3), "network": 1.0, "left": 0, "found": [[], []]}
    benchmark.report([row, {**row, "name": "fire.half.onnx"}])
    lines = capsys.readouterr().out.splitlines()
    assert "off by" not in lines[1] and "nothing found to compare" in lines[1]


def test_benchmark_says_what_each_task_costs(folder, capsys):
    config = Config.load(folder / "models.yaml")
    benchmark.loads({"fire.onnx": 0.02, "path.onnx": 0.1}, config, {"front": 24.0, "down": 5.0})
    lines = {line.split(":")[0].strip(): line for line in capsys.readouterr().out.splitlines()}
    assert "48% of the time (front: fire)" in lines["torpedoes"]
    assert "50% of the time (down: path)" in lines["slalom"]
    assert "60% of the time (down: fire, path)" in lines["bins"]
    benchmark.loads({"path.onnx": 0.5}, config, {"front": 24.0, "down": 5.0})
    assert "slalom: only 1 frame in 2.5 (down: path)" in capsys.readouterr().out


@pytest.mark.parametrize("size", [(1280, 1024), (1920, 1080)])
@pytest.mark.parametrize("count", [None, 1, 9])
def test_the_benchmarks_own_picture_takes_any_templates(monkeypatch, tmp_path, size, count):
    if count:  # instead of those there are
        (tmp_path / "templates").mkdir()
        for i in range(count):
            cv2.imwrite(str(tmp_path / "templates" / f"{i}.png"), np.zeros((64, 64, 3), np.uint8))
        monkeypatch.setattr(benchmark, "get_package_share_directory", lambda _: tmp_path)
    picture = benchmark.scene(size)
    assert picture.shape == (size[1], size[0], 3)
    if count:  # each of them three times
        black = (picture.max(axis=2) == 0).astype(np.uint8)
        assert cv2.connectedComponents(black)[0] - 1 == 3 * count
