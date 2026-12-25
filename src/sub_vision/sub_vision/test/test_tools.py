"""ros2 run sub_vision detect and benchmark, with stand-ins for the networks."""

import json
import time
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
        self.spec, self.name, self.provider = spec, Path(spec.file).stem, "fake"
        self.input_size, self.cost = (640, 640), 0.01

    def close(self):
        pass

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


def test_frames_are_timed_at_the_cameras_rate():
    calls = []

    def infer(_picture):
        calls.append(time.perf_counter())
        time.sleep(0.002)

    took = benchmark.paced(SimpleNamespace(infer=infer), [None], rate=50.0, seconds=0.5)
    assert 20 <= len(took) <= 26 and 0.002 <= np.median(took) < 0.015
    assert np.median(np.diff(calls[-len(took) :])) == pytest.approx(0.02, abs=0.004)


def test_benchmark_times_every_file(folder, monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "Network", FakeNetwork)
    options = ["--networks", folder / "models.yaml", "--model-dir", folder / "weights"]
    options += ["--seconds", 0.1, "--images", folder / "pictures", "--only", "fire", "lost"]
    assert benchmark.main([str(o) for o in options]) == 0
    out = capsys.readouterr()
    names = [line.split()[0] for line in out.out.splitlines()]
    assert names == ["fire", "fire.onnx", "fire.half.onnx"] and "lost: missing" in out.err


def test_benchmark_says_what_each_task_costs(folder, capsys):
    config = Config.load(folder / "models.yaml")
    benchmark.loads({"fire.onnx": 0.02, "path.onnx": 0.1}, config, {"front": 24.0, "down": 5.0})
    lines = {line.split(":")[0].strip(): line for line in capsys.readouterr().out.splitlines()}
    assert "48% of the time (front: fire)" in lines["torpedoes"]
    assert "50% of the time (down: path)" in lines["slalom"]
    assert "60% of the time (down: fire, path)" in lines["bins"]
    benchmark.loads({"path.onnx": 0.5}, config, {"front": 24.0, "down": 5.0})
    assert "slalom: only 1 frame in 2.5 (down: path)" in capsys.readouterr().out
