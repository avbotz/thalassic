"""``ros2 run sub_vision detect`` and ``benchmark``, with networks that find what a picture says."""

import json

import cv2
import networks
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
providers: {CUDAExecutionProvider: {prefer_nhwc: 0}}
"""
BOX = [600.0, 300.0, 700.0, 420.0]


@pytest.fixture
def run(tmp_path):
    """Runs one of the two with files of its own, and returns its exit code."""
    config, weights, pictures = (tmp_path / name for name in ("models.yaml", "weights", "pictures"))
    config.write_text(CONFIG)
    weights.mkdir()
    pictures.mkdir()
    fire, path, _ = Config.load(config).networks
    networks.save(weights / fire.file, fire)
    networks.save(weights / path.file, path)
    networks.save(weights / "fire.half.onnx", fire)
    image = np.full((720, 1280, 3), 60, np.uint8)
    networks.write(image, [Detection("fire", 0.9, np.array(BOX))])
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(pictures / name), image[..., ::-1])
    (pictures / "notes.txt").write_text("no picture")

    def run(tool, *arguments) -> int:
        options = ["--networks", config, "--model-dir", weights, "--device", "cpu"]
        return tool.main([str(argument) for argument in (*arguments, *options)])

    run.pictures, run.out = pictures, tmp_path / "out"
    return run


def test_detect_draws_and_lists_what_it_finds(run, capsys):
    (run.pictures / "c.jpg").write_text("broken")
    assert run(detect, run.pictures, "--out", run.out) == 1  # as one of them was
    said = capsys.readouterr()
    assert "c.jpg: not a picture" in said.err and "lost.onnx" in said.err
    assert said.out.splitlines()[-1].startswith("In all: {'fire': 2}")
    seen = json.loads((run.out / "detections.json").read_text())
    assert list(seen) == ["a.png", "b.png"]
    [found] = seen["a.png"]
    assert (found["label"], found["score"]) == ("fire", 0.9)
    np.testing.assert_allclose(found["box"], BOX, atol=0.2)
    before, after = (cv2.imread(str(folder / "a.png")) for folder in (run.pictures, run.out))
    changed = np.argwhere((before != after).any(axis=2))[:, ::-1]
    assert (changed.min(axis=0) >= (598, 268)).all() and (changed.max(axis=0) <= (760, 422)).all()


def test_detect_looks_with_the_networks_of_the_camera_and_those_named(run):
    a = run.pictures / "a.png"
    assert run(detect, a, "--out", run.out, "--camera", "down", "--only", "path") == 0
    assert json.loads((run.out / "detections.json").read_text()) == {"a.png": []}


@pytest.mark.parametrize("wrong", ["its own folder", "no pictures", "no networks"])
def test_detect_refuses_what_makes_no_sense(run, wrong):
    before = (run.pictures / "a.png").read_bytes()
    arguments = {
        "its own folder": (run.pictures, "--out", run.pictures),
        "no pictures": (run.pictures / "notes.txt", "--out", run.out),
        "no networks": (run.pictures, "--out", run.out, "--only", "lost"),
    }[wrong]
    with pytest.raises(SystemExit):
        run(detect, *arguments)
    assert (run.pictures / "a.png").read_bytes() == before


def test_benchmark_times_every_file_of_a_network(run, capsys):
    options = ("--seconds", 0.1, "--images", run.pictures, "--only", "fire", "lost")
    assert run(benchmark, *options) == 0
    said = capsys.readouterr()
    assert [line.split()[0] for line in said.out.splitlines()] == [
        "fire",
        "fire.onnx",
        "fire.half.onnx",
    ]
    assert "lost: missing" in said.err


def test_benchmark_says_what_share_of_the_time_each_task_takes(run, tmp_path, capsys):
    config = Config.load(tmp_path / "models.yaml")
    benchmark.loads({"fire.onnx": 0.02, "path.onnx": 0.1}, config, {"front": 24.0, "down": 5.0})
    said = {line.split(":")[0].strip(): line for line in capsys.readouterr().out.splitlines()}
    assert "48% of the time (front: fire)" in said["torpedoes"]
    assert "60% of the time (down: fire, path)" in said["bins"]
    benchmark.loads({"path.onnx": 0.5}, config, {"front": 24.0, "down": 5.0})
    assert "slalom: only 1 frame in 2.5 (down: path)" in capsys.readouterr().out
