"""open_runner's provider choice, GPUs first and then the CPU, and PoseDetector's decoding."""

from types import SimpleNamespace

import numpy as np
import pytest

from sub_vision import detector

CUDA = "CUDAExecutionProvider"
MIGRAPHX = "MIGraphXExecutionProvider"
CPU = detector.CPU_PROVIDER
SHAPE = (1, 3, 64, 64)


def fake_onnxruntime(monkeypatch, available, no_start=(), no_kernels=()):
    """ONNX Runtime with these providers: ``no_start`` ones silently stay on the CPU, and
    ``no_kernels`` ones fail their first inference."""

    class Session:
        def __init__(self, _path, _options, providers, enable_fallback):
            assert enable_fallback == 0
            self.provider = CPU if providers[0] in no_start else providers[0]

        def get_providers(self):
            return [self.provider, CPU]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={})

        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=list(SHAPE))]

        def run(self, _outputs, _feed):
            if self.provider in no_kernels:
                raise RuntimeError("no kernel image is available for execution on the device")
            return []

    monkeypatch.setattr(detector.ort, "get_available_providers", lambda: list(available))
    monkeypatch.setattr(detector.ort, "InferenceSession", Session)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model.onnx"
    path.touch()
    return str(path)


def open_on(device, model):
    logged = []
    return detector.open_runner(model, device, SHAPE, logged.append), logged


@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_the_first_gpu_provider_in_preference_order_runs_it(monkeypatch, model, device):
    # conda-forge's x86 CUDA build lists TensorRT first, without TensorRT installed.
    fake_onnxruntime(monkeypatch, ["TensorrtExecutionProvider", MIGRAPHX, CUDA, CPU])
    runner, logged = open_on(device, model)
    assert runner.name == "onnxruntime/cuda"
    assert logged == []


@pytest.mark.parametrize(
    "broken", [{"no_start": [CUDA]}, {"no_kernels": [CUDA]}], ids=["no_start", "no_kernels"]
)
def test_a_gpu_that_cannot_run_it_gives_way_to_the_next(monkeypatch, model, broken):
    fake_onnxruntime(monkeypatch, [CUDA, MIGRAPHX, CPU], **broken)
    runner, _ = open_on("gpu", model)
    assert runner.name == "onnxruntime/migraphx"


@pytest.mark.parametrize(
    "broken", [{"no_start": [CUDA]}, {"no_kernels": [CUDA]}], ids=["no_start", "no_kernels"]
)
def test_auto_falls_back_to_the_cpu_and_says_why(monkeypatch, model, broken):
    fake_onnxruntime(monkeypatch, [CUDA, CPU], **broken)
    runner, logged = open_on("auto", model)
    assert runner.name == "onnxruntime/cpu"
    assert len(logged) == 1 and CUDA in logged[0]


def test_auto_without_a_gpu_provider_uses_the_cpu_quietly(monkeypatch, model):
    fake_onnxruntime(monkeypatch, [CPU])
    runner, logged = open_on("auto", model)
    assert runner.name == "onnxruntime/cpu"
    assert logged == []


@pytest.mark.parametrize(
    ("available", "broken", "reason"),
    [
        ([CUDA, CPU], {"no_kernels": [CUDA]}, "no kernel image"),
        ([CUDA, CPU], {"no_start": [CUDA]}, "did not start"),
        ([CPU], {}, "only has"),
    ],
    ids=["no_kernels", "no_start", "no_provider"],
)
def test_gpu_refuses_the_cpu_and_says_why(monkeypatch, model, available, broken, reason):
    fake_onnxruntime(monkeypatch, available, **broken)
    with pytest.raises(RuntimeError, match=reason):
        open_on("gpu", model)


def test_cpu_never_tries_a_gpu(monkeypatch, model):
    fake_onnxruntime(monkeypatch, [CUDA, CPU], no_kernels=[CUDA])
    runner, logged = open_on("cpu", model)
    assert runner.name == "onnxruntime/cpu"
    assert logged == []


def test_a_missing_model_is_an_error(monkeypatch, tmp_path):
    fake_onnxruntime(monkeypatch, [CPU])
    with pytest.raises(FileNotFoundError):
        open_on("auto", str(tmp_path / "missing.onnx"))


class FakeRunner:
    """A 640x640 one-class pose model with 2 keypoints that finds what ``rows`` says, at 8400
    anchors: each row is cx, cy, w, h, score, then x, y, score per keypoint, in model pixels."""

    name = "fake"
    input_shape = (1, 3, 640, 640)

    def __init__(self, rows):
        self.metadata = {"names": "{0: 'gate'}", "kpt_shape": "[2, 3]"}
        self.output = np.zeros((1, 11, 8400), dtype=np.float32)
        for i, row in enumerate(rows):
            self.output[0, :, i] = row

    def run(self, _blob):
        return [self.output]

    def close(self):
        pass


def test_pose_detections_come_back_in_image_pixels_best_first():
    # A 1280x720 image letterboxes at half scale, 140 px down
    found = detector.PoseDetector(
        FakeRunner(
            [
                [100, 240, 40, 20, 0.6, 90, 235, 0.9, 110, 245, 0.2],
                [400, 400, 40, 20, 0.9, 400, 400, 1.0, 410, 400, 1.0],
                [500, 500, 40, 20, 0.1, 0, 0, 0, 0, 0, 0],
            ]
        ),
        conf_threshold=0.5,
    ).infer(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert [d.score for d in found] == pytest.approx([0.9, 0.6])
    np.testing.assert_allclose(found[1].box, [160, 180, 240, 220])
    np.testing.assert_allclose(found[1].keypoints, [[180, 190, 0.9], [220, 210, 0.2]])


def test_overlapping_detections_are_one():
    row = [100, 240, 40, 20, 0.6, 0, 0, 0, 0, 0, 0]
    shifted = [101, 240, 40, 20, 0.7, 0, 0, 0, 0, 0, 0]
    found = detector.PoseDetector(FakeRunner([row, shifted]), 0.5).infer(
        np.zeros((640, 640, 3), dtype=np.uint8)
    )
    assert len(found) == 1 and found[0].score == pytest.approx(0.7)
