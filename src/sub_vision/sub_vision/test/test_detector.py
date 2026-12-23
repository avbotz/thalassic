"""open_runner's provider choice, GPUs first and then the CPU, and Detector's decoding."""

from types import SimpleNamespace

import numpy as np
import pytest
from onnxruntime.datasets import get_example

from sub_vision import detector
from sub_vision.detection import KEYPOINTS
from sub_vision.detector import Class, Detector, Picture

CUDA = "CUDAExecutionProvider"
MIGRAPHX = "MIGraphXExecutionProvider"
CPU = detector.CPU_PROVIDER
SHAPE = (1, 3, 64, 64)


def fake_onnxruntime(
    monkeypatch, available, no_start=(), no_kernels=(), left_to_cpu=(), shape=SHAPE
):
    """ONNX Runtime with these providers: ``no_start`` ones silently stay on the CPU,
    ``no_kernels`` ones fail their first inference, and GPUs leave ``left_to_cpu`` operators to the
    CPU. Returns the options each session was opened with, by provider."""
    opened = {}

    class Session:
        def __init__(self, _path, _options, providers, enable_fallback):
            assert enable_fallback == 0
            wanted, options = providers[0], {}
            if isinstance(wanted, tuple):
                wanted, options = wanted
            opened[wanted] = options
            self.provider = CPU if wanted in no_start else wanted

        def get_providers(self):
            return [self.provider, CPU]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={})

        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=list(shape), type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="output0", shape=[1, 300, 6], type="tensor(float)")]

        def get_provider_graph_assignment_info(self):
            def part(provider, *operators):
                nodes = [SimpleNamespace(op_type=op) for op in operators]
                return SimpleNamespace(ep_name=provider, get_nodes=lambda: nodes)

            return [part(self.provider, "Conv"), *(part(CPU, op) for op in left_to_cpu)]

        def run(self, _outputs, _feed):
            if self.provider in no_kernels:
                raise RuntimeError("no kernel image is available for execution on the device")
            return []

    monkeypatch.setattr(detector.ort, "get_available_providers", lambda: list(available))
    monkeypatch.setattr(detector.ort, "InferenceSession", Session)
    monkeypatch.setattr(detector, "BUFFERS", {})  # tested on the real one below
    return opened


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


def test_each_provider_gets_its_own_options(monkeypatch, model):
    opened = fake_onnxruntime(monkeypatch, [CUDA, CPU], no_kernels=[CUDA])
    detector.open_runner(model, "auto", SHAPE, print, {CUDA: {"prefer_nhwc": "1"}})
    assert opened == {CUDA: {"prefer_nhwc": "1"}, CPU: {}}


def test_operators_a_gpu_leaves_to_the_cpu_are_counted(monkeypatch, model):
    fake_onnxruntime(monkeypatch, [CUDA, CPU], left_to_cpu=["TopK", "Mod", "TopK"])
    assert open_on("gpu", model)[0].on_cpu == {"TopK": 2, "Mod": 1}
    assert not open_on("cpu", model)[0].on_cpu


@pytest.mark.parametrize(
    "shape, taken",
    [
        (("batch", 3, "height", "width"), SHAPE),
        ((None, 3, 96, 160), (1, 3, 96, 160)),  # only as many images as one likes
        ((1, 96, 160, 3), (1, 96, 160, 3)),
    ],
)
def test_dimensions_that_a_file_leaves_open_are_filled_in(monkeypatch, model, shape, taken):
    fake_onnxruntime(monkeypatch, [CPU], shape=shape)
    assert open_on("cpu", model)[0].input_shape == taken


def test_fixed_buffers_give_what_a_plain_run_does(monkeypatch):
    """What CUDA runs with, here with ONNX Runtime's own memory on the CPU."""
    path = get_example("mul_1.onnx")
    plain = detector.Runner(path, CPU, ())
    monkeypatch.setattr(detector, "BUFFERS", {CPU: "cpu"})
    bound = detector.Runner(path, CPU, ())
    for i in (1, 2):
        x = np.full(bound.input_shape, i, dtype=bound.dtype)
        np.testing.assert_array_equal(bound.run(x)[0], plain.run(x)[0])


class FakeRunner:
    """A network whose output for any image is ``output``, one row for each detection: columns if
    it is raw, at 8400 anchors."""

    name = "fake"

    def __init__(self, rows, raw, shape=(1, 3, 640, 640), dtype=np.float32, **metadata):
        self.input_shape, self.dtype = shape, dtype
        self.metadata = {key: str(value) for key, value in metadata.items()}
        rows = np.array(rows, dtype=np.float32)
        self.output = rows[None]
        if raw:
            self.output = np.zeros((1, rows.shape[1], 8400), dtype=np.float32)
            self.output[0, :, : len(rows)] = rows.T

    def run(self, blob):
        assert blob.shape == self.input_shape and blob.dtype == self.dtype
        self.blob = blob
        return [self.output]


GATE = Class("gate", "gate", 0.5)
FIRE, CIRCLE, OTHER = (
    Class("fire", "fire", 0.5),
    Class("circle", "opening", 0.8),
    Class("x", None, 0.1),
)
IMAGE = np.zeros((720, 1280, 3), dtype=np.uint8)  # letterboxes at half scale, 140 px down
KEYPOINTS_IN = np.tile([90.0, 235.0, 0.9], (12, 1)) + np.arange(12)[:, None] * (1.0, 2.0, 0.0)
KEYPOINTS_OUT = np.tile([180.0, 190.0, 0.9], (12, 1)) + np.arange(12)[:, None] * (2.0, 4.0, 0.0)


@pytest.mark.parametrize("raw", [True, False], ids=["raw", "end_to_end"])
def test_pose_detections_come_back_in_image_pixels_best_first(raw):
    k = KEYPOINTS_IN.ravel()
    if raw:  # cx, cy, w, h, score per class
        rows = [
            [100, 240, 40, 20, 0.6, *k],
            [400, 400, 40, 20, 0.9, *k],
            [500, 500, 40, 20, 0.1, *k],
        ]
    else:  # x1, y1, x2, y2, score, class
        rows = [
            [380, 390, 420, 410, 0.9, 0, *k],
            [80, 230, 120, 250, 0.6, 0, *k],
            [480, 490, 520, 510, 0.1, 0, *k],
        ]
    runner = FakeRunner(rows, raw, names={0: "gate"}, task="pose", kpt_shape=[12, 3])
    found = Detector(runner, [GATE], keypoints=True).infer(Picture(IMAGE))
    assert [d.score for d in found] == pytest.approx([0.9, 0.6])
    assert [d.label for d in found] == ["gate", "gate"]
    np.testing.assert_allclose(found[1].box, [160, 180, 240, 220])
    np.testing.assert_allclose(found[1].keypoints, KEYPOINTS_OUT, rtol=1e-6)


@pytest.mark.parametrize("task, extra", [("detect", 0), ("segment", 32)])
@pytest.mark.parametrize("raw", [True, False], ids=["raw", "end_to_end"])
def test_each_class_has_its_label_and_threshold(raw, task, extra):
    mask = [0.5] * extra
    if raw:
        rows = [
            [100, 240, 40, 20, 0.6, 0.1, 0.2, *mask],
            [300, 240, 40, 20, 0.1, 0.7, 0.0, *mask],  # not enough for a circle
            [400, 240, 40, 20, 0.1, 0.9, 0.0, *mask],
            [500, 240, 40, 20, 0.1, 0.1, 0.9, *mask],  # ignored
        ]
    else:
        rows = [
            [380, 230, 420, 250, 0.9, 1, *mask],
            [480, 230, 520, 250, 0.9, 2, *mask],
            [280, 230, 320, 250, 0.7, 1, *mask],
            [80, 230, 120, 250, 0.6, 0, *mask],
        ]
    names = {0: "fire", 1: "circle", 2: "x"}
    found = Detector(FakeRunner(rows, raw, names=names, task=task), [FIRE, CIRCLE, OTHER]).infer(
        Picture(IMAGE)
    )
    assert [(d.label, round(d.score, 3)) for d in found] == [("opening", 0.9), ("fire", 0.6)]
    np.testing.assert_allclose([d.box for d in found], [[760, 180, 840, 220], [160, 180, 240, 220]])
    assert found[0].keypoints is None


def test_a_box_grows_to_what_its_label_means():
    """torp.onnx's box is around the hole, an opening's around the ring."""
    runner = FakeRunner([[300, 300, 340, 320, 0.9, 0]], False, names={0: "hole"})
    network = Detector(runner, [Class("hole", "opening", 0.5, 1.5)])
    [found] = network.infer(Picture(np.zeros((640, 640, 3), np.uint8)))
    np.testing.assert_allclose(found.box, [290, 295, 350, 325])


def test_overlapping_detections_of_a_class_are_one():
    rows = [
        [100, 240, 40, 20, 0.6, 0.0],
        [101, 240, 40, 20, 0.7, 0.0],
        [100, 240, 40, 20, 0.0, 0.9],
    ]
    runner = FakeRunner(rows, True, names={0: "fire", 1: "circle"})
    found = Detector(runner, [FIRE, CIRCLE]).infer(Picture(IMAGE))
    assert [(d.label, round(d.score, 3)) for d in found] == [("opening", 0.9), ("fire", 0.7)]


@pytest.mark.parametrize("raw", [True, False], ids=["raw", "end_to_end"])
def test_output_that_is_no_number_is_not_the_same_as_nothing_found(raw):
    """A failing GPU does not have to say so."""
    runner = FakeRunner([[100, 240, 140, 260, 0.9, 0]], raw, names={0: "a", 1: "b"})
    network = Detector(runner, [Class("a", "fire", 0.5), Class("b", "blood", 0.5)])
    runner.output = np.full_like(runner.output, np.nan)
    with pytest.raises(RuntimeError, match="not finite"):
        network.infer(Picture(IMAGE))


def test_networks_with_the_same_input_share_it():
    rows, names = [[100, 200, 120, 210, 0.9, 0]], {0: "fire"}
    first, second = (FakeRunner(rows, False, names=names) for _ in range(2))
    other = FakeRunner(rows, False, (1, 3, 544, 960), names=names)
    picture = Picture(IMAGE)
    for runner in (first, second, other):
        Detector(runner, [FIRE]).infer(picture)
    assert first.blob is second.blob and other.blob is not first.blob


def test_an_image_without_detections():
    for raw in (True, False):
        runner = FakeRunner(np.zeros((3, 5 if raw else 6)), raw, names={0: "fire"})
        assert Detector(runner, [FIRE]).infer(Picture(IMAGE)) == []


@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((1, 3, 544, 960), np.float32),
        ((1, 3, 544, 960), np.float16),
        ((1, 544, 960, 3), np.float32),
        ((1, 544, 960, 3), np.uint8),
        ((1, 3, 544, 960), np.uint8),
    ],
)
def test_inputs_of_any_shape_and_type(shape, dtype):
    """1920x1080 is 960x540 there, 2 px down."""
    runner = FakeRunner([[100, 102, 200, 202, 0.9, 0]], False, shape, dtype, names={0: "fire"})
    network = Detector(runner, [FIRE])
    assert network.input_size == (960, 544)
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    image[:, :] = (0, 51, 255)  # BGR: the network wants RGB, 0 to 1 unless its graph scales
    [found] = network.infer(Picture(image))
    np.testing.assert_allclose(found.box, [200, 200, 400, 400])
    middle = runner.blob[0, :, 270, 480] if shape[1] == 3 else runner.blob[0, 270, 480]
    np.testing.assert_allclose(
        middle, np.array([255, 51, 0]) / (1 if dtype == np.uint8 else 255), atol=1e-3
    )


@pytest.mark.parametrize("size", [(1920, 1080), (1921, 1081), (2560, 1440), (3840, 2160)])
def test_shrinking_keeps_places_and_thin_lines(size):
    """A pole of a pixel's width at any column leaves a trace, and at its place."""
    for column in range(900, 906):
        image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        image[:, column] = 255
        padded, gain, (left, top) = detector.letterbox(image, (640, 640))
        assert padded.shape == (640, 640, 3)
        row = padded[320, :, 0].astype(float)
        assert row.sum() > 150 * gain  # of 255 on average
        at = (row * (np.arange(640) + 0.5)).sum() / row.sum()
        assert (at - left) / gain == pytest.approx(column + 0.5, abs=0.6 / gain)
        assert (padded[:top] == 114).all() and (padded[top:320, 5] == 0).all()


def test_parts_and_shrunk_images_give_the_cameras_pixels():
    rows = [[100, 200, 120, 210, 0.9, 0]]
    network = Detector(FakeRunner(rows, False, names={0: "fire"}), [FIRE])
    part = np.zeros((640, 640, 3), dtype=np.uint8)
    np.testing.assert_allclose(
        network.infer(Picture(part, (1000, 300)))[0].box, [1100, 500, 1120, 510]
    )
    magnified = np.zeros((320, 320, 3), dtype=np.uint8)
    np.testing.assert_allclose(
        network.infer(Picture(magnified, (1000, 300)))[0].box, [1050, 400, 1060, 405]
    )
    half = np.zeros((360, 640, 3), dtype=np.uint8)  # of 1280x720
    np.testing.assert_allclose(network.infer(Picture(half, scale=2))[0].box, [200, 120, 240, 140])


@pytest.mark.parametrize(
    "output, metadata, classes, keypoints, says",
    [
        (
            (1, 300, 6),
            {"names": {0: "flame"}},
            [FIRE],
            False,
            "classes are ['flame'], not ['fire']",
        ),
        ((1, 300, 6), {"names": {0: "fire", 1: "x"}}, [FIRE], False, "['fire', 'x']"),
        ((1, 300, 7), {"names": {0: "fire"}}, [FIRE], False, "output is (1, 300, 7)"),
        ((1, 300, 6), {"names": {0: "fire"}, "task": "classify"}, [FIRE], False, "classify"),
        ((1, 300, 6), {"names": {0: "gate"}}, [GATE], True, "without keypoints"),
        (
            (1, 300, 18),
            {"names": {0: "gate"}, "task": "pose", "kpt_shape": [4, 3]},
            [GATE],
            True,
            "4 keypoints of 'gate' are not gate's 12",
        ),
        (
            (1, 300, 42),
            {
                "names": {0: "gate"},
                "task": "pose",
                "kpt_shape": [12, 3],
                "kpt_names": {0: ["upper_right", "upper_left", *KEYPOINTS["gate"][2:]]},
            },
            [GATE],
            True,
            "upper_right (not upper_left)",
        ),
    ],
)
def test_another_model_than_described_is_refused(output, metadata, classes, keypoints, says):
    runner = FakeRunner(np.zeros(output[1:]), False, **metadata)
    with pytest.raises(ValueError) as error:
        Detector(runner, classes, keypoints)
    assert says in str(error.value)


def test_a_model_of_several_props_pads_their_keypoints():
    k = np.arange(36.0)
    rows = [[380, 390, 420, 410, 0.9, 1, *k], [80, 230, 120, 250, 0.6, 2, *k]]
    names = {0: "gate", 1: "path", 2: "circle"}
    kpt_names = {0: KEYPOINTS["gate"], 1: [*KEYPOINTS["path"], *["unused"] * 8]}
    runner = FakeRunner(
        rows, False, names=names, task="pose", kpt_shape=[12, 3], kpt_names=kpt_names
    )
    classes = [GATE, Class("path", "path", 0.5), Class("circle", "opening", 0.5)]
    path, opening = Detector(runner, classes, keypoints=True).infer(
        Picture(np.zeros((640, 640, 3), np.uint8))
    )
    np.testing.assert_allclose(path.keypoints, k[:12].reshape(4, 3))
    assert opening.keypoints is None
