"""From a picture to the detections of all networks that look at it, whole or closer; the entries of
models.yaml; and the released networks themselves."""

import itertools
import tomllib
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import networks
import numpy as np
import pytest
import yaml
from networks import CUDA, Gpu
from pool import GAME, Camera

from sub_vision import detector, look, models
from sub_vision.crops import Region
from sub_vision.detection import KEYPOINTS, Detection
from sub_vision.detector import CPU_PROVIDER, Class, Detector, Picture
from sub_vision.models import Config, Network, Spec
from sub_vision.schedule import Look, Schedule

PACKAGE = Path(__file__).resolve().parents[1]
SHIPPED = PACKAGE / "config" / "models.yaml"
WEIGHTS = PACKAGE.parents[2] / "weights"
# What things are painted in [RGB], by the label that they have
PAINT = {"fire": (250, 0, 0), "blood": (0, 0, 250), "opening": (0, 250, 0), "sos": (250, 250, 0)}
NAMES = tuple(PAINT)


class Painted:
    """A network's file that finds what is painted, and says so as Ultralytics' models do: ``raw``
    or end to end, for an input of any shape and type."""

    def __init__(self, shape=(1, 3, 640, 640), dtype=np.float32, raw=False, task="detect"):
        self.input_shape, self.dtype, self.raw, self.extra = shape, dtype, raw, 0
        self.metadata = {"names": str(dict(enumerate(NAMES))), "task": task}
        if task == "segment":
            self.extra = 32
        elif task == "pose":
            self.extra = 12
            self.metadata["kpt_shape"] = "[4, 3]"

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        assert blob.shape == self.input_shape and blob.dtype == self.dtype
        image = blob[0] if blob.shape[-1] == 3 else blob[0].transpose(1, 2, 0)
        image = image.astype(np.float32) * (1.0 if self.dtype == np.uint8 else 255.0)
        rows = []
        for number, colour in enumerate(PAINT.values()):
            mask = (np.abs(image - colour) < 60).all(axis=2).astype(np.uint8)
            _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
            for x, y, w, h, area in boxes[1:]:
                if area > 8:
                    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                    points = np.column_stack([corners, np.full(4, 0.7)]).ravel()
                    extra = points if self.extra == 12 else np.full(self.extra, 0.5)
                    rows.append((x, y, x + w, y + h, 0.9, number, *extra))
        found = np.array(rows, dtype=np.float32).reshape(-1, 6 + self.extra)
        if not self.raw:
            return [np.pad(found, ((0, 9), (0, 0)))[None]]
        # Every one twice, the worse one a little aside; and noise that is below any threshold
        out = np.zeros((1, 4 + len(NAMES) + self.extra, 300), dtype=np.float32)
        out[0, 4 : 4 + len(NAMES)] = 0.05
        for i, row in enumerate([*found, *(found - np.eye(1, 6 + self.extra, 4) * 0.2)]):
            size = row[2:4] - row[:2]
            out[0, :4, i] = *(row[:2] + row[2:4]) / 2 + (i >= len(found)), *size
            out[0, 4 + int(row[5]), i], out[0, 4 + len(NAMES) :, i] = row[4], row[6:]
        return [out]


def network(runner=None, labels=NAMES, keypoints=False, grow=1.0):
    """As a Network has it."""
    classes = [Class(name, name if name in labels else None, 0.5, grow) for name in NAMES]
    found = Detector(runner or Painted(), classes, keypoints)
    spec = Spec("painted.onnx", ("front",), tuple(classes))
    return SimpleNamespace(infer=found.infer, spec=spec, input_size=found.input_size)


def paint_on(image: np.ndarray, things: list[tuple[str, tuple]]) -> None:
    for label, (x1, y1, x2, y2) in things:
        image[y1:y2, x1:x2] = PAINT[label][::-1]


def detect(image: np.ndarray, looks: list[Look], labels=NAMES):
    camera = Camera("front")
    camera.size = image.shape[1::-1]
    view = camera.view(np.array([0.0, 0.0, -1.0, 0.0]))
    return look.detect(view, image, looks, frozenset(labels), GAME, None)


FORMATS = {
    "raw": Painted(raw=True),
    "raw, with masks": Painted(raw=True, task="segment"),
    "end to end": Painted(),
    "end to end, with masks": Painted(task="segment"),
    "half precision, wide": Painted((1, 3, 544, 960), np.float16),
    "bytes, channels last": Painted((1, 544, 960, 3), np.uint8, raw=True),
}


@pytest.mark.parametrize(
    ("kind", "size"), zip(FORMATS, itertools.cycle([(1920, 1080), (1281, 1023), (640, 480)]))
)
def test_things_are_found_where_they_are_in_the_picture(kind, size):
    """By any kind of network, in the whole of it or in a part."""
    random, image = np.random.default_rng(3), np.full((*size[::-1], 3), 90, np.uint8)
    things = []
    for i, label in enumerate(NAMES * 2):
        # In a grid, so that they are apart
        corner = np.array([i % 4, i // 4]) * size / (4, 2) + random.uniform(10, 40, 2)
        box = np.array([*corner, *corner + random.uniform(40, 90, 2)]).round().astype(int)
        things.append((label, tuple(box)))
    paint_on(image, things)
    eyes = network(FORMATS[kind])
    part = Region(size[0] // 5, size[1] // 5, size[0] * 2 // 3, size[1] * 2 // 3)
    pixel = max(size[0] / eyes.input_size[0], size[1] / eyes.input_size[1], 1.0)
    found, looked_for, errors = detect(image, [Look(eyes), Look(eyes, part, "gate")])
    assert not errors and looked_for == set(NAMES) and len(found) == len(things)
    for label, box in things:
        off = [np.abs(d.box - box).max() for d in found if d.label == label]
        assert min(off) < 1.5 * pixel, label
    # A part alone shows what is whole in it, and does not count as having looked for anything
    x, y, right, bottom = part.x, part.y, part.x + part.width, part.y + part.height
    inside = [
        b
        for _, b in things
        if x + 8 < b[0] and y + 8 < b[1] and b[2] < right - 8 and b[3] < bottom - 8
    ]
    found, looked_for, _ = detect(image, [Look(eyes, part, "gate")])
    assert not looked_for and len(inside) <= len(found) <= len(inside) + 2
    for d in found:
        assert min(np.abs(d.box - box).max() for _, box in things) < 1.5 * pixel


def test_keypoints_come_back_in_the_pictures_pixels_and_boxes_as_large_as_the_label_means():
    image = np.full((720, 1280, 3), 90, np.uint8)
    paint_on(image, [("fire", (300, 200, 400, 260))])
    [found] = detect(image, [Look(network(Painted(task="pose"), keypoints=True, grow=1.5))])[0]
    np.testing.assert_allclose(found.box, (275, 185, 425, 275), atol=2.5)
    corners = [(300, 200, 0.7), (400, 200, 0.7), (400, 260, 0.7), (300, 260, 0.7)]
    np.testing.assert_allclose(found.keypoints, corners, atol=2.0)


def test_what_two_networks_say_of_one_thing_is_one_detection():
    """The likelier label, with the box of whoever looked closer. What means nothing to the camera
    is left out. Networks that fail do not stop the others, nor does one whose GPU does not say so:
    that would pass for having found nothing."""
    image = np.full((1080, 1920, 3), 90, np.uint8)
    paint_on(image, [("fire", (900, 500, 961, 561)), ("sos", (300, 300, 400, 400))])
    eyes, broken, silent = network(), network(labels=("blood",)), Painted()
    broken.infer = lambda _: 1 / 0
    no_numbers = network(silent)
    silent.run = lambda _: [np.full((1, 9, 6), np.nan, np.float32)]
    unsure = network()
    unsure.infer = lambda picture: [
        replace(d, label="blood", score=0.6) for d in eyes.infer(picture) if d.label == "fire"
    ]
    closer = Region(700, 300, 640, 640)
    looks = [Look(unsure), Look(eyes), Look(eyes, closer, "gate"), Look(broken), Look(no_numbers)]
    [found], looked_for, errors = detect(image, looks, ("fire", "blood"))
    assert found.label == "fire"
    assert isinstance(errors[0], ZeroDivisionError) and "not finite" in str(errors[1])
    np.testing.assert_array_equal(found.box, (900, 500, 961, 561))
    assert looked_for == {"fire", "blood"}
    assert detect(image, [Look(no_numbers)])[1] == frozenset()


def test_a_network_that_sees_a_thing_everywhere_does_not_drown_the_rest():
    image = np.full((1080, 1920, 3), 90, np.uint8)
    corners = [(x, y) for x in range(20, 1700, 90) for y in range(20, 1000, 90)]
    paint_on(image, [("fire", (x, y, x + 45, y + 45)) for x, y in corners])
    paint_on(image, [("blood", (1800, 500, 1860, 560))])
    found, looked_for, _ = detect(image, [Look(network())])
    assert Counter(d.label for d in found) == {"fire": look.MOST, "blood": 1}
    assert "fire" not in looked_for  # which ones are missing nobody can say


# --- models.yaml


def test_the_shipped_networks_have_weights_and_name_props_of_the_game():
    config = Config.load(SHIPPED)
    manifest = tomllib.loads((WEIGHTS / "manifest.toml").read_text())
    assert {spec.file for spec in config.networks} <= set(manifest)
    stand_ins = [SimpleNamespace(name=s.file, spec=s, cost=0.01) for s in config.networks]
    schedule = Schedule(stand_ins, GAME)
    schedule.focus_on(["gate", "bin_*"])
    assert schedule.needed("front") and schedule.needed("down")


@pytest.mark.parametrize("spec", Config.load(SHIPPED).networks, ids=lambda spec: spec.file)
def test_a_released_network_is_what_its_entry_says(monkeypatch, spec):
    """Another one is refused, but first on the vehicle, which then has no vision."""
    if not (WEIGHTS / spec.file).is_file():
        pytest.skip("not here: pixi run fetch-weights")
    monkeypatch.setattr(models, "WARM_UP_RUNS", 1)
    network = Network(spec, WEIGHTS, "cpu", {}, lambda _: None)
    try:
        assert network.infer(Picture(np.zeros((48, 64, 3), np.uint8))) == []
    finally:
        network.close()


ENTRY = {"file": "a.onnx", "cameras": ["front"], "classes": [["fire", "fire", 0.5]]}
WRONG_ENTRIES = {
    "cameras must be among": {"cameras": ["back"]},
    "no such labels: ['flame']": {"classes": [["fire", "flame", 0.5]]},
    "every class is ignored": {"classes": [["fire", None, 0.5]]},
    "fire's threshold 1.5": {"classes": [["fire", "fire", 1.5]]},
    "fire cannot be 12 times its box": {"classes": [["fire", "fire", 0.5, 12]]},
    "spans must be positive": {"spans": {"gate": 0.0}},
    "zoom at least 1": {"zoom": 0.5},
    "colour": {"colour": "red"},
}


@pytest.mark.parametrize("says", WRONG_ENTRIES)
def test_a_wrong_entry_is_refused_by_name(tmp_path, says):
    path = tmp_path / "models.yaml"
    entry = {**ENTRY, **WRONG_ENTRIES[says]}
    path.write_text(yaml.safe_dump({"networks": [entry], "providers": {}}))
    with pytest.raises(ValueError) as error:
        Config.load(path)
    assert says in str(error.value) and str(path) in str(error.value)


FIRE, GATE = Class("fire", "fire", 0.5), Class("gate", "gate", 0.5)
POSE = {"names": "{0: 'gate'}", "task": "pose"}
MIRRORED = ["upper_right", "upper_left", *KEYPOINTS["gate"][2:]]
OTHER_MODELS = {
    "['flame'], not ['fire']": ((1, 9, 6), {"names": "{0: 'flame'}"}, FIRE),
    "output is (1, 9, 7)": ((1, 9, 7), {"names": "{0: 'fire'}"}, FIRE),
    "classify model": ((1, 9, 6), {"names": "{0: 'fire'}", "task": "classify"}, FIRE),
    "without keypoints": ((1, 9, 6), {"names": "{0: 'gate'}"}, GATE),
    "not gate's 12": ((1, 9, 18), POSE | {"kpt_shape": "[4, 3]"}, GATE),
    "upper_right (not upper_left)": (
        (1, 9, 42), POSE | {"kpt_shape": "[12, 3]", "kpt_names": str({0: MIRRORED})}, GATE,
    ),
}  # fmt: skip


@pytest.mark.parametrize("says", OTHER_MODELS)
def test_another_model_than_its_entry_describes_is_refused(monkeypatch, says):
    output, metadata, wanted = OTHER_MODELS[says]
    runner = SimpleNamespace(
        metadata=metadata,
        input_shape=(1, 3, 64, 64),
        dtype=np.float32,
        on_cpu={},
        run=lambda _: [np.zeros(output, np.float32)],
    )
    monkeypatch.setattr(detector, "open_runner", lambda *_: runner)
    with pytest.raises(ValueError, match=r"a\.onnx is not what models\.yaml says") as error:
        Network(Spec("a.onnx", ("front",), (wanted,), wanted is GATE), WEIGHTS, "cpu", {}, print)
    assert says in str(error.value)


# --- What runs them

SAVED = Spec("saved.onnx", ("front",), (FIRE,))


@pytest.mark.parametrize(
    ("device", "gpu", "runs_on", "degraded", "says"),
    [
        ("auto", {}, CUDA, False, ""),
        ("cpu", {}, CPU_PROVIDER, False, ""),
        ("auto", {"exists": False}, CPU_PROVIDER, False, ""),
        ("gpu", {"exists": False}, CPU_PROVIDER, True, "only has"),
        ("gpu", {"opens": False}, CPU_PROVIDER, True, "no kernel image"),
        ("auto", {"works": False}, CPU_PROVIDER, False, "CUDA error 999"),
    ],
)
def test_the_gpu_runs_a_network_if_it_can_and_else_it_says_why(
    monkeypatch, tmp_path, device, gpu, runs_on, degraded, says
):
    monkeypatch.setattr(models, "WARM_UP_RUNS", 1)
    gpu = Gpu(monkeypatch, **gpu)
    networks.save(tmp_path / SAVED.file, SAVED)
    network = Network(SAVED, tmp_path, device, {}, lambda _: None)
    assert (gpu.opened[-1], network.degraded) == (runs_on, degraded)
    assert says in network.problem and bool(says) == bool(network.problem)
    assert network.infer(Picture(np.zeros((48, 64, 3), np.uint8))) == []


def test_a_good_picture_starts_the_count_of_failures_in_a_row_again(monkeypatch, tmp_path):
    """While it stays where it was opened."""
    monkeypatch.setattr(models, "WARM_UP_RUNS", 1)
    gpu, picture = Gpu(monkeypatch), Picture(np.zeros((48, 64, 3), np.uint8))
    networks.save(tmp_path / SAVED.file, SAVED)
    network = Network(SAVED, tmp_path, "auto", {}, lambda _: None)
    gpu.works = False
    for times in range(1, models.MAX_FAILURES_IN_A_ROW + 1):
        with pytest.raises(RuntimeError, match="999"):
            network.infer(picture)
        assert network.failures_in_a_row == times and "999" in network.error
    gpu.works = True
    assert network.infer(picture) == [] and not network.error
    assert network.failures_in_a_row == 0 and gpu.opened == [CUDA]


def test_fixed_buffers_give_what_a_plain_run_does(monkeypatch, tmp_path):
    """What CUDA runs with, here with ONNX Runtime's own memory on the CPU."""
    networks.save(tmp_path / SAVED.file, SAVED)
    path, image = str(tmp_path / SAVED.file), np.zeros((320, 320, 3), np.uint8)
    networks.write(image, [Detection("fire", 0.9, np.array([10.0, 20.0, 60.0, 80.0]))])
    blob = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
    plain = detector.Runner(path, CPU_PROVIDER, ()).run(blob)[0]
    monkeypatch.setattr(detector, "BUFFERS", {CPU_PROVIDER: "cpu"})
    bound = detector.Runner(path, CPU_PROVIDER, ())
    bound.run(0.0 * blob)
    np.testing.assert_array_equal(bound.run(blob)[0], plain)
    assert plain[0, 0, 4] > 0.8
