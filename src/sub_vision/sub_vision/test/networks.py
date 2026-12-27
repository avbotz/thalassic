"""Networks for ONNX Runtime that find what a picture says is in it: the detections are written into
a corner of the picture, and the network reads them there. So everything between a camera's message
and vision/props runs as it does on the vehicle, but for what the released networks would make of
water."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sub_vision import detector
from sub_vision.detection import KEYPOINTS, LABELS, Detection
from sub_vision.models import Spec

CUDA = "CUDAExecutionProvider"
INPUT = 320  # [px] both sides of a network's input
ROWS = 16  # detections in a picture
CELL = 4  # [px] a number's place there
CORNER = (4, 76)  # x, y [px] of the first number
POINTS = max(map(len, KEYPOINTS.values()))
COLUMNS = 6 + 3 * POINTS  # box, score, label, then each keypoint's x, y and score
SCALE = np.array([INPUT] * 4 + [1, 100] + [INPUT, INPUT, 1] * POINTS, dtype=np.float32)
MARK = np.tile([200, 100], COLUMNS)[:COLUMNS]  # the blue of the cells: there is something to read


def write(image_rgb: np.ndarray, detections: list[Detection]) -> None:
    """Of pixels in the image. The letterbox shrinks it a whole number of times, and centres it."""
    height, width = image_rgb.shape[:2]
    shrink = max(width, height) // INPUT
    pad = np.array([INPUT - width / shrink, INPUT - height / shrink]) / 2
    rows = np.zeros((ROWS, COLUMNS), dtype=np.float32)
    for row, d in zip(rows, detections, strict=False):
        row[:6] = *(d.box.reshape(2, 2) / shrink + pad).ravel(), d.score, LABELS.index(d.label)
        if d.keypoints is not None:
            points = np.column_stack([d.keypoints[:, :2] / shrink + pad, d.keypoints[:, 2]])
            row[6 : 6 + points.size] = points.ravel()
    numbers = np.round(rows / SCALE * 65535).astype(np.uint16)
    cells = np.dstack([numbers >> 8, numbers & 255, np.broadcast_to(MARK, rows.shape)])
    x, y = ((np.array(CORNER) - pad) * shrink).astype(int)
    size = CELL * shrink
    strip = np.repeat(np.repeat(cells.astype(np.uint8), size, axis=0), size, axis=1)
    image_rgb[y : y + ROWS * size, x : x + COLUMNS * size] = strip


# --- ONNX files, by https://github.com/onnx/onnx/blob/main/onnx/onnx.proto


def _field(number: int, value) -> bytes:
    """A protobuf's: an int, or something with a length."""
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value & (2**64 - 1))
    value = value.encode() if isinstance(value, str) else value
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes([*out, value])


FLOAT, INT64 = 1, 7


def _tensor(name: str, values) -> bytes:
    values = np.asarray(values)
    floats = values.dtype.kind == "f"
    values = values.astype(np.float32 if floats else np.int64)
    dims = b"".join(_field(1, n) for n in values.shape)
    return (
        dims + _field(2, FLOAT if floats else INT64) + _field(8, name) + _field(9, values.tobytes())
    )


def _node(operator: str, inputs: str, outputs: str, **attributes: int) -> bytes:
    out = b"".join(_field(1, name) for name in inputs.split())
    out += b"".join(_field(2, name) for name in outputs.split()) + _field(4, operator)
    for name, value in attributes.items():
        out += _field(5, _field(1, name) + _field(3, value) + _field(20, 2))  # an INT
    return out


def _value(name: str, shape: tuple[int, ...]) -> bytes:
    dims = b"".join(_field(1, _field(1, n)) for n in shape)
    return _field(1, name) + _field(2, _field(1, _field(1, FLOAT) + _field(2, dims)))


def save(path: Path, spec: Spec) -> None:
    """The network that an entry of models.yaml describes."""
    classes = [c.label for c in spec.classes]
    points = POINTS if spec.keypoints else 0
    of_label = [classes.index(label) if label in classes else -1 for label in LABELS]
    x, y = CORNER
    first = [y + CELL // 2, x + CELL // 2]
    constants = {
        "starts": first,
        "ends": [first[0] + CELL * ROWS, first[1] + CELL * COLUMNS],
        "axes": [2, 3],
        "steps": [CELL, CELL],
        "bytes": np.array([255 * 256 / 65535, 255 / 65535, 0.0]).reshape(1, 3, 1, 1),
        "scale": SCALE,
        "blue": [2],
        "one": [1],
        "two": [2],
        "mark": MARK / 255,
        "near": np.array(0.01),
        "of_label": of_label,
        "zero": np.array(0),
        "columns": [4, 1, 1, 3 * POINTS],
    }
    nodes = [
        _node("Slice", "images starts ends axes steps", "cells"),
        _node("Mul", "cells bytes", "parts"),
        _node("ReduceSum", "parts one", "shares", keepdims=0),
        _node("Mul", "shares scale", "numbers"),
        _node("Split", "numbers columns", "box score label points", axis=2),
        # Whether there is anything to read: a closer look has something else there
        _node("Gather", "cells blue", "blues", axis=1),
        _node("Squeeze", "blues one", "blue_row"),
        _node("Sub", "blue_row mark", "off"),
        _node("Abs", "off", "off_by"),
        _node("ReduceMax", "off_by two", "worst", keepdims=1),
        _node("Less", "worst near", "is_marked"),
        _node("Cast", "is_marked", "marked", to=FLOAT),
        _node("Mul", "label marked", "label_there"),
        _node("Round", "label_there", "label_number"),
        _node("Cast", "label_number", "label_index", to=INT64),
        _node("Gather", "of_label label_index", "class_index"),
        _node("Less", "class_index zero", "is_unknown"),
        _node("Not", "is_unknown", "is_known"),
        _node("And", "is_marked is_known", "counts"),
        _node("Cast", "counts", "share", to=FLOAT),
        _node("Mul", "score share", "score_here"),
        _node("Max", "class_index zero", "class_known"),
        _node("Cast", "class_known", "class_here", to=FLOAT),
        _node("Concat", "box score_here class_here" + " points" * bool(points), "output0", axis=2),
    ]
    graph = b"".join(_field(1, node) for node in nodes) + _field(2, "reader")
    graph += b"".join(_field(5, _tensor(name, values)) for name, values in constants.items())
    graph += _field(11, _value("images", (1, 3, INPUT, INPUT)))
    graph += _field(12, _value("output0", (1, ROWS, 6 + 3 * points)))
    metadata = {"names": str({i: c.name for i, c in enumerate(spec.classes)}), "task": "detect"}
    if points:
        metadata |= {"task": "pose", "kpt_shape": str([POINTS, 3])}
    model = _field(1, 9) + _field(8, _field(2, 18)) + _field(7, graph)
    model += b"".join(_field(14, _field(1, k) + _field(2, v)) for k, v in metadata.items())
    path.write_bytes(model)


class Gpu:
    """A GPU that ONNX Runtime has, on which a network is opened if it ``opens`` and runs if it
    ``works``. What it runs is really run by the CPU."""

    def __init__(self, monkeypatch, exists=True, opens=True, works=True):
        self.opens, self.works = opens, works
        self.opened: list[str] = []  # on what, in that order
        self._runner = detector.Runner
        there = [name for name in (CUDA, detector.CPU_PROVIDER) if exists or name != CUDA]
        monkeypatch.setattr(detector.ort, "get_available_providers", lambda: there)
        monkeypatch.setattr(detector, "Runner", self._open)

    def _open(self, path, provider, shape, options):
        self.opened.append(provider)
        runner = self._runner(path, detector.CPU_PROVIDER, shape)
        if provider == CUDA:
            if not self.opens:
                raise RuntimeError("no kernel image")
            run, runner.provider = runner.run, provider
            runner.run = lambda blob: run(blob) if self.works else self._fail()
        return runner

    def _fail(self):
        raise RuntimeError("CUDA error 999")
