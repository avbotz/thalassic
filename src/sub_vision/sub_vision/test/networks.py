"""ONNX networks that read their detections from a corner of the picture."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from sub_vision import detector
from sub_vision.detection import KEYPOINTS, LABELS, Detection
from sub_vision.models import Spec

FLOAT, INT64 = onnx.TensorProto.FLOAT, onnx.TensorProto.INT64
CUDA = "CUDAExecutionProvider"
INPUT = 320  # [px]
ROWS = 16
CELL = 4  # [px]
CORNER = (4, 76)  # x, y [px] of the first number
POINTS = max(map(len, KEYPOINTS.values()))
COLUMNS = 6 + 3 * POINTS  # box, score, label, then each keypoint's x, y and score
SCALE = np.array([INPUT] * 4 + [1, 100] + [INPUT, INPUT, 1] * POINTS, dtype=np.float32)
MARK = np.tile([200, 100], COLUMNS)[:COLUMNS]


def write(image_rgb: np.ndarray, detections: list[Detection]) -> None:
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


def _node(operator: str, inputs: str, outputs: str, **attributes) -> onnx.NodeProto:
    return helper.make_node(operator, inputs.split(), outputs.split(), **attributes)


def _constant(name: str, values) -> onnx.TensorProto:
    values = np.asarray(values)
    is_real = values.dtype.kind == "f"
    return numpy_helper.from_array(values.astype(np.float32 if is_real else np.int64), name)


def _floats(name: str, shape: tuple[int, ...]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, FLOAT, shape)


def save(path: Path, spec: Spec) -> None:
    classes = [c.label for c in spec.classes]
    points = POINTS if spec.keypoints else 0
    of_label = [classes.index(label) if label in classes else 0 for label in LABELS]
    x, y = CORNER
    first = [y + CELL // 2, x + CELL // 2]
    constants = {
        "starts": first,
        "ends": [first[0] + CELL * ROWS, first[1] + CELL * COLUMNS],
        "axes": [2, 3],
        "steps": [CELL, CELL],
        "bytes": np.array([255 * 256 / 65535, 255 / 65535, 0.0]).reshape(1, 3, 1, 1),
        "scale": SCALE,
        "blue": np.array(2),
        "one": [1],
        "two": [2],
        "mark": MARK / 255,
        "near": np.array(0.01),
        "of_label": np.array(of_label, dtype=float),
        "is_known": np.array([label in classes for label in LABELS], dtype=float),
        "columns": [4, 1, 1, 3 * POINTS],
    }
    nodes = [
        _node("Slice", "images starts ends axes steps", "cells"),
        _node("Mul", "cells bytes", "parts"),
        _node("ReduceSum", "parts one", "shares", keepdims=0),
        _node("Mul", "shares scale", "numbers"),
        _node("Split", "numbers columns", "box score label points", axis=2),
        _node("Gather", "cells blue", "blues", axis=1),
        _node("Sub", "blues mark", "off"),
        _node("Abs", "off", "off_by"),
        _node("ReduceMax", "off_by two", "worst", keepdims=1),
        _node("Less", "worst near", "is_marked"),
        _node("Cast", "is_marked", "marked", to=FLOAT),
        _node("Mul", "label marked", "label_there"),
        _node("Round", "label_there", "label_number"),
        _node("Cast", "label_number", "label_index", to=INT64),
        _node("Gather", "of_label label_index", "class_here"),
        _node("Gather", "is_known label_index", "known"),
        _node("Mul", "marked known", "counts"),
        _node("Mul", "score counts", "score_here"),
        _node("Concat", "box score_here class_here" + " points" * bool(points), "output0", axis=2),
    ]
    graph = helper.make_graph(
        nodes,
        "reader",
        inputs=[_floats("images", (1, 3, INPUT, INPUT))],
        outputs=[_floats("output0", (1, ROWS, 6 + 3 * points))],
        initializer=[_constant(name, values) for name, values in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    metadata = {"names": str({i: c.name for i, c in enumerate(spec.classes)}), "task": "detect"}
    if points:
        metadata |= {"task": "pose", "kpt_shape": str([POINTS, 3])}
    helper.set_model_props(model, metadata)
    onnx.save(model, path)


class Gpu:
    def __init__(self, monkeypatch, exists=True, opens=True, works=True):
        self.opens, self.works = opens, works
        self.opened: list[str] = []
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
            runner.run = lambda x: run(x) if self.works else self._fail()
        return runner

    def _fail(self):
        raise RuntimeError("CUDA error 999")
