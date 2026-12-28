"""Ultralytics' ONNX models (detect, pose, segment) on ONNX Runtime."""

from __future__ import annotations

import ast
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

from sub_vision.detection import KEYPOINTS, Detection

# auto: the first of GPU_PROVIDERS that runs the model, or the CPU without a GPU
DEVICES = ("auto", "cpu", "gpu")

GPU_PROVIDERS = ("CUDAExecutionProvider", "MIGraphXExecutionProvider", "WebGpuExecutionProvider")
CPU_PROVIDER = "CPUExecutionProvider"
# The memory of a provider's fixed buffers, by ONNX Runtime's name
BUFFERS = {"CUDAExecutionProvider": "cuda"}

NMS_IOU_THRESHOLD = 0.45
_PAD_COLOR = (114, 114, 114)
_DTYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(uint8)": np.uint8}

CPU_THREADS = 4  # the default, a spinning one per core, starves the simulator: 4 keep 24 Hz
MASK_WEIGHTS = 32


@dataclass(frozen=True)
class Class:
    name: str
    label: str | None
    threshold: float
    grow: float = 1.0  # times the model's box is the thing's size


def letterbox(
    image_bgr: cv2.typing.MatLike, input_size: tuple[int, int]
) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = image_bgr.shape[:2]
    width, height = input_size
    gain = min(width / w, height / h)

    new_w, new_h = int(round(w * gain)), int(round(h * gain))
    # Linear alone loses thin poles; INTER_AREA alone takes three times as long
    while w >= 2 * new_w and h >= 2 * new_h:
        w, h = w // 2, h // 2
        image_bgr = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_AREA)
    if (new_w, new_h) != (w, h):
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    left, top = (width - new_w) // 2, (height - new_h) // 2
    padded = cv2.copyMakeBorder(
        image_bgr,
        top,
        height - new_h - top,
        left,
        width - new_w - left,
        cv2.BORDER_CONSTANT,
        value=_PAD_COLOR,
    )
    return padded, gain, (left, top)


class Picture:
    def __init__(self, image_bgr: cv2.typing.MatLike, offset: tuple[int, int] = (0, 0)):
        self._image, self._offset = image_bgr, offset
        self._inputs: dict[tuple, tuple[np.ndarray, float, tuple[int, int]]] = {}

    def input(
        self, size: tuple[int, int], dtype: type, channels_last: bool
    ) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
        key = size, dtype, channels_last
        if key not in self._inputs:
            padded, gain, padding = letterbox(self._image, size)
            if dtype == np.uint8:  # the graph scales and transposes RGB itself
                blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)[None]
                blob = blob if channels_last else blob.transpose(0, 3, 1, 2)
            else:
                blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True)
                blob = blob.transpose(0, 2, 3, 1) if channels_last else blob
            self._inputs[key] = np.ascontiguousarray(blob, dtype=dtype), gain, padding
        blob, gain, padding = self._inputs[key]
        return blob, lambda xy: (xy - padding) / gain + self._offset


class Detector:
    """Raw output is ``[1, 4 + classes + extra, anchors]`` (centre and size, NMS to do), end to end
    ``[1, any, 6 + extra]`` (corners, score, class); extra: keypoints or mask weights.
    """

    def __init__(self, runner: Runner, classes: Sequence[Class], keypoints: bool = False):
        self._runner = runner
        self._classes = classes
        metadata = runner.metadata
        names = [name for _, name in sorted(ast.literal_eval(metadata.get("names", "{}")).items())]
        if names != [c.name for c in classes]:
            raise ValueError(f"its classes are {names}, not {[c.name for c in classes]}")
        self._thresholds = np.array([np.inf if c.label is None else c.threshold for c in classes])

        shape = runner.input_shape
        self._channels_last = shape[-1] == 3
        if len(shape) != 4 or shape[0] != 1 or 3 not in (shape[1], shape[3]):
            raise ValueError(f"its input is {shape}, not one image")
        height, width = shape[1:3] if self._channels_last else shape[2:]
        self.input_size = (width, height)

        self._keypoint_shape = None
        extra = self._read_task(metadata, keypoints)
        output = runner.run(np.zeros(shape, dtype=runner.dtype))[0].shape
        self._end_to_end = output[-1] == 6 + extra
        if len(output) != 3 or not (self._end_to_end or output[1] == 4 + len(classes) + extra):
            raise ValueError(
                f"its output is {output}, neither [1, {4 + len(classes) + extra}, anchors] nor "
                f"[1, detections, {6 + extra}]"
            )

    def _read_task(self, metadata: Mapping[str, str], keypoints: bool) -> int:
        task = metadata.get("task", "detect")
        if task not in ("detect", "pose", "segment"):
            raise ValueError(f"it is a {task} model")
        if task != "pose":
            if keypoints:
                raise ValueError(f"it is a {task} model, without keypoints")
            return MASK_WEIGHTS if task == "segment" else 0
        count, values = ast.literal_eval(metadata["kpt_shape"])
        if keypoints:
            self._keypoint_shape = (count, values)
            self._check_keypoints(count, ast.literal_eval(metadata.get("kpt_names", "{}")))
        return count * values

    def _check_keypoints(self, count: int, names: Mapping[int, Sequence[str]]) -> None:
        """A model of several classes pads them all to the longest."""
        for i, c in enumerate(self._classes):
            ours = KEYPOINTS.get(c.label, ())
            theirs = tuple(names.get(i, ours))[: len(ours)]
            if count < len(ours) or theirs != ours:
                differs = [f"{a} (not {b})" for a, b in zip(theirs, ours, strict=False) if a != b]
                raise ValueError(
                    f"its {count} keypoints of '{c.name}' are not {c.label}'s {len(ours)}"
                    f"{': ' + ', '.join(differs) if differs else ''}"
                )

    def infer(self, picture: Picture) -> list[Detection]:
        blob, to_image = picture.input(self.input_size, self._runner.dtype, self._channels_last)
        out = self._runner.run(blob)[0][0]
        if not np.isfinite(out).all():
            # A failing GPU, or half precision: it would pass for nothing found
            raise RuntimeError("its output is not finite")
        boxes, scores, classes, extra = self._decode(out)
        found = []
        for i in np.argsort(-scores, kind="stable"):
            what = self._classes[classes[i]]
            keypoints = None
            if self._keypoint_shape and KEYPOINTS[what.label]:
                keypoints = np.ones((len(KEYPOINTS[what.label]), 3))
                values = extra[i].reshape(self._keypoint_shape)[: len(keypoints)]
                keypoints[:, : values.shape[1]] = values
                keypoints[:, :2] = to_image(keypoints[:, :2])
            box = to_image(boxes[i].reshape(2, 2))
            box = box.mean(axis=0) + what.grow * (box - box.mean(axis=0))
            found.append(Detection(what.label, float(scores[i]), box.ravel(), keypoints))
        return found

    def _decode(self, out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._end_to_end:
            kept = out[out[:, 4] >= self._thresholds[out[:, 5].astype(int)]].astype(np.float32)
            return kept[:, :4], kept[:, 4], kept[:, 5].astype(int), kept[:, 6:]
        end = 4 + len(self._classes)
        classes = out[4:end].argmax(axis=0)
        kept = np.flatnonzero(out[4:end].max(axis=0) >= self._thresholds[classes])
        rows, classes = out[:, kept].T.astype(np.float32), classes[kept]
        scores = rows[np.arange(len(rows)), 4 + classes]
        corners = rows[:, :2] - rows[:, 2:4] / 2
        if len(rows):
            kept = cv2.dnn.NMSBoxesBatched(
                np.hstack([corners, rows[:, 2:4]]), scores, classes, 0.0, NMS_IOU_THRESHOLD
            )
            rows, corners, scores, classes = rows[kept], corners[kept], scores[kept], classes[kept]
        return np.hstack([corners, corners + rows[:, 2:4]]), scores, classes, rows[:, end:]


def _session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    return options


class Runner:
    def __init__(
        self,
        onnx_path: str,
        provider: str,
        fallback_input_shape: tuple[int, ...],
        options: Mapping[str, str] | None = None,
    ):
        # Else ONNX Runtime silently falls back to the CPU
        self._session = ort.InferenceSession(
            onnx_path,
            _session_options(),
            providers=[(provider, dict(options))] if options else [provider],
            enable_fallback=0,
        )
        active = self._session.get_providers()[0]
        if active != provider:  # one that cannot start may not raise
            raise RuntimeError(f"{provider} did not start, the session is on {active}")
        self.provider = provider
        self.name = f"onnxruntime/{provider.removesuffix('ExecutionProvider').lower()}"
        self.metadata = dict(self._session.get_modelmeta().custom_metadata_map)
        self.on_cpu: Counter[str] = Counter()
        if provider != CPU_PROVIDER:
            for part in self._session.get_provider_graph_assignment_info():
                if part.ep_name == CPU_PROVIDER:
                    self.on_cpu.update(node.op_type for node in part.get_nodes())

        model_input = self._session.get_inputs()[0]
        if model_input.type not in _DTYPES:
            raise ValueError(f"'{onnx_path}' takes {model_input.type}")
        self.dtype = _DTYPES[model_input.type]
        shape = model_input.shape
        if not all(isinstance(dim, int) for dim in shape):
            pairs = zip(shape, fallback_input_shape, strict=True)
            shape = [dim if isinstance(dim, int) else fallback for dim, fallback in pairs]
        self.input_shape = tuple(shape)
        self._input_name = model_input.name
        self._output_name = self._session.get_outputs()[0].name
        self._binding = None
        if memory := BUFFERS.get(provider):
            self._bind(memory)

    def _bind(self, memory: str) -> None:
        """No allocation per frame, and enable_cuda_graph needs fixed addresses."""

        def buffer(shape: Sequence[int], dtype: type) -> ort.OrtValue:
            return ort.OrtValue.ortvalue_from_shape_and_type(shape, dtype, memory)

        self._input = buffer(self.input_shape, self.dtype)
        self._binding = self._session.io_binding()
        self._binding.bind_ortvalue_input(self._input_name, self._input)
        output = self._session.get_outputs()[0]
        if all(isinstance(dim, int) for dim in output.shape):
            self._binding.bind_ortvalue_output(
                output.name, buffer(output.shape, _DTYPES[output.type])
            )
        else:
            self._binding.bind_output(output.name)

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        """Valid until the next run."""
        if self._binding is None:
            return self._session.run([self._output_name], {self._input_name: x})
        self._input.update_inplace(x)
        self._session.run_with_iobinding(self._binding)
        return [self._binding.get_outputs()[0].numpy()]

    def close(self) -> None:
        self._binding = self._input = self._session = None


def open_runner(
    onnx_path: str,
    device: str,
    fallback_input_shape: tuple[int, ...],
    options: Mapping[str, Mapping[str, str]] | None = None,
) -> Runner:
    """Raises RuntimeError if there is a GPU that cannot run it."""
    options = options or {}
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")
    available = [p for p in GPU_PROVIDERS if p in ort.get_available_providers()]
    if device == "cpu" or (device == "auto" and not available):
        return Runner(onnx_path, CPU_PROVIDER, fallback_input_shape, options.get(CPU_PROVIDER))

    failures = []
    for provider in available:
        try:
            runner = Runner(onnx_path, provider, fallback_input_shape, options.get(provider))
            # Without kernels for this GPU it only fails on the first inference
            runner.run(np.zeros(runner.input_shape, dtype=runner.dtype))
            return runner
        except Exception as error:
            failures.append(f"{provider}: {error}")
    reason = "; ".join(failures) or f"ONNX Runtime only has {ort.get_available_providers()}"
    raise RuntimeError(f"no GPU can run '{onnx_path}': {reason}")
