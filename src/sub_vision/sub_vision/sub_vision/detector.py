"""Ultralytics' ONNX models (detect, pose, segment): where they run, what they find in an image."""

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

# "auto": the first of GPU_PROVIDERS that runs the model, else the CPU; "gpu": fail instead of CPU
DEVICES = ("auto", "cpu", "gpu")

GPU_PROVIDERS = ("CUDAExecutionProvider", "MIGraphXExecutionProvider", "WebGpuExecutionProvider")
CPU_PROVIDER = "CPUExecutionProvider"
# Providers that run on fixed buffers in their own memory, by ONNX Runtime's name for that
BUFFERS = {"CUDAExecutionProvider": "cuda"}

NMS_IOU_THRESHOLD = 0.45
_PAD_COLOR = (114, 114, 114)
_DTYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(uint8)": np.uint8}

CPU_THREADS = 4


@dataclass(frozen=True)
class Class:
    """One of a model's classes: its ``name`` in the file, the ``label`` it has here (None ignores
    it), the lowest score to believe, and how many times larger than the model's box the thing is
    that the label means."""

    name: str
    label: str | None
    threshold: float
    grow: float = 1.0


def letterbox(
    image_bgr: cv2.typing.MatLike, input_size: tuple[int, int]
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """The image scaled to fit ``input_size`` (width, height), centred on gray padding. Also the
    scale and (left, top) padding, which map model pixels back."""
    h, w = image_bgr.shape[:2]
    width, height = input_size
    gain = min(width / w, height / h)

    new_w, new_h = int(round(w * gain)), int(round(h * gain))
    # Linear interpolation skips pixels when it shrinks more than twice, which loses thin poles.
    # Averaging by halves first finds as much as INTER_AREA all the way, in a third of its time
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
    """A camera's image, or a part of it that starts at ``offset``, shrunk ``scale`` times. Networks
    that take the same input share what is made of it."""

    def __init__(
        self,
        image_bgr: cv2.typing.MatLike,
        offset: tuple[int, int] = (0, 0),
        scale: float = 1.0,
    ):
        self._image, self._offset, self._scale = image_bgr, offset, scale
        self._inputs: dict[tuple, tuple[np.ndarray, float, tuple[int, int]]] = {}

    def input(
        self, size: tuple[int, int], dtype: type, channels_last: bool
    ) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
        """What a network of input ``size`` (width, height) takes, and from its x, y to the
        camera's."""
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
        return blob, lambda xy: (xy - padding) * (self._scale / gain) + self._offset


class Detector:
    """A model and what its classes mean here. Its head is read off its metadata and output: raw
    ``[1, 4 + classes + extra, anchors]`` (centre and size, NMS to do) or end to end
    ``[1, any, 6 + extra]`` (corners, score and class), with keypoints or mask weights as extra."""

    def __init__(self, runner: Runner, classes: Sequence[Class], keypoints: bool = False):
        """Raises ValueError, saying what differs, if the model is not the one described."""
        self._runner = runner
        self._classes = classes
        meta = runner.metadata
        names = [name for _, name in sorted(ast.literal_eval(meta.get("names", "{}")).items())]
        if names != [c.name for c in classes]:
            raise ValueError(f"its classes are {names}, not {[c.name for c in classes]}")
        # Above every score, so an ignored class is never kept
        self._thresholds = np.array([np.inf if c.label is None else c.threshold for c in classes])

        shape = runner.input_shape
        self._channels_last = shape[-1] == 3
        if len(shape) != 4 or shape[0] != 1 or 3 not in (shape[1], shape[3]):
            raise ValueError(f"its input is {shape}, not one image")
        height, width = shape[1:3] if self._channels_last else shape[2:]
        self.input_size = (width, height)

        task = meta.get("task", "detect")
        if task not in ("detect", "pose", "segment"):
            raise ValueError(f"it is a {task} model")
        self._keypoint_shape = None
        output = runner.run(np.zeros(shape, dtype=runner.dtype))[0].shape
        extra = 32 if task == "segment" else 0
        if task == "pose":
            count, values = ast.literal_eval(meta["kpt_shape"])
            extra = count * values
            if keypoints:
                self._keypoint_shape = (count, values)
                self._check_keypoints(count, ast.literal_eval(meta.get("kpt_names", "{}")))
        elif keypoints:
            raise ValueError(f"it is a {task} model, without keypoints")
        self._end_to_end = output[-1] == 6 + extra
        if len(output) != 3 or not (self._end_to_end or output[1] == 4 + len(classes) + extra):
            raise ValueError(
                f"its output is {output}, neither [1, {4 + len(classes) + extra}, anchors] nor "
                f"[1, detections, {6 + extra}]"
            )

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
        """What is in the picture, best first, in the camera's pixels."""
        blob, to_image = picture.input(self.input_size, self._runner.dtype, self._channels_last)
        out = self._runner.run(blob)[0][0]
        if not np.isfinite(out).all():
            # From a failing GPU, or too much for half precision. It would pass for having looked and
            # found nothing, which loses the props there are
            raise RuntimeError("its output is not finite")
        boxes, scores, classes, extra = self._decode(out)
        found = []
        for i in np.argsort(-scores, kind="stable"):
            label, grow = self._classes[classes[i]].label, self._classes[classes[i]].grow
            keypoints = None
            if self._keypoint_shape and KEYPOINTS[label]:
                keypoints = np.ones((len(KEYPOINTS[label]), 3))
                values = extra[i].reshape(self._keypoint_shape)[: len(keypoints)]
                keypoints[:, : values.shape[1]] = values
                keypoints[:, :2] = to_image(keypoints[:, :2])
            box = to_image(boxes[i].reshape(2, 2))
            box = box.mean(axis=0) + grow * (box - box.mean(axis=0))
            found.append(Detection(label, float(scores[i]), box.ravel(), keypoints))
        return found

    def _decode(self, out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Box corners, scores, classes and extra values of what passes its class's threshold."""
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


class Runner:
    """An ONNX Runtime session on one execution provider, with a fixed input shape. ``on_cpu``
    counts the operators that a GPU provider left to the CPU, each a copy there and back."""

    def __init__(
        self,
        onnx_path: str,
        provider: str,
        fallback_input_shape: tuple[int, ...],
        options: Mapping[str, str] | None = None,
    ):
        # The default spinning thread per core starves the simulator; 4 sleeping threads keep 24 Hz
        session = ort.SessionOptions()
        session.intra_op_num_threads = CPU_THREADS
        session.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session.add_session_config_entry("session.inter_op.allow_spinning", "0")
        session.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
        # Otherwise ONNX Runtime silently falls back to the CPU; open_runner picks the provider
        self._session = ort.InferenceSession(
            onnx_path,
            session,
            providers=[(provider, dict(options))] if options else [provider],
            enable_fallback=0,
        )
        active = self._session.get_providers()[0]
        if active != provider:  # a provider that cannot start may not raise
            raise RuntimeError(f"{provider} did not start, the session is on {active}")
        self.provider = provider
        self.name = f"onnxruntime/{provider.removesuffix('ExecutionProvider').lower()}"
        self.metadata = dict(self._session.get_modelmeta().custom_metadata_map)
        self.on_cpu: Counter[str] = Counter()
        if provider != CPU_PROVIDER:
            for part in self._session.get_provider_graph_assignment_info():
                if part.ep_name == CPU_PROVIDER:
                    self.on_cpu.update(node.op_type for node in part.get_nodes())

        model_input, output = self._session.get_inputs()[0], self._session.get_outputs()[0]
        if model_input.type not in _DTYPES:
            raise ValueError(f"'{onnx_path}' takes {model_input.type}")
        self.dtype = _DTYPES[model_input.type]
        shape = model_input.shape
        if not all(isinstance(dim, int) for dim in shape):  # dynamic ones are names or None
            pairs = zip(shape, fallback_input_shape, strict=True)
            shape = [dim if isinstance(dim, int) else fallback for dim, fallback in pairs]
        self.input_shape = tuple(shape)
        self._input_name, self._output_name = model_input.name, output.name

        self._binding = None
        if memory := BUFFERS.get(provider):
            # Nothing is allocated per frame, and enable_cuda_graph needs fixed addresses
            self._input = ort.OrtValue.ortvalue_from_shape_and_type(
                self.input_shape, self.dtype, memory
            )
            self._binding = self._session.io_binding()
            self._binding.bind_ortvalue_input(self._input_name, self._input)
            if all(isinstance(dim, int) for dim in output.shape):
                self._binding.bind_ortvalue_output(
                    output.name,
                    ort.OrtValue.ortvalue_from_shape_and_type(
                        output.shape, _DTYPES[output.type], memory
                    ),
                )
            else:
                self._binding.bind_output(output.name)

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        """The first output, the detections, until the next run. A segment model's mask prototypes
        are left behind."""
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
    log: Callable[[str], None],
    options: Mapping[str, Mapping[str, str]] | None = None,
) -> Runner:
    """``onnx_path`` on ``device`` (see :data:`DEVICES`), logging why when it falls back to the
    CPU. ``fallback_input_shape`` stands in for an ONNX input's dynamic dimensions; ``options`` are
    ONNX Runtime's by provider."""
    options = options or {}
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")
    if device == "cpu":
        return Runner(onnx_path, CPU_PROVIDER, fallback_input_shape, options.get(CPU_PROVIDER))

    available = ort.get_available_providers()
    failures = []
    for provider in GPU_PROVIDERS:
        if provider not in available:
            continue
        try:
            runner = Runner(onnx_path, provider, fallback_input_shape, options.get(provider))
            # A provider with no kernels for this GPU only fails on its first inference
            runner.run(np.zeros(runner.input_shape, dtype=runner.dtype))
            return runner
        except Exception as error:  # the next provider may run it
            failures.append(f"{provider}: {error}")

    if device == "gpu":
        reason = "; ".join(failures) or f"ONNX Runtime only has {available}"
        raise RuntimeError(f"no GPU can run '{onnx_path}': {reason}")
    if failures:
        log(f"running '{onnx_path}' on the CPU: {'; '.join(failures)}")
    return Runner(onnx_path, CPU_PROVIDER, fallback_input_shape, options.get(CPU_PROVIDER))
