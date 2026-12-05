from __future__ import annotations

import ast
import os
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

# "auto": the first of GPU_PROVIDERS that runs the model, else the CPU; "gpu": fail instead of CPU
DEVICES = ("auto", "cpu", "gpu")

GPU_PROVIDERS = ("CUDAExecutionProvider", "MIGraphXExecutionProvider", "WebGpuExecutionProvider")
CPU_PROVIDER = "CPUExecutionProvider"

NMS_IOU_THRESHOLD = 0.45
_PAD_COLOR = (114, 114, 114)

CPU_THREADS = 4


@dataclass(frozen=True)
class Detection:
    """``box`` is ``[x1, y1, x2, y2]`` and ``keypoints`` ``(K, 3)`` rows of ``[x, y, score]``, in
    image pixels."""

    box: np.ndarray
    score: float
    keypoints: np.ndarray


def letterbox(
    image_bgr: cv2.typing.MatLike, input_size: int
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """The ``[1, 3, input_size, input_size]`` RGB /255 blob: the image scaled to fit, centred on
    gray padding. Also the scale and (left, top) padding, which map model pixels back."""
    h, w = image_bgr.shape[:2]
    gain = min(input_size / h, input_size / w)

    new_w, new_h = int(round(w * gain)), int(round(h * gain))
    if (new_w, new_h) != (w, h):
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x, pad_y = (input_size - new_w) / 2, (input_size - new_h) / 2
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))

    padded = cv2.copyMakeBorder(
        image_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=_PAD_COLOR
    )

    blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True)
    return blob, gain, (left, top)


class PoseDetector:
    """A one-class Ultralytics YOLO pose model, exported without NMS."""

    def __init__(self, runner: Runner, conf_threshold: float):
        self._runner = runner
        self.name = runner.name
        self.input_size = int(runner.input_shape[2])
        self.conf_threshold = conf_threshold
        if len(ast.literal_eval(runner.metadata.get("names", "{0: ''}"))) != 1:
            raise ValueError("expected a one-class model")
        self.keypoint_count = int(ast.literal_eval(runner.metadata["kpt_shape"])[0])

    def close(self) -> None:
        self._runner.close()

    def infer(self, image_bgr: cv2.typing.MatLike) -> list[Detection]:
        """Detections, best first."""
        blob, gain, (pad_x, pad_y) = letterbox(image_bgr, self.input_size)
        out = np.squeeze(self._runner.run(blob)[0]).astype(np.float32, copy=False)
        if out.shape[0] != 5 + 3 * self.keypoint_count:
            raise ValueError(f"unexpected model output shape {out.shape}")
        out = out[:, out[4] >= self.conf_threshold].T
        if len(out) == 0:
            return []

        xywh = out[:, :4]
        x1y1 = xywh[:, :2] - xywh[:, 2:] / 2
        keep = cv2.dnn.NMSBoxes(
            np.hstack([x1y1, xywh[:, 2:]]).tolist(),
            out[:, 4].tolist(),
            self.conf_threshold,
            NMS_IOU_THRESHOLD,
        )
        detections = []
        for i in np.asarray(keep, dtype=int).flatten():
            box = np.r_[x1y1[i], x1y1[i] + xywh[i, 2:]]
            box[[0, 2]] = (box[[0, 2]] - pad_x) / gain
            box[[1, 3]] = (box[[1, 3]] - pad_y) / gain
            keypoints = out[i, 5:].reshape(self.keypoint_count, 3).copy()
            keypoints[:, 0] = (keypoints[:, 0] - pad_x) / gain
            keypoints[:, 1] = (keypoints[:, 1] - pad_y) / gain
            detections.append(Detection(box, float(out[i, 4]), keypoints))
        return sorted(detections, key=lambda d: -d.score)


class Runner:
    """An ONNX Runtime session on one execution provider, with a fixed input shape. Operators the
    provider lacks run on the CPU."""

    def __init__(self, onnx_path: str, provider: str, fallback_input_shape: tuple[int, ...]):
        # The default spinning thread per core starves the simulator; 4 sleeping threads keep 24 Hz
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        # Otherwise ONNX Runtime silently falls back to the CPU; open_runner picks the provider
        self._session = ort.InferenceSession(
            onnx_path, options, providers=[provider], enable_fallback=0
        )
        active = self._session.get_providers()[0]
        if active != provider:  # a provider that cannot start may not raise
            raise RuntimeError(f"{provider} did not start, the session is on {active}")
        self.name = f"onnxruntime/{provider.removesuffix('ExecutionProvider').lower()}"
        self.metadata = dict(self._session.get_modelmeta().custom_metadata_map)

        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        # Dynamic dimensions are names or None
        static = all(isinstance(dim, int) for dim in model_input.shape)
        self.input_shape = tuple(model_input.shape) if static else fallback_input_shape

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        return self._session.run(None, {self._input_name: x})

    def close(self) -> None:
        self._session = None


def open_runner(
    onnx_path: str,
    device: str,
    fallback_input_shape: tuple[int, ...],
    log: Callable[[str], None],
) -> Runner:
    """``onnx_path`` on ``device`` (see :data:`DEVICES`), logging why when it falls back to the
    CPU. ``fallback_input_shape`` stands in for a dynamic ONNX input."""
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")
    if device == "cpu":
        return Runner(onnx_path, CPU_PROVIDER, fallback_input_shape)

    available = ort.get_available_providers()
    failures = []
    for provider in GPU_PROVIDERS:
        if provider not in available:
            continue
        try:
            runner = Runner(onnx_path, provider, fallback_input_shape)
            # A provider with no kernels for this GPU only fails on its first inference
            runner.run(np.zeros(runner.input_shape, dtype=np.float32))
            return runner
        except Exception as error:  # the next provider may run it
            failures.append(f"{provider}: {error}")

    if device == "gpu":
        reason = "; ".join(failures) or f"ONNX Runtime only has {available}"
        raise RuntimeError(f"no GPU can run '{onnx_path}': {reason}")
    if failures:
        log(f"running '{onnx_path}' on the CPU: {'; '.join(failures)}")
    return Runner(onnx_path, CPU_PROVIDER, fallback_input_shape)
