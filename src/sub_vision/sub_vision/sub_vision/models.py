"""The networks of config/models.yaml: what each finds in which camera, and keeping them running."""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from sub_vision import detector
from sub_vision.detection import LABELS, Detection
from sub_vision.detector import Class, Picture

CAMERAS = ("front", "down")
# Stands in for a dynamic ONNX input
INPUT_SHAPE = (1, 3, 640, 640)
# Failures in a row after which a network is opened again. If neither that nor the CPU helped, twice
# as many every time: it takes seconds, in which no other network looks
REOPEN_AFTER = 5
# A GPU's first inferences are slow, and some capture its graph: at most this many, this long [s]
WARM_UP_RUNS, WARM_UP_TIME = 20, 1.0


def workspace_path(path: str | Path) -> Path:
    """``path``, resolved against the pixi workspace root if relative."""
    return Path(os.environ.get("PIXI_PROJECT_ROOT", "."), Path(path).expanduser())


@dataclass(frozen=True)
class Spec:
    """A network's entry in models.yaml. ``spans`` are, by prop (a name or a prefix ending in
    ``*``), how many metres around it a closer look should show, and ``zoom`` how many times it may
    magnify the camera's pixels."""

    file: str
    cameras: tuple[str, ...]
    classes: tuple[Class, ...]  # in the file's order
    keypoints: bool = False
    spans: Mapping[str, float] = field(default_factory=dict)
    zoom: float = 1.0

    def __post_init__(self):
        if not self.cameras or not set(self.cameras) <= set(CAMERAS):
            raise ValueError(f"{self.file}: cameras must be among {CAMERAS}, not {self.cameras}")
        if not self.labels <= set(LABELS):
            raise ValueError(f"{self.file}: no such labels: {sorted(self.labels - set(LABELS))}")
        if not self.labels:
            raise ValueError(f"{self.file}: every class is ignored")
        for c in self.classes:
            if not 0.0 < c.threshold < 1.0:
                raise ValueError(
                    f"{self.file}: {c.name}'s threshold {c.threshold} is not in (0, 1)"
                )
            if not 0.5 < c.grow < 2.0:
                raise ValueError(f"{self.file}: {c.name} cannot be {c.grow} times its box")
        if not all(span > 0.0 for span in self.spans.values()) or not self.zoom >= 1.0:
            raise ValueError(f"{self.file}: spans must be positive and zoom at least 1")

    @property
    def labels(self) -> frozenset[str]:
        return frozenset(c.label for c in self.classes if c.label is not None)


@dataclass(frozen=True)
class Config:
    networks: tuple[Spec, ...]
    providers: dict[str, dict[str, str]]  # ONNX Runtime's options by provider

    @classmethod
    def load(cls, path: Path) -> Config:
        """Raises ValueError naming what is wrong in the file."""
        try:
            data = yaml.safe_load(Path(path).read_text())
            config = cls(
                tuple(
                    Spec(
                        **{
                            **entry,
                            "cameras": tuple(entry["cameras"]),
                            "classes": tuple(Class(*c) for c in entry["classes"]),
                        }
                    )
                    for entry in data["networks"]
                ),
                {p: {k: str(v) for k, v in o.items()} for p, o in data["providers"].items()},
            )
            files = [spec.file for spec in config.networks]
            if len(set(files)) != len(files):
                raise ValueError(f"a file is listed twice in {files}")
            known = {*detector.GPU_PROVIDERS, detector.CPU_PROVIDER}
            if not set(config.providers) <= known:
                raise ValueError(f"providers must be among {sorted(known)}")
        except KeyError as e:
            raise ValueError(f"{path}: missing key {e}") from e
        except (AttributeError, TypeError, ValueError, yaml.YAMLError) as e:
            raise ValueError(f"{path}: {e}") from e
        return config


class Network:
    """A model that is kept running: after REOPEN_AFTER failures in a row it is opened again, and if
    they go on, on the CPU. ``problem`` says what is wrong with it, if anything, and ``degraded``
    that it is on the CPU instead of the GPU that was asked for or that ran it."""

    def __init__(
        self,
        spec: Spec,
        model_dir: Path,
        device: str,
        options: Mapping[str, Mapping[str, str]],
        log: Callable[[str], None],
    ):
        """Raises FileNotFoundError without the file, and ValueError if it is not the model that
        ``spec`` describes."""
        self.spec = spec
        self.name = Path(spec.file).stem
        self.problem = ""
        self.degraded = False
        self.error = ""  # what stopped the last inference
        self.failures = 0
        # What a look takes with everything around the inference [s]: the last ones and their median
        self.seconds: deque[float] = deque(maxlen=200)
        self.cost = 0.0
        self._path = str(Path(model_dir) / spec.file)
        self._device = device
        self._options = options
        self._log = log
        self._in_a_row = 0
        self._reopened = 0  # times since it last worked
        self._had_gpu = device == "gpu"
        self._open(device)

    @property
    def provider(self) -> str:
        return self._runner.name

    @property
    def input_size(self) -> tuple[int, int]:
        return self._detector.input_size

    def infer(self, picture: Picture) -> list[Detection]:
        """See :meth:`Detector.infer`. Raises whatever stopped it, having seen to it."""
        start = time.perf_counter()
        try:
            found = self._detector.infer(picture)
        except Exception as error:
            self.error = str(error) or type(error).__name__
            self.failures += 1
            self._in_a_row += 1
            if self._in_a_row >= REOPEN_AFTER * 2 ** max(0, self._reopened - 1):
                self._reopen(error)
            raise
        self.error = ""
        self._in_a_row = 0
        self._reopened = 0
        self.seconds.append(time.perf_counter() - start)
        self.cost = float(np.median(self.seconds))
        return found

    def close(self) -> None:
        self._runner.close()

    def _reopen(self, error: Exception) -> None:
        """On the same device once more, then the CPU: a fault can take the GPU's context along."""
        self._log(f"{self.name} failed {self._in_a_row} times in a row: {error}")
        self._in_a_row = 0
        self._runner.close()
        self._reopened += 1  # opening may fail as well
        again = self._reopened > 1
        self._open("cpu" if again else self._device, str(error) if again else "")

    def _open(self, device: str, why: str = "") -> None:
        """On ``device``, or on the CPU if no GPU gets through the first inferences: slow sight beats
        none."""
        reasons = [why] if why else []
        try:
            self._start(device, reasons)
        except (FileNotFoundError, ValueError):  # which is not the device's fault
            raise
        except Exception as error:
            if device == "cpu":
                raise
            reasons.append(str(error))
            self._start("cpu", reasons)

        on_gpu = self._runner.provider != detector.CPU_PROVIDER
        self._had_gpu |= on_gpu
        self.degraded = self._had_gpu and not on_gpu
        self.problem = "; ".join(reasons)
        if reasons:
            self._log(f"{self.name} on {self.provider}: {self.problem}")

    def _start(self, device: str, reasons: list[str]) -> None:
        """Opens it and warms it up, adding to ``reasons`` why it does not run as it should."""
        self._runner = detector.open_runner(
            self._path, device, INPUT_SHAPE, reasons.append, self._options
        )
        if left := self._runner.on_cpu:
            names = ", ".join(f"{n} {op}" for op, n in left.most_common())
            reasons.append(f"{left.total()} operators are left to the CPU: {names}")
        try:
            self._detector = detector.Detector(self._runner, self.spec.classes, self.spec.keypoints)
        except (AttributeError, KeyError, SyntaxError, TypeError, ValueError) as error:
            raise ValueError(f"{self.spec.file} is not what models.yaml says: {error}") from error

        blank = np.zeros((*reversed(self.input_size), 3), np.uint8)
        seconds: deque[float] = deque(maxlen=self.seconds.maxlen)
        while len(seconds) < WARM_UP_RUNS and sum(seconds) < WARM_UP_TIME:
            start = time.perf_counter()
            self._detector.infer(Picture(blank))
            seconds.append(time.perf_counter() - start)
        self.seconds, self.cost = seconds, float(np.median(seconds))
