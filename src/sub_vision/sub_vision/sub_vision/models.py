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
from sub_vision.detection import CAMERAS, LABELS, Detection
from sub_vision.detector import Class, Picture

INPUT_SHAPE = (1, 3, 640, 640)
MAX_FAILURES_IN_A_ROW = 5
# A GPU's first inferences are slow, and some capture its graph
WARM_UP_RUNS = 20
WARM_UP_TIME = 1.0  # [s]
TIMED = 200


def workspace_path(path: str | Path) -> Path:
    """Relative ones are from the pixi workspace's root."""
    return Path(os.environ.get("PIXI_PROJECT_ROOT", "."), Path(path).expanduser())


@dataclass(frozen=True)
class Spec:
    file: str
    cameras: tuple[str, ...]
    classes: tuple[Class, ...]
    keypoints: bool = False
    # [m] around a prop (a name, or a prefix ending in *) for a closer look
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
    providers: dict[str, dict[str, str]]

    @classmethod
    def load(cls, path: Path) -> Config:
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
    """On the CPU if no GPU gets through the first inferences: slow sight beats none."""

    def __init__(
        self,
        spec: Spec,
        model_dir: Path,
        device: str,
        options: Mapping[str, Mapping[str, str]],
        log: Callable[[str], None],
    ):
        self.spec = spec
        self.name = Path(spec.file).stem
        self.error = ""
        self.failures = 0
        self.failures_in_a_row = 0
        self.seconds: deque[float] = deque(maxlen=TIMED)  # [s]
        self.cost = 0.0
        self._problems: list[str] = []

        path = str(Path(model_dir) / spec.file)
        try:
            self._start(path, device, options)
        except (FileNotFoundError, ValueError):
            raise
        except Exception as error:
            if device == "cpu":
                raise
            self._problems.append(str(error))
            self._start(path, "cpu", options)
        self.degraded = device == "gpu" and self._runner.provider == detector.CPU_PROVIDER
        if self._problems:
            log(f"{self.name} on {self.provider}: {self.problem}")

    @property
    def problem(self) -> str:
        return "; ".join(self._problems)

    @property
    def provider(self) -> str:
        return self._runner.name

    @property
    def input_size(self) -> tuple[int, int]:
        return self._detector.input_size

    def infer(self, picture: Picture) -> list[Detection]:
        start = time.perf_counter()
        try:
            found = self._detector.infer(picture)
        except Exception as error:
            self.error = str(error) or type(error).__name__
            self.failures += 1
            self.failures_in_a_row += 1
            raise
        self.error = ""
        self.failures_in_a_row = 0
        self.seconds.append(time.perf_counter() - start)
        self.cost = float(np.median(self.seconds))
        return found

    def close(self) -> None:
        self._runner.close()

    def _start(self, path: str, device: str, options: Mapping[str, Mapping[str, str]]) -> None:
        self._runner = detector.open_runner(path, device, INPUT_SHAPE, options)
        if left := self._runner.on_cpu:
            names = ", ".join(f"{n} {op}" for op, n in left.most_common())
            self._problems.append(f"{left.total()} operators are left to the CPU: {names}")
        try:
            self._detector = detector.Detector(self._runner, self.spec.classes, self.spec.keypoints)
        except (AttributeError, KeyError, SyntaxError, TypeError, ValueError) as error:
            raise ValueError(f"{self.spec.file} is not what models.yaml says: {error}") from error
        self._warm_up()

    def _warm_up(self) -> None:
        blank = np.zeros((*reversed(self.input_size), 3), np.uint8)
        self.seconds.clear()
        while len(self.seconds) < WARM_UP_RUNS and sum(self.seconds) < WARM_UP_TIME:
            start = time.perf_counter()
            self._detector.infer(Picture(blank))
            self.seconds.append(time.perf_counter() - start)
        self.cost = float(np.median(self.seconds))
