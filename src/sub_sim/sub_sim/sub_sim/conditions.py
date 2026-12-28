"""Each error has a random stream of its own, by the run's course and seed: none moves another."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory

from sub_description.vehicle import Vehicle
from sub_sim.simulated_detector import (
    QUALITIES,
    Quality,
    finds_configured,
    finds_everything,
    finds_nothing,
)
from sub_sim.truth import Errors
from sub_vision.models import Config

FINDS = ("all", "configured", "nothing")
CAMERAS = ("front", "down")
OTHERS = ("path_1", "path_2", "slalom", "octagon")


def _checked(name: str, limit: float) -> float:
    if isinstance(limit, bool) or not isinstance(limit, int | float) or not 0.0 <= limit < math.inf:
        raise ValueError(f"{name} must be a number from 0 on, not {limit!r}")
    return float(limit)


class Limits:
    def __post_init__(self):
        for name, limit in list(vars(self).items()):
            checked = _checked(f"{type(self).__name__.lower()}: {name}", limit)
            object.__setattr__(self, name, checked)  # nodes take no 3 for a 3.0


@dataclass(frozen=True)
class Start(Limits):
    position: float  # [m]
    turn: float  # [deg]


@dataclass(frozen=True)
class Props(Limits):
    DX: float  # [m]
    DY: float
    DZ: float
    DYAW: float  # [rad]
    # Share of these for the paths, the slalom and the octagon, each as a whole
    others: float

    @property
    def jitter(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in ("DX", "DY", "DZ", "DYAW")}


@dataclass(frozen=True)
class Gyro(Limits):
    scale: float  # share of every turn
    drift: float  # [deg/min]


@dataclass(frozen=True)
class Dvl(Limits):
    scale: float  # share of the velocity
    turn: float  # [deg]
    gaps: float  # [1/min] times without bottom lock, exactly so many
    gap: float  # [s] each; Stonefish draws when they come

    def __post_init__(self):
        super().__post_init__()
        if self.gaps * self.gap >= 60.0:
            raise ValueError("dvl: its gaps are longer than the minute that they are in")


@dataclass(frozen=True)
class Cameras(Limits):
    turn: float  # [deg]
    focal: float  # share of the focal length
    late: float  # [s] from a picture to its stamp


@dataclass(frozen=True)
class Torpedoes(Limits):
    turn: float  # [deg] of both tubes alike, to the side and up
    scatter: float  # [deg] of each shot, on top


@dataclass(frozen=True)
class Networks:
    """`finds`: all props, those of sub_vision's models.yaml (configured), or nothing."""

    quality: Quality
    finds: str

    def __post_init__(self):
        if self.finds not in FINDS:
            raise ValueError(f"finds must be one of {', '.join(FINDS)}, not {self.finds!r}")

    @classmethod
    def of(cls, quality: str, finds: str, **known) -> Networks:
        if quality not in QUALITIES:
            raise ValueError(f"quality must be one of {', '.join(QUALITIES)}, not {quality!r}")
        preset = QUALITIES[quality]
        labels = {c: {**getattr(preset, c), **known[c]} for c in CAMERAS if c in known}
        return cls(replace(preset, **{**known, **labels}), finds)

    def labels(self) -> dict[str, dict[str, bool]]:
        if self.finds == "all":
            return finds_everything()
        if self.finds == "nothing":
            return finds_nothing()
        models = Path(get_package_share_directory("sub_vision")) / "config" / "models.yaml"
        return finds_configured(Config.load(models).networks)


@dataclass(frozen=True)
class Conditions:
    name: str
    start: Start
    bearing: float  # [deg]
    left_role: str
    props: Props
    gyro: Gyro
    dvl: Dvl
    cameras: Cameras
    torpedoes: Torpedoes
    networks: Networks
    course_map: str  # auto, none, or a file

    @classmethod
    def load(cls, name: str, given: Mapping[str, str] | None = None) -> Conditions:
        """`given` DX to DYAW and course_map win over the file's."""
        path, told = _read(name)
        try:
            if missing := {f.name for f in fields(cls)} - {"name", *told}:
                raise ValueError(f"it leaves out {', '.join(sorted(missing))}, and is `like` none")
            if told["course_map"] not in ("auto", "none"):
                raise ValueError(f"course_map must be auto or none, not {told['course_map']!r}")
            if told["left_role"] not in ("told", "unknown"):
                raise ValueError(f"left_role must be told or unknown, not {told['left_role']!r}")
            groups = {"start": Start, "props": Props, "gyro": Gyro, "dvl": Dvl}
            groups |= {"cameras": Cameras, "torpedoes": Torpedoes, "networks": Networks.of}
            told |= {group: make(**told[group]) for group, make in groups.items()}
            told |= {"name": path.stem, "bearing": _checked("bearing", told["bearing"])}
            conditions = cls(**told)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{path}: {e}") from e
        given = {name: value for name, value in (given or {}).items() if value}
        jitter = {f.name: float(given[f.name]) for f in fields(Props) if f.name in given}
        return replace(
            conditions,
            props=replace(conditions.props, **jitter),
            course_map=given.get("course_map", conditions.course_map),
        )

    def draw(self, run: object) -> Errors:

        def off(name: str, limit: float) -> float:
            share = random.Random(f"conditions {run} {name}").uniform(-1.0, 1.0)
            return float(f"{limit * share:.4g}") + 0.0  # no -0

        props, cameras, torpedoes = self.props, self.cameras, self.torpedoes
        moved = {"x": props.DX, "y": props.DY, "turn": math.degrees(props.DYAW)}
        limits = {
            "start_x": self.start.position,
            "start_y": self.start.position,
            "start_turn": self.start.turn,
            "bearing": self.bearing,
            **{f"{p}_{way}": props.others * by for p in OTHERS for way, by in moved.items()},
            "gyro_scale": self.gyro.scale,
            "gyro_drift": self.gyro.drift,
            "dvl_scale": self.dvl.scale,
            "dvl_turn": self.dvl.turn,
            **{f"{camera}_{axis}": cameras.turn for camera in CAMERAS for axis in "xyz"},
            **{f"{camera}_focal": cameras.focal for camera in CAMERAS},
            **{f"{camera}_late": cameras.late for camera in CAMERAS},
            **{f"tubes_{way}": torpedoes.turn for way in ("left", "up")},
            **{f"shot_{i}_{way}": torpedoes.scatter for i in range(2) for way in ("left", "up")},
        }
        drawn = {name: off(name, limit) for name, limit in limits.items()}
        drawn |= {f"{camera}_late": abs(drawn[f"{camera}_late"]) for camera in CAMERAS}
        return Errors(**drawn, dvl_gaps=self.dvl.gaps, dvl_gap=self.dvl.gap)


def _read(name: str) -> tuple[Path, dict]:
    """What it leaves out is from the one that it is `like`."""
    presets = Path(get_package_share_directory("sub_sim")) / "config" / "conditions"
    path = next(
        (p for p in (presets / f"{name}.yaml", Path(name).expanduser()) if p.is_file()), None
    )
    if path is None:
        there = ", ".join(sorted(p.stem for p in presets.glob("*.yaml")))
        raise ValueError(f"there are no conditions {name!r}: they are {there}, or a file's path")
    try:
        told = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: {e}") from e
    if not isinstance(told, dict):
        raise ValueError(f"{path} does not name any conditions")
    if (like := told.pop("like", None)) is None:
        return path, told
    _, base = _read(like)
    both = {
        group: {**base[group], **told[group]}
        for group in told
        if isinstance(told[group], dict) and isinstance(base.get(group), dict)
    }
    return path, {**base, **told, **both}


def pretended(vehicle: Vehicle, grabber: str) -> list[str]:
    """What it has only in the simulator: its description says that it is not fitted."""
    if grabber == "false" and "grabber" in vehicle.capabilities:
        raise ValueError(f"grabber:=false, but {vehicle.name}'s description says that it has one")
    return ["grabber"] if grabber == "true" and "grabber" not in vehicle.capabilities else []
