"""What is off in a pool, and exact in a simulator unless somebody says so: where the vehicle is put
down, what the crew types in, where the props stand, the gyro, the DVL, the cameras, the torpedo
tubes and what the networks find.

The files in config/conditions say how far off each may be. A run's own errors are drawn from that
by its course and seed: each evenly within its limit, either way, from a random stream of its own.
So none of them moves another or a prop, and two versions of the software get the same ones.
"""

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
    """How far off something may be, either way."""

    def __post_init__(self):
        for name, limit in list(vars(self).items()):
            checked = _checked(f"{type(self).__name__.lower()}: {name}", limit)
            object.__setattr__(self, name, checked)  # a float, as nodes take no 3 for a 3.0


@dataclass(frozen=True)
class Start(Limits):
    position: float  # [m] in x and in y
    turn: float  # [deg]


@dataclass(frozen=True)
class Props(Limits):
    """How far they stand from where the course map has them."""

    DX: float  # [m]
    DY: float
    DZ: float
    DYAW: float  # [rad]
    # By which share of these the paths, the slalom and the octagon are moved too, each as a whole.
    # The scenario's jitter leaves them within 5 cm of the map
    others: float

    @property
    def jitter(self) -> dict[str, float]:
        """As the scenario and sim_launch.py's arguments have it."""
        return {name: getattr(self, name) for name in ("DX", "DY", "DZ", "DYAW")}


@dataclass(frozen=True)
class Gyro(Limits):
    scale: float  # share of every turn
    drift: float  # [deg/min]


@dataclass(frozen=True)
class Dvl(Limits):
    scale: float  # share of the velocity
    turn: float  # [deg] of its mount
    gaps: float  # [1/min] times without bottom lock: so many, and not up to so many
    gap: float  # [s] how long each lasts. sim_dvl_remapper draws when they come


@dataclass(frozen=True)
class Cameras(Limits):
    turn: float  # [deg] of the mount, about each axis
    focal: float  # share of the focal length
    late: float  # [s] a picture is stamped after it was taken, never before


@dataclass(frozen=True)
class Torpedoes(Limits):
    turn: float  # [deg] of both tubes alike, to the side and up
    scatter: float  # [deg] of each shot, on top


@dataclass(frozen=True)
class Networks:
    """`finds`: all, as networks do that were trained for every prop; configured, for those of
    sub_vision's models.yaml; or nothing."""

    quality: Quality
    finds: str

    def __post_init__(self):
        if self.finds not in FINDS:
            raise ValueError(f"networks must be one of {', '.join(FINDS)}, not {self.finds!r}")

    @classmethod
    def of(cls, quality: str, finds: str, **known) -> Networks:
        """`known`: what is known better than the preset has it, by the names of Quality."""
        if quality not in QUALITIES:
            raise ValueError(f"quality must be one of {', '.join(QUALITIES)}, not {quality!r}")
        preset = QUALITIES[quality]
        labels = {c: {**getattr(preset, c), **known[c]} for c in CAMERAS if c in known}
        return cls(replace(preset, **{**known, **labels}), finds)

    def given(self, quality: str, finds: str) -> Networks:
        """With what somebody asked for by name instead, if not empty. The configured networks do as
        well as they were measured, unless they are said to do better."""
        if quality or (finds == "configured" and self.finds != finds):
            return Networks.of(quality or "measured", finds or self.finds)
        return replace(self, finds=finds or self.finds)

    def labels(self, keypoints: bool = False) -> dict[str, dict[str, bool]]:
        """What SimulatedDetector takes as `finds`; `keypoints` is finds_everything's."""
        if self.finds == "all":
            return finds_everything(keypoints)
        if self.finds == "nothing":
            return finds_nothing()
        models = Path(get_package_share_directory("sub_vision")) / "config" / "models.yaml"
        return finds_configured(Config.load(models).networks)

    def describe(self) -> str:
        if self.finds == "nothing":
            return "find nothing"
        which = {"all": "trained for every prop", "configured": "those of models.yaml"}[self.finds]
        rates = [
            f"{which}, which find {self.quality.recall:.0%} of what is in view in each picture"
        ]
        for where, known in (("", self.quality.front), (" from above", self.quality.down)):
            for label, recalls in known.items():
                steps = " and ".join(f"{chance:.0%} to {away:g} m" for away, chance in recalls)
                rates.append(f"{label}{where} {steps}")
        return ", ".join(rates)


@dataclass(frozen=True)
class Conditions:
    name: str
    start: Start
    bearing: float  # [deg] what the crew types in as the gate's
    left_role: str  # told or unknown: whether it says whose pictures hang on the gate's left
    props: Props
    gyro: Gyro
    dvl: Dvl
    cameras: Cameras
    torpedoes: Torpedoes
    networks: Networks
    course_map: str  # auto, the course's own, or none; or as sim_launch.py takes it

    @classmethod
    def load(cls, name: str, given: Mapping[str, str] | None = None) -> Conditions:
        """One of config/conditions by its name, or any file by its path. Of `given`, sim_launch.py's
        arguments, those that are about the same win if they are not empty."""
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
            networks=conditions.networks.given(given.get("quality", ""), given.get("networks", "")),
            course_map=given.get("course_map", conditions.course_map),
        )

    def draw(self, run: object) -> Errors:
        """The errors of one run; `run` is what makes it that one."""

        def off(name: str, limit: float) -> float:
            share = random.Random(f"conditions {run} {name}").uniform(-1.0, 1.0)
            return float(f"{limit * share:.4g}") + 0.0  # as people read it, and without a -0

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

    def describe(self) -> list[str]:
        """What a score assumes that was made in these, for people."""
        props, dvl, cameras, torpedoes = self.props, self.dvl, self.cameras, self.torpedoes
        return [
            f"conditions: {self.name}. Off by at most",
            f"  start     {self.start.position:g} m and {self.start.turn:g} deg,"
            f" and the gate's bearing that the crew types in {self.bearing:g} deg",
            f"  whose pictures hang on the gate's left the crew "
            f"{'knows' if self.left_role == 'told' else 'does not know'}",
            f"  props     {props.DX:g}, {props.DY:g} and {props.DZ:g} m, {props.DYAW:g} rad; the"
            f" paths, the slalom and the octagon {props.others:.0%} of that and 0.05 m",
            f"  gyro      {100 * self.gyro.scale:g} %, {self.gyro.drift:g} deg/min",
            f"  DVL       {100 * dvl.scale:g} %, {dvl.turn:g} deg,"
            f" and {dvl.gaps:g} x {dvl.gap:g} s a minute without bottom lock",
            f"  cameras   {cameras.turn:g} deg, {100 * cameras.focal:g} %, {cameras.late:g} s",
            f"  torpedoes {torpedoes.turn:g} deg, and each {torpedoes.scatter:g} deg more",
            f"networks: {self.networks.describe()}",
            f"course map: {'the course as drawn' if self.course_map == 'auto' else self.course_map}",
        ]


def _read(name: str, *by: Path) -> tuple[Path, dict]:
    """Where it is, and what it says, with all that it leaves out from the one that it is `like`. `by`
    are those that are like this one."""
    presets = Path(get_package_share_directory("sub_sim")) / "config" / "conditions"
    path = next(
        (p for p in (presets / f"{name}.yaml", Path(name).expanduser()) if p.is_file()), None
    )
    if path is None:
        there = ", ".join(sorted(p.stem for p in presets.glob("*.yaml")))
        raise ValueError(f"there are no conditions {name!r}: they are {there}, or a file's path")
    if path in by:
        raise ValueError(f"{path} is `like` itself")
    try:
        told = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: {e}") from e
    if not isinstance(told, dict):
        raise ValueError(f"{path} does not name any conditions")
    if (like := told.pop("like", None)) is None:
        return path, told
    _, base = _read(like, path, *by)
    both = {
        group: {**base[group], **told[group]}
        for group in told
        if isinstance(told[group], dict) and isinstance(base.get(group), dict)
    }
    return path, {**base, **told, **both}


def pretended(vehicle: Vehicle, grabber: str, pinger: str) -> list[str]:
    """What the vehicle has in the simulator although its description says that it is not fitted."""
    if grabber == "false" and "grabber" in vehicle.capabilities:
        raise ValueError(f"grabber:=false, but {vehicle.name}'s description says that it has one")
    asked = [("grabber", grabber == "true"), ("hydrophones", pinger != "off")]
    return [name for name, wanted in asked if wanted and name not in vehicle.capabilities]
