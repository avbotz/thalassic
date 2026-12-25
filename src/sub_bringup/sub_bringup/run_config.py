"""Set and show what the next release runs.

    run_config                                 show it
    run_config search tails                    role SEARCH, released with the gate behind
    run_config competition survey heads left   released with the gate to the vehicle's left
    run_config map=last 12:30 record           last run's course map, 12 min 30 s, recorded
    run_config mission=none                    a release does nothing

Words, in any order and case:
    survey | search                   the role ("repair" and "rescue" are the same two)
    tails | heads left | heads right  the coin flip; heads needs the vehicle's side the gate is on
    ahead | gate=DEGREES | unknown    no coin flip; a bearing, positive to the left; not known
    left-role=survey | =search        whose pictures hang on the gate's left, as seen from the start,
                                      if the vehicle cannot read them; =unknown takes it back
    a mission's name, mission=NAME    one of sub_mission's, or an XML file
    map=NAME | map=last | map=none    a course map: from config/courses or maps/, or the last run's
    pinger=30k | pinger=off           our course's pinger, for a vehicle with hydrophones
    12:30                             how long the run may take
    record | no-record                whether the stack records

It changes what is named and nothing else: at once in the running stack, which takes it up at the
next release, and in ~/.config/thalassic/run.env, which the next start of the stack reads
(scripts/stack.sh, so the service too). It then reads back what the stack has. A word it does not
know changes nothing. It speaks of the stack on the computer it is typed on.
"""

import argparse
import difflib
import math
import os
import platform
import re
import shlex
import sys
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import yaml
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

from sub_bringup import host, workspace
from sub_description.game import load_game

RUN_ENV = Path("~/.config/thalassic/run.env")

ROLES = {"survey": "SURVEY", "repair": "SURVEY", "search": "SEARCH", "rescue": "SEARCH"}
# As the judges say them
TITLES = {"SURVEY": "SURVEY & Repair", "SEARCH": "SEARCH & Rescue"}
# The gate's bearing from the vehicle's heading at the release [deg], positive to the left
GATE = {"ahead": 0.0, "left": 90.0, "right": -90.0, "behind": 180.0, "unknown": math.nan}

# Launch arguments, and what they are without a run.env
DEFAULTS = {
    "mission": "",
    "role": "SURVEY",
    "start_heading": math.nan,  # [rad]
    "left_role": "",  # nobody has said
    "course_map": "",
    "pinger_frequency": 0.0,  # [Hz], 0: not listening
    "run_time": load_game().limits["run_time"],  # [s]
    "record": True,
}
# Those that the launch files take `none` for: the simulator has a course map of its own if it is
# given nothing
NONE = ("mission", "course_map")
# What the words can make of the numbers. In a run.env that was written by hand, degrees would pass
# for radians
RANGES = {
    "start_heading": (-3.15, 3.15),
    "pinger_frequency": (0.0, 40e3),
    "run_time": (1.0, 5999.0),
}
# The words that take a value, and such words
KEYS = {
    "mission": "mission=gate, or mission=none",
    "map": "map=last, map=NAME or map=none",
    "gate": "gate=90, in degrees to the left",
    "left-role": "left-role=survey or left-role=search",
    "pinger": "pinger=35k or pinger=off",
}
# Launch arguments that have other names here
ELSEWISE = {
    "course-map": "map=NAME",
    "start-heading": "tails, heads left, heads right, ahead or gate=DEGREES",
    "pinger-frequency": "pinger=35k",
    "record": "record or no-record",
    "run-time": "the time alone, such as 8:30",
}
LABELS = {
    "mission": "mission",
    "role": "role",
    "start_heading": "gate",
    "left_role": "gate's left",
    "course_map": "course map",
    "pinger_frequency": "pinger",
    "run_time": "run time",
    "record": "recording",
}
# Where the running stack takes them up: by node, each argument's parameter
SUPERVISOR = "sub_mission_restart"
NODES = {
    SUPERVISOR: {
        name: name for name in ("mission", "role", "start_heading", "left_role", "run_time")
    },
    "sub_vision": {
        "course_map": "course_map",
        "start_heading": "start_heading",
    },  # tells our gate by it
    "recorder": {"record": "record"},
    "ping_detector": {"pinger_frequency": "frequency"},
}
# The simulator's own nodes, of which some are there long before others. It turns the vehicle as the
# coin fell, and its crew looks whose pictures hang where, when it starts
SIMULATOR = "sim_"
# [s]. Nodes are found one by one, and on a busy computer some of them seconds after the others: one
# that has to take a change is only said to be missing after DISCOVERY, any other SETTLE after the
# last was found
DISCOVERY, SETTLE, ANSWER = 5.0, 1.5, 2.0
# sub_mission_restart loads a new mission, to check it, before it answers
CHECKED = 35.0
# [s] A course map that a run wrote longer ago is probably another slot's, perhaps another course's
OLD = 3 * 3600.0


def missions() -> list[str]:
    try:
        folder = Path(get_package_share_directory("sub_mission")) / "resources" / "missions"
    except PackageNotFoundError:
        return []
    return sorted(p.stem for p in folder.glob("*.xml") if p.exists())


def _made(course_map: Path) -> float | None:
    """When a run wrote it [s], by the name that sub_vision gives: copying it changes its file's
    time. None if somebody made it by hand."""
    try:
        return datetime.strptime(course_map.stem, "%Y-%m-%d_%H-%M-%S").timestamp()
    except ValueError:
        return None


def course_maps() -> dict[str, Path]:
    """By name: the installed ones, and before those what is in maps/, where the crew copies one to
    measure it anew. `last` is the newest that a run wrote."""
    folders = [workspace.root() / "maps"]
    try:
        share = Path(get_package_share_directory("sub_bringup"))
        folders.insert(0, share / "config" / "courses")
    except PackageNotFoundError:
        pass
    maps = {p.stem: p for folder in folders for p in sorted(folder.glob("*.yaml"))}
    if written := [p for p in maps.values() if _made(p) is not None]:
        maps["last"] = max(written, key=_made)
    return maps


def _is_old(made: float) -> bool:
    """Also if it is from later than now: then the clock has gone back since."""
    return not -60.0 <= time.time() - made <= OLD


def _is_todays(made: float) -> bool:
    return date.fromtimestamp(made) == date.today()


def is_doubtful(course_map: Path) -> bool:
    """Whether it is probably not of the run before: one that never saw its gate writes no map, and
    the last that there is is then an older one."""
    made = _made(course_map)
    return made is not None and _is_old(made)


def about_map(course_map: Path) -> str:
    """Its name, how old it is if a run wrote it, and how much is in it."""
    try:
        props = len(yaml.safe_load(course_map.read_text())["props"] or ())
        changed = datetime.fromtimestamp(course_map.stat().st_mtime)
    except (KeyError, OSError, TypeError, yaml.YAMLError):
        return f"{course_map.stem}, WHICH CANNOT BE READ ANY MORE"
    said = [course_map.stem]
    if (made := _made(course_map)) is not None:
        age, unit = (time.time() - made) / 60.0, "min"
        for more, larger in ((60.0, "h"), (24.0, "days")):
            if age < 2 * more:
                break
            age, unit = age / more, larger
        said.append(f"{max(age, 0.0):.0f} {unit} {'OLD' if _is_old(made) else 'old'}")
        if _is_old(made) and not _is_todays(made):
            said.append("NOT FROM TODAY")
    elif course_map.parent.name != "courses":  # whose files have the time of a clone or a deploy
        said.append(f"changed on {changed:%Y-%m-%d}")
    return ", ".join([*said, f"{props} prop{'' if props == 1 else 's'}"])


def _did_you_mean(word: str, known: Iterable[str]) -> str:
    names, word = {name.lower(): name for name in known}, word.lower()
    close = [name for name in names if len(word) > 1 and word in name][:3]
    close = close or difflib.get_close_matches(word, names, n=1, cutoff=0.6)
    return f" Did you mean {' or '.join(names[name] for name in close)}?" if close else ""


def _mission(name: str, missions: Mapping[str, str]) -> str:
    """`missions`: their names, by the same in lower case."""
    if name.lower() == "none":
        return ""
    if name.lower() in missions:
        return missions[name.lower()]
    path = Path(name).expanduser()
    if path.suffix == ".xml" and path.is_file():
        return str(path.resolve())
    there = f" There is {', '.join(missions.values())}, or none." if missions else ""
    raise ValueError(f"there is no mission {name}.{_did_you_mean(name, missions.values())}{there}")


def _course_map(name: str, maps: Mapping[str, Path]) -> str:
    if name.lower() == "none":
        return ""
    path = {known.lower(): path for known, path in maps.items()}.get(
        name.lower().removesuffix(".yaml"), Path(name).expanduser()
    )
    if name.lower() == "last" and "last" not in maps:
        raise ValueError(
            "map=last: no run has written a map yet, as one does that saw its gate. Say map=none."
        )
    if name.lower() == "last" and is_doubtful(path) and not _is_todays(_made(path)):
        raise ValueError(
            f"map=last: the last that a run wrote is {about_map(path)}. If this is the same "
            f"course, map={path.stem}; else map=none."
        )
    if not path.is_file():
        # Not each run's
        named = [known for known, path in maps.items() if known == "last" or _made(path) is None]
        there = f" There is {', '.join(sorted(named))}, or none." if named else ""
        raise ValueError(f"there is no course map {name}.{_did_you_mean(name, named)}{there}")
    try:
        if not isinstance(yaml.safe_load(path.read_text()).get("props"), dict):
            raise ValueError("it has no props")
    except (AttributeError, OSError, ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{path} is not a course map: {error}") from error
    return str(path.resolve())


def _bearing(text: str) -> float:
    try:
        degrees = float(text)
    except ValueError:
        degrees = math.nan
    if not abs(degrees) <= 180.0:
        raise ValueError(
            f"gate={text}: a bearing is -180 to 180 degrees, positive to the left. "
            "For the coin say tails, heads left or heads right; if nobody can tell, unknown."
        )
    return math.radians(degrees)


def _left_role(text: str) -> str:
    if text.lower() == "unknown":
        return ""
    if text.lower() not in ROLES:
        raise ValueError(f"left-role={text}: it is left-role=survey, =search or =unknown.")
    return ROLES[text.lower()]


def _pinger(text: str) -> float:
    if text.lower() in ("off", "none", "0"):
        return 0.0
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(k?)(?:hz)?", text.lower())
    frequency = float(match[1]) * (1000.0 if match[2] else 1.0) if match else 0.0
    if not 25e3 <= frequency <= 40e3:
        raise ValueError(f"pinger={text}: a pinger is at 25k to 40k, or off")
    return frequency


def _control_parameters(name: str) -> tuple[list[str], str] | None:
    """sub_control's parameter of this name, or those of the vehicle's that have it as a part, and
    which file they are in."""

    def flat(values: dict, above: str = "") -> Iterator[str]:
        for key, value in values.items():
            if isinstance(value, dict):
                yield from flat(value, f"{above}{key}.")
            else:
                yield f"{above}{key}"

    folder = Path(get_package_share_directory("sub_bringup")) / "config" / "control"
    for file in ("vehicle.yaml", "gains.yaml"):
        values = yaml.safe_load((folder / file).read_text())["/**"]["ros__parameters"]
        found = [
            parameter
            for parameter in flat(values)
            if parameter == name or (file == "vehicle.yaml" and name in parameter.split("."))
        ]
        if found:
            return found, f"config/control/{file}"
    return None


def _instead(word: str, missions: Mapping[str, str], maps: Mapping[str, Path]) -> str:
    """What to type instead of a word that is none."""
    key, given, value = word.partition("=")
    key = key.lower().replace("_", "-").removesuffix(":")
    if given:
        if key in ELSEWISE:
            return f"{word}: here that is {ELSEWISE[key]}."
        if "left" in key or "right" in key:  # and not the role that the run takes
            return f"{word}: whose pictures hang on the gate's left is {KEYS['left-role']}."
        # Not at the top, as it takes a moment
        from sub_bringup.entities import common_launch_arguments

        argument = key.replace("-", "_")
        if argument in {a.name for a in common_launch_arguments()} - DEFAULTS.keys():
            return (
                f"{word}: that goes into {RUN_ENV} by hand, as {argument.upper()}={value}, and "
                f"counts after {workspace.task('restart')}"
            )
        if found := _control_parameters(argument):
            return (
                f"{word}: that is sub_control's {' or '.join(found[0])}, in {found[1]}, and counts "
                f"after {workspace.task('restart')}"
            )
        try:
            parse([value], missions.values(), maps)
            return f"{word}: say only {value}."
        except ValueError as error:
            if value.lower() in {*GATE, "heads"}:
                return str(error)
        return f"what is {word}? With a = there is {', '.join(f'{k}=' for k in KEYS)}."
    if key in KEYS:
        return f"what is {word}? It takes a value: {KEYS[key]}."
    if re.fullmatch(r"[\d.]+k(hz)?", key):
        return f"what is {word}? A pinger is pinger={word}."
    if re.fullmatch(r"-?[\d.:,]+(m|min|minutes|s|sec|seconds)?", key):
        return f"what is {word}? A time is minutes:seconds, such as 8:00; a bearing is gate=90."
    if re.fullmatch(r"last|off|none|no(-?(map|mission|pinger))?", key):
        return f"what is {word}? Say map=last, map=none, mission=none, pinger=off or no-record."
    if key in ("start", "stop", "restart", "status", "logs", "reset", "preflight", "bags"):
        return f"{word} is a command of its own: {workspace.task(key)}"
    known = (*ROLES, "heads", "tails", *GATE, "record", "no-record", *missions.values())
    if close := _did_you_mean(word, known):
        return f"what is {word}?{close}"
    return (
        f"what is {word}? There is survey, search; tails, heads left, heads right, ahead, unknown; "
        f"a time such as 8:00; record, no-record; and {', '.join(f'{k}=' for k in KEYS)}."
    )


def _only_one_meaning(said: set[str]) -> None:
    """Raises ValueError for words that are two things at a tired crew's dock."""
    place = next((word for word in GATE if word in said), "")
    coin = f"heads {place}" if place in ("left", "right") else place
    if {"heads", "tails"} <= said:
        raise ValueError("heads or tails, not both.")
    if place and "gate" in said:
        raise ValueError(
            f"gate {place}: the mission called gate, or where the gate is? For the mission say "
            f"mission=gate; for the place say {coin}, without the word gate."
        )
    if coin != place and "tails" in said:
        raise ValueError("tails is away from the gate, to neither side of it: say only tails.")
    if coin != place and "heads" not in said:
        raise ValueError(
            f"{place} alone may be two things. If the coin fell heads and the gate is on the "
            f"vehicle's {place}: {coin}. If it is about the pictures on the gate, say whose hang on "
            "its left: left-role=survey or left-role=search."
        )


def parse(words: Iterable[str], missions: Iterable[str], maps: Mapping[str, Path]) -> dict:
    """What the words ask for, by launch argument. Raises ValueError rather than guess."""
    words, missions = list(words), {name.lower(): name for name in missions}
    said = {word.lower() for word in words}
    _only_one_meaning(said)
    asked = {}

    def ask(name: str, value) -> None:
        if name in asked and not same(asked[name], value):
            both = f"{say(name, asked[name])}, and {say(name, value)}"
            raise ValueError(f"the {LABELS[name]} is given twice: {both}.")
        asked[name] = value

    for word in words:
        key, given, value = word.partition("=")
        key = key.lower()
        if given or key == "no_record":
            key = key.replace("_", "-").removesuffix(":")
        if given and not value and key in KEYS:
            raise ValueError(f"{word} and then? {KEYS[key]}.")
        if key == "map" and given:
            ask("course_map", _course_map(value, maps))
        elif key == "mission" and given:
            ask("mission", _mission(value, missions))
        elif key == "gate" and given:
            ask("start_heading", _bearing(value))
        elif key == "left-role" and given:
            ask("left_role", _left_role(value))
        elif key == "pinger" and given:
            ask("pinger_frequency", _pinger(value))
        elif given:
            raise ValueError(_instead(word, missions, maps))
        elif key in ROLES:
            ask("role", ROLES[key])
        elif key == "tails":
            ask("start_heading", math.pi)
        elif key in GATE:
            ask("start_heading", math.radians(GATE[key]))
        elif match := re.fullmatch(r"(\d{1,2}):([0-5]\d)", key):
            seconds = 60 * int(match[1]) + int(match[2])
            if not seconds:
                raise ValueError("a run of 0:00 is none.")
            ask("run_time", float(seconds))
        elif key in ("record", "no-record"):
            ask("record", key == "record")
        elif key in missions or key.endswith(".xml"):
            ask("mission", _mission(word, missions))
        elif key != "heads":
            raise ValueError(_instead(word, missions, maps))
    # "Approximately parallel to the gate" (handbook 3.2.1)
    parallel = 45.0 < math.degrees(abs(asked.get("start_heading", 0.0))) < 135.0
    if "heads" in said and not parallel:
        raise ValueError(
            "heads: is the gate to the vehicle's left, or to its right? Say heads left, or heads "
            "right."
        )
    return asked


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-3) or (math.isnan(a) and math.isnan(b))
    return a == b


def to_text(name: str, value) -> str:
    """As a launch argument."""
    if isinstance(value, bool):
        return str(value).lower()
    if value == "" and name in NONE:
        return "none"
    return f"{value:g}" if isinstance(value, float) else value


def from_text(name: str, text: str):
    """Raises ValueError. Nothing stands for the default, as for stack.sh."""
    default = DEFAULTS[name]
    if not text:
        return default
    if name in NONE and text == "none":
        return ""
    if isinstance(default, bool):
        if text.lower() not in ("true", "false", "1", "0"):
            raise ValueError(f"{name} is true or false, not {text}.")
        return text.lower() in ("true", "1")
    if name in ("role", "left_role") and text not in TITLES:
        raise ValueError(f"{name} is {' or '.join(TITLES)}, not {text}.")
    if not isinstance(default, float):
        return text
    try:
        # YAML's not-a-number is .nan
        value = float(text.replace(".nan", "nan"))
    except ValueError:
        raise ValueError(f"{name} is a number, not {text}.") from None
    low, high = RANGES[name]
    if not (low <= value <= high or (math.isnan(value) and math.isnan(default))):
        raise ValueError(f"{name} is {low:g} to {high:g}, not {text}.")
    return value


def load(path: Path) -> dict[str, str]:
    """The launch arguments saved there, as text; empty if none are."""
    if not path.is_file():
        return {}
    lines = (line.partition("=") for line in path.read_text().splitlines())
    return {
        key.strip().lower(): value.strip()
        for key, given, value in lines
        if given and not key.lstrip().startswith("#")
    }


def save(path: Path, values: Mapping[str, str]) -> None:
    """All at once: a start of the stack never reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    lines = [
        "# Launch arguments of the next start of the stack (scripts/stack.sh, thalassic.service).",
        "# run_config sets and checks these. Others, such as GAINS or BAG_DIR, are added by hand.",
        *(f"{key.upper()}={value}" for key, value in values.items()),
    ]
    # Both on the disk before this returns: the battery may be unplugged next.
    with part.open("w") as file:
        file.write("\n".join(lines) + "\n")
        file.flush()
        os.fsync(file.fileno())
    part.replace(path)
    folder = os.open(path.parent, os.O_RDONLY)
    os.fsync(folder)
    os.close(folder)


def say(name: str, value) -> str:
    """A value as the crew reads it out."""
    if name == "mission":
        return value or "NONE: a release does nothing"
    if name in ("role", "left_role"):
        return TITLES.get(value, value) or "not said: the mission looks for itself"
    if name == "course_map":
        return about_map(Path(value)) if value else "none"
    if name == "run_time":
        whole = DEFAULTS[name]
        said = f"{int(value) // 60}:{int(value) % 60:02d}"
        if same(value, whole):
            return said
        than = "NOT THE WHOLE" if value < whole else "MORE THAN A RUN'S"
        return f"{said} ({than} {int(whole) // 60}:{int(whole) % 60:02d})"
    if name == "record":
        return "ON" if value else "OFF"
    if name == "pinger_frequency":
        return f"{value / 1e3:g} kHz" if value else "not listened for"
    if math.isnan(value):
        return "UNKNOWN: it searches all around"
    degrees = round(math.degrees(math.remainder(value, math.tau)))
    side = "LEFT" if degrees > 0 else "RIGHT"
    return {
        0: "AHEAD of the vehicle",
        90: "to the vehicle's LEFT (heads)",
        -90: "to the vehicle's RIGHT (heads)",
        180: "BEHIND the vehicle (tails)",
        -180: "BEHIND the vehicle (tails)",
    }.get(degrees, f"{abs(degrees)} degrees to the vehicle's {side}")


def summary(values: Mapping) -> list[str]:
    seldom = ("pinger_frequency", "left_role")
    return [
        f"  {label:<12}{say(name, values[name])}"
        for name, label in LABELS.items()
        if name in values and (values[name] or name not in seldom)
    ]


def differences(asked: Mapping, actual: Mapping) -> dict[str, str]:
    """By launch argument, as lines."""
    return {
        name: f"  {LABELS[name]:<12}{say(name, value)}, but the stack has {say(name, actual[name])}"
        for name, value in asked.items()
        if name in actual and not same(value, actual[name])
    }


def fell_alike(heading: float, other: float) -> bool:
    """Whether both are the same way for the coin to fall, or both unknown. In the simulator the
    seed says to which side heads is, and a dock does not quite face its gate."""
    if math.isnan(heading) or math.isnan(other):
        return math.isnan(heading) and math.isnan(other)
    a, b = (abs(round(math.remainder(h, math.tau) / (math.pi / 2))) for h in (heading, other))
    return a == b


@dataclass
class Stack:
    """What the running stack has."""

    nodes: list[str] = field(default_factory=list)  # in the robot's namespace
    values: dict = field(default_factory=dict)  # by launch argument
    refused: dict[str, str] = field(default_factory=dict)  # by launch argument: why
    disagreements: list[str] = field(default_factory=list)  # between two of its nodes
    unrecorded: str = ""  # why no bag is written although recording is on
    running: bool = False  # a mission, now
    launched: bool = False  # a launch of this workspace runs on this computer
    elsewhere: bool = False  # it may be another computer's

    @property
    def runs_once(self) -> bool:
        """What it was launched with (restart:=false), and nothing after that."""
        return SUPERVISOR not in self.nodes and "sub_mission" in self.nodes

    @property
    def simulated(self) -> bool:
        return any(name.startswith(SIMULATOR) for name in self.nodes)

    @property
    def twice(self) -> list[str]:
        """The nodes of two stacks, of which either may have answered."""
        return sorted({name for name in self.nodes if name in NODES and self.nodes.count(name) > 1})


def wait_for(node, future, timeout: float):
    """The answer, or None."""
    import rclpy

    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    return future.result() if future.done() else None


def read_parameters(node, client, names: Iterable[str]) -> dict:
    """Those it has."""
    from rclpy.parameter import parameter_value_to_python

    def read(names: list[str]) -> list:
        answer = wait_for(node, client.get_parameters(names), ANSWER)
        return answer.values if answer else []

    names = list(names)
    found = read(names)
    if len(found) != len(names):  # rclcpp answers nothing at all if it does not know one of them
        found = [next(iter(read([name])), None) for name in names]
    pairs = zip(names, found, strict=True)
    return {name: parameter_value_to_python(value) for name, value in pairs if value and value.type}


def find_nodes(node, robot: str, changes: Mapping, discovery: float) -> list[str]:
    """The names in the robot's namespace."""
    import rclpy

    always = set(NODES) - {"ping_detector"}
    needed = {name for name, takes in NODES.items() if changes.keys() & takes.keys()} - {SUPERVISOR}
    names, began = [], time.monotonic()
    changed = began
    while True:
        rclpy.spin_once(node, timeout_sec=0.05)
        now = time.monotonic()
        found = [n for n, space in node.get_node_names_and_namespaces() if space == f"/{robot}"]
        if len(found) != len(names):
            names, changed = found, now
        there = set(names)
        settled = there & {SUPERVISOR, "sub_mission"} and now > changed + SETTLE
        if always <= there or (settled and needed <= there) or now > began + discovery:
            return names


def ask_stack(node, robot: str, changes: Mapping, discovery: float = DISCOVERY) -> Stack:
    """Sets the changes in the running stack, and reads back what it then has. `node`: any of ours,
    which has up to `discovery` [s] to find the stack's. One on another computer is only read: its
    next start would not know of the changes. In a shell that hears those, even a simulator here
    says nothing about whose stack it has found."""
    # Not at the top: a mistyped word is answered at once.
    from rclpy.parameter import Parameter
    from rclpy.parameter_client import AsyncParameterClient
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile

    from sub_mission_interfaces.msg import MissionStatus

    stack = Stack(launched=bool(host.launches(workspace.root())))

    def on_status(msg: MissionStatus) -> None:
        # sub_mission_restart waits for the next release also while a mission runs.
        if msg.state != MissionStatus.WAITING:
            stack.running = msg.state == MissionStatus.RUNNING

    latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    status = node.create_subscription(MissionStatus, f"/{robot}/mission/status", on_status, latched)
    stack.nodes = find_nodes(node, robot, changes, discovery)
    stack.elsewhere = bool(stack.nodes) and host.hears_others() and not host.is_vehicle()
    if stack.elsewhere:
        changes = {}
    if stack.simulated:  # nobody has turned the vehicle as the crew says
        changes = {name: value for name, value in changes.items() if name != "start_heading"}
    for name, parameters in NODES.items():
        if name == SUPERVISOR and stack.runs_once:
            name = "sub_mission"
        if name not in stack.nodes:
            continue
        client = AsyncParameterClient(node, f"/{robot}/{name}")
        asked = [argument for argument in parameters if argument in changes]
        if not client.wait_for_services(timeout_sec=ANSWER):
            stack.refused |= dict.fromkeys(asked, f"{name} does not answer")
            continue
        has = read_parameters(node, client, parameters.values())
        asked = [argument for argument in asked if parameters[argument] in has]
        if asked and name != "sub_mission":  # which would take them, and never look at them again
            request = [Parameter(parameters[a], value=changes[a]) for a in asked]
            answer = wait_for(node, client.set_parameters_atomically(request), CHECKED)
            if answer is None or not answer.result.successful:
                why = answer.result.reason if answer else f"{name} did not answer"
                stack.refused |= dict.fromkeys(asked, why)
            has = read_parameters(node, client, parameters.values())
        for argument, parameter in parameters.items():
            if parameter not in has:
                continue
            value = stack.values.setdefault(argument, has[parameter])
            if not same(value, has[parameter]):
                other = f"{name} has the {LABELS[argument]} {say(argument, has[parameter])}"
                stack.disagreements.append(other)
        if name == "recorder" and has.get("record"):
            stack.unrecorded = read_parameters(node, client, ["problem"]).get("problem", "")
    node.destroy_subscription(status)
    return stack


def report(
    asked: Mapping, saved: Mapping, stack: Stack, path: Path, unsaved: str = ""
) -> tuple[list[str], bool]:
    """What to print, and whether the next release runs what was asked. `unsaved`: why `saved`, what
    is in the file `path`, does not have it."""
    file = str(path).replace(str(Path.home()), "~")
    if unsaved:
        unsaved = f"NOT SAVED: its next start does not have this. {unsaved}"
    if not stack.nodes:
        state = "DOES NOT ANSWER (yet?)" if stack.launched else "IS NOT RUNNING"
        lines = [f"THE STACK {state} on {platform.node()}. Its next start runs:", *summary(saved)]
        lines.append(unsaved or f"Saved in {file}. To start it: {workspace.task('start')}")
        chosen = bool(saved["mission"]) or "mission" in asked
        return lines, chosen and not stack.launched and not unsaved

    mission = stack.values.get("mission")
    good = bool(mission) or (mission == "" and asked.get("mission") == "")
    runs = "RUNS" if mission else "DOES NOTHING"
    where = " OF THE SIMULATOR" if stack.simulated else ""
    lines = [f"THE NEXT RELEASE{where} {runs}, as the stack itself says:", *summary(stack.values)]
    if stack.elsewhere:
        note = f"It runs on another computer than {platform.node()}."
        if stack.simulated:
            note = "To change a simulator here, open a shell without THALASSIC_DISCOVERY."
        return [*lines, note], good
    if stack.running:
        lines.append("A run is going on: this is for the release after it.")
    if stack.runs_once:
        lines.append(
            "It was launched with restart:=false: it runs this once, and takes no changes. "
            f"{workspace.task('restart')} begins the next run with them."
        )
    elif mission is None:
        lines.append(
            f"NO MISSION: there is no {SUPERVISOR} to run one. It died, or the stack was launched "
            f"with restart:=false. {workspace.task('logs')}, {workspace.task('restart')}"
        )
    elif not good:
        lines.append(f"NO MISSION IS CHOSEN: {workspace.task('run_config')} competition")

    if stack.simulated and (has := stack.values.get("start_heading")) is not None:
        asked, saved = (
            {n: has if n == "start_heading" and fell_alike(v, has) else v for n, v in some.items()}
            for some in (asked, saved)
        )
    if stack.simulated and not saved["left_role"]:
        saved = {name: value for name, value in saved.items() if name != "left_role"}
    refused = {name: why for name, why in stack.refused.items() if name in asked}
    for why in dict.fromkeys(refused.values()):  # once for all that were refused together
        lines.append(f"REFUSED, and not changed: {why}")
        lines += [f"  {LABELS[n]:<12}{say(n, asked[n])}" for n in refused if refused[n] == why]
    absent = [n for n in asked if n not in stack.values and n not in refused]
    if not asked.get("pinger_frequency"):  # which takes no node that listens
        absent = [n for n in absent if n != "pinger_frequency"]
    wrong = {n: v for n, v in asked.items() if n not in refused}
    turned = stack.simulated and differences(wrong, stack.values).get("start_heading")
    if turned:
        absent.append("start_heading")
        del wrong["start_heading"]
        lines.append("The simulator turns the vehicle as the coin fell only when it starts.")
    if absent:
        named = ", ".join(LABELS[n] for n in absent)
        lines.append(f"ONLY AFTER A RESTART: {named}. {workspace.task('restart')}")
    if wrong := differences(wrong, stack.values):
        lines += ["NOT TAKEN UP:", *wrong.values()]
    if stack.twice:
        lines.append(
            f"BUT TWO STACKS ANSWER, or a node has just died: there are two "
            f"{', '.join(stack.twice)}. Say it again; if it stays, {workspace.task('reset')}, then "
            f"{workspace.task('start')}"
        )
    if stack.disagreements:
        lines.append(
            f"BUT {'; '.join(stack.disagreements)}. Say it again, or {workspace.task('restart')}"
        )
    if stack.unrecorded:
        lines.append(f"BUT NOTHING IS RECORDED: {stack.unrecorded}. {workspace.task('bags')}")
    good = good and not (refused or absent or wrong or stack.twice)
    good = good and not (stack.disagreements or stack.unrecorded)

    if unsaved:
        return [*lines, unsaved], False
    # What nobody asked for now: a stack launched by hand, or before the last change
    others = differences({n: v for n, v in saved.items() if n not in asked}, stack.values)
    if others:
        lines += [f"SAVED FOR ITS NEXT START is something else ({file}):", *others.values()]
        lines.append("To run what is saved: run_config --apply")
    elif good:
        lines.append(f"The same is saved for its next start, in {file}.")
    return lines, good


def _has_hydrophones(robot: str) -> bool:
    from sub_description.vehicle import load_vehicle

    return "hydrophones" in load_vehicle(robot).capabilities


def main(argv=None) -> int:
    doc = (__doc__ or "").partition("\n\n")
    parser = argparse.ArgumentParser(
        prog="run_config",
        description=doc[0],
        epilog=doc[2],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("words", nargs="*", help="what to change, see below; none only shows it")
    parser.add_argument("--mission", metavar="NAME", help="the same as mission=NAME")
    parser.add_argument("--role", type=str.lower, choices=ROLES, help="the same as the word")
    parser.add_argument("--apply", action="store_true", help="set all that is saved in the stack")
    parser.add_argument("--robot", default="marlin_v3", help="robot_name (the namespace)")
    parser.add_argument("--file", type=Path, default=RUN_ENV, help=f"instead of {RUN_ENV}")
    args = parser.parse_args(argv)
    typed = sys.argv[1:] if argv is None else argv
    if instead := workspace.wrong_environment("run_config", typed):
        print(f"run_config: {instead}", file=sys.stderr)
        return 2

    words = [*args.words, *([args.role] if args.role else [])]
    if args.mission is not None:
        words.append(f"mission={args.mission}")
    path = args.file.expanduser()
    text = load(path)
    try:
        asked = parse(words, missions(), course_maps())
        if asked.get("pinger_frequency") and not _has_hydrophones(args.robot):
            raise ValueError(
                f"{args.robot} has no hydrophones, and its stack would not start with a pinger."
            )
    except ValueError as error:
        print(f"run_config: {error}\nNothing was changed.", file=sys.stderr)
        return 2
    saved = dict(DEFAULTS)
    for name in filter(text.get, DEFAULTS):
        try:
            saved[name] = from_text(name, text[name])
        except ValueError as error:
            if name in asked:  # which takes its place
                continue
            say_here = ELSEWISE | {"role": "survey or search", "left-role": KEYS["left-role"]}
            print(
                f"run_config: in {path}, {error} To mend it, say here "
                f"{say_here[name.replace('_', '-')]}.\nNothing was changed.",
                file=sys.stderr,
            )
            return 2
    if args.apply:
        asked = saved | asked

    import rclpy

    rclpy.init(args=[])
    node = rclpy.create_node("run_config", start_parameter_services=False)
    try:
        stack = ask_stack(node, args.robot, asked)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if (reason := stack.refused.get("mission")) and (
        error := workspace.mission_error(asked["mission"])
    ):
        why = f"mission {asked['mission']} does not load: {error}"
        stack.refused = {n: why if r == reason else r for n, r in stack.refused.items()}

    # What the stack refuses would not run after a start either.
    unsaved = ""
    kept = {name: value for name, value in asked.items() if name not in stack.refused}
    if kept and not stack.elsewhere:
        try:
            values = {name: to_text(name, value) for name, value in (saved | kept).items()}
            save(path, text | values)
            saved |= kept
        except OSError as error:  # such as a full disk
            unsaved = str(error)
    lines, good = report(asked, saved, stack, path, unsaved)
    print("\n".join(lines))
    is_vehicles = stack.elsewhere and not stack.simulated
    if is_vehicles or not (stack.nodes or host.is_vehicle()):
        command = shlex.join(["pixi", "run", "-e", "jetson", "run_config", *words])
        there = f"ssh {workspace.VEHICLE}, cd thalassic, {command}"
        print(f"THIS IS NOT THE VEHICLE. Say it there: {there}")
    if stack.elsewhere and asked:
        print("run_config: nothing was changed.", file=sys.stderr)
        return 2
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
