"""Set and show what the next release runs.

    run_config                                 show it
    run_config search tails                    role SEARCH, released with the gate behind
    run_config competition survey heads left   released with the gate to the vehicle's left
    run_config map=last 12:30 record           last run's course map, 12 min 30 s, recorded

Words, in any order and case:
    survey | search                   the role ("repair" and "rescue" are the same two)
    tails | heads left | heads right  the coin flip; heads needs the vehicle's side the gate is on
    ahead | gate=DEGREES | unknown    no coin flip; a bearing, positive to the left; not known
    a mission's name, mission=NAME    one of sub_mission's, or an XML file
    map=NAME | map=last | map=none    a course map: config/courses, or the newest in maps/
    pinger=30k | pinger=off           our course's pinger, for a vehicle with hydrophones
    12:30                             how long the run may take
    record | no-record                whether the stack records

It changes what is named and nothing else: at once in the running stack, which takes it up at the
next release, and in ~/.config/thalassic/run.env, which the next start of the stack reads
(scripts/stack.sh, so the service too). It then reads back what the stack has. A word it does not
know changes nothing.
"""

import argparse
import difflib
import math
import os
import re
import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

from sub_bringup import host, workspace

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
    "course_map": "",
    "pinger_frequency": 0.0,  # [Hz], 0: not listening
    "run_time": 900.0,  # [s]
    "record": True,
}
LABELS = {
    "mission": "mission",
    "role": "role",
    "start_heading": "gate",
    "course_map": "course map",
    "pinger_frequency": "pinger",
    "run_time": "run time",
    "record": "recording",
}
# Where the running stack takes them up: by node, each argument's parameter
SUPERVISOR = "sub_mission_restart"
NODES = {
    SUPERVISOR: {name: name for name in ("mission", "role", "start_heading", "run_time")},
    "sub_vision": {
        "course_map": "course_map",
        "start_heading": "start_heading",
    },  # tells our gate by it
    "recorder": {"record": "record"},
    "ping_detector": {"pinger_frequency": "frequency"},
}
# [s]. Nodes are found one by one, and on a busy computer some of them seconds after the others: one
# that has to take a change is only said to be missing after DISCOVERY, any other SETTLE after the
# last was found
DISCOVERY, SETTLE, ANSWER = 5.0, 1.5, 2.0
# sub_mission_restart loads a new mission, to check it, before it answers
CHECKED = 35.0


def missions() -> list[str]:
    try:
        folder = Path(get_package_share_directory("sub_mission")) / "resources" / "missions"
    except PackageNotFoundError:
        return []
    return sorted(p.stem for p in folder.glob("*.xml") if p.exists())


def course_maps() -> dict[str, Path]:
    """By name: the installed ones, and those that runs wrote, `last` being the newest."""
    written = sorted((workspace.root() / "maps").glob("*.yaml"), key=lambda p: p.stat().st_mtime)
    maps = {p.stem: p for p in written}
    if written:
        maps["last"] = written[-1]
    try:
        share = Path(get_package_share_directory("sub_bringup"))
    except PackageNotFoundError:
        return maps
    return maps | {p.stem: p for p in sorted((share / "config" / "courses").glob("*.yaml"))}


def _did_you_mean(word: str, known: Iterable[str]) -> str:
    close = difflib.get_close_matches(word.lower(), {k.lower() for k in known}, n=1, cutoff=0.5)
    return f" Did you mean {close[0]}?" if close else ""


def _mission(name: str, missions: Mapping[str, str]) -> str:
    """`missions`: their names, by the same in lower case."""
    if name.lower() in missions:
        return missions[name.lower()]
    path = Path(name).expanduser()
    if path.suffix == ".xml" and path.is_file():
        return str(path.resolve())
    there = f" There is {', '.join(missions.values())}." if missions else ""
    raise ValueError(f"there is no mission {name}.{_did_you_mean(name, missions)}{there}")


def _course_map(name: str, maps: Mapping[str, Path]) -> str:
    if name.lower() in ("", "none"):
        return ""
    path = maps.get(name, Path(name).expanduser())
    if not path.is_file():
        there = f" There is {', '.join(sorted(maps))}." if maps else ""
        raise ValueError(f"there is no course map {name}.{_did_you_mean(name, maps)}{there}")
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
        raise ValueError(f"gate={text}: a bearing is -180 to 180 degrees, positive to the left")
    return math.radians(degrees)


def _pinger(text: str) -> float:
    if text.lower() in ("off", "none", "0"):
        return 0.0
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(k?)(?:hz)?", text.lower())
    frequency = float(match[1]) * (1000.0 if match[2] else 1.0) if match else 0.0
    if not 25e3 <= frequency <= 40e3:
        raise ValueError(f"pinger={text}: a pinger is at 25k to 40k, or off")
    return frequency


def parse(words: Iterable[str], missions: Iterable[str], maps: Mapping[str, Path]) -> dict:
    """What the words ask for, by launch argument. Raises ValueError rather than guess."""
    missions = {name.lower(): name for name in missions}
    asked = {}
    coin = ""

    def ask(name: str, value) -> None:
        if name in asked and not same(asked[name], value):
            raise ValueError(f"the {LABELS[name]} is given twice.")
        asked[name] = value

    for word in words:
        key, given, value = word.partition("=")
        key = key.lower()
        if key == "map" and given:
            ask("course_map", _course_map(value, maps))
        elif key == "mission" and given:
            ask("mission", _mission(value, missions))
        elif key == "gate" and given:
            ask("start_heading", _bearing(value))
        elif key == "pinger" and given:
            ask("pinger_frequency", _pinger(value))
        elif given:
            raise ValueError(f"what is {word}? There is mission=, map=, gate= and pinger=.")
        elif key in ROLES:
            ask("role", ROLES[key])
        elif key in ("heads", "tails"):
            if coin not in ("", key):
                raise ValueError("heads or tails, not both.")
            coin = key
            if key == "tails":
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
        else:
            known = (*ROLES, "heads", "tails", *GATE, "record", "no-record", *missions)
            raise ValueError(f"what is {word}?{_did_you_mean(word, known)}")
    # "Approximately parallel to the gate" (handbook 3.2.1)
    if coin == "heads" and not 45.0 < math.degrees(abs(asked.get("start_heading", 0.0))) < 135.0:
        raise ValueError(
            "heads: is the gate to the vehicle's left, or to its right? Say heads left, or heads right."
        )
    return asked


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-3) or (math.isnan(a) and math.isnan(b))
    return a == b


def to_text(value) -> str:
    """As a launch argument."""
    if isinstance(value, bool):
        return str(value).lower()
    return f"{value:g}" if isinstance(value, float) else value


def from_text(name: str, text: str):
    """Raises ValueError."""
    default = DEFAULTS[name]
    if isinstance(default, bool):
        if text.lower() not in ("true", "false", "1", "0"):
            raise ValueError(f"{name} is true or false, not {text}.")
        return text.lower() in ("true", "1")
    if name == "role" and text not in TITLES:
        raise ValueError(f"the role is {' or '.join(TITLES)}, not {text}.")
    try:
        # YAML's not-a-number is .nan
        return float(text.replace(".nan", "nan")) if isinstance(default, float) else text
    except ValueError:
        raise ValueError(f"{name} is a number, not {text}.") from None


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
    if name == "role":
        return TITLES.get(value, value)
    if name == "course_map":
        return Path(value).stem if value else "none"
    if name == "run_time":
        whole = "" if same(value, DEFAULTS[name]) else " (NOT THE WHOLE 15:00)"
        return f"{int(value) // 60}:{int(value) % 60:02d}{whole}"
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
    return [
        f"  {label:<12}{say(name, values[name])}"
        for name, label in LABELS.items()
        if name in values and (values[name] or name != "pinger_frequency")
    ]


def differences(asked: Mapping, actual: Mapping) -> list[str]:
    return [
        f"  {LABELS[name]:<12}{say(name, value)}, but the stack has {say(name, actual[name])}"
        for name, value in asked.items()
        if name in actual and not same(value, actual[name])
    ]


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

    @property
    def runs_once(self) -> bool:
        """What it was launched with (restart:=false), and nothing after that."""
        return SUPERVISOR not in self.nodes and "sub_mission" in self.nodes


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
    which has up to `discovery` [s] to find the stack's."""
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
        lines = [f"THE STACK {state}. Its next start runs:", *summary(saved)]
        lines.append(unsaved or f"Saved in {file}. To start it: {workspace.task('start')}")
        return lines, bool(saved["mission"]) and not stack.launched and not unsaved

    good = bool(stack.values.get("mission"))
    lines = ["THE NEXT RELEASE RUNS, as the stack itself says:", *summary(stack.values)]
    if stack.running:
        lines.append("A run is going on: this is for the release after it.")
    if stack.runs_once:
        lines.append(
            "It was launched with restart:=false: it runs this once, and takes no changes."
        )
    elif not good:
        lines.append(
            "NO MISSION: it was started without one, or sub_mission_restart died. Name one, then: "
            + workspace.task("restart")
        )

    refused = {name: why for name, why in stack.refused.items() if name in asked}
    for why in dict.fromkeys(refused.values()):  # once for all that were refused together
        lines.append(f"REFUSED, and not changed: {why}")
        lines += [f"  {LABELS[n]:<12}{say(n, asked[n])}" for n in refused if refused[n] == why]
    absent = [n for n in asked if n not in stack.values and n not in refused]
    if not asked.get("pinger_frequency"):  # which takes no node that listens
        absent = [n for n in absent if n != "pinger_frequency"]
    if absent:
        named = ", ".join(LABELS[n] for n in absent)
        lines.append(f"ONLY AFTER A RESTART: {named}. {workspace.task('restart')}")
    wrong = differences({n: v for n, v in asked.items() if n not in refused}, stack.values)
    if wrong:
        lines += ["NOT TAKEN UP:", *wrong]
    if stack.disagreements:
        lines.append(
            f"BUT {'; '.join(stack.disagreements)}. Say it again, or {workspace.task('restart')}"
        )
    if stack.unrecorded:
        lines.append(f"BUT NOTHING IS RECORDED: {stack.unrecorded}. {workspace.task('bags')}")
    good = good and not (refused or absent or wrong or stack.disagreements or stack.unrecorded)

    if unsaved:
        return [*lines, unsaved], False
    # What nobody asked for now: a stack launched by hand, or before the last change
    others = differences({n: v for n, v in saved.items() if n not in asked}, stack.values)
    if others:
        lines += [f"SAVED FOR ITS NEXT START is something else ({file}):", *others]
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

    words = [*args.words, *([args.role] if args.role else [])]
    if args.mission is not None:
        words.append(f"mission={args.mission}")
    path = args.file.expanduser()
    text = load(path)
    try:
        saved = DEFAULTS | {name: from_text(name, text[name]) for name in DEFAULTS if name in text}
        asked = parse(words, missions(), course_maps())
        if asked.get("pinger_frequency") and not _has_hydrophones(args.robot):
            raise ValueError(
                f"{args.robot} has no hydrophones, and its stack would not start with a pinger."
            )
    except ValueError as error:
        print(f"run_config: {error}\nNothing was changed.", file=sys.stderr)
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

    # What the stack refuses would not run after a start either.
    unsaved = ""
    if kept := {name: value for name, value in asked.items() if name not in stack.refused}:
        try:
            save(path, text | {name: to_text(value) for name, value in (saved | kept).items()})
            saved |= kept
        except OSError as error:  # such as a full disk
            unsaved = str(error)
    lines, good = report(asked, saved, stack, path, unsaved)
    print("\n".join(lines))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
