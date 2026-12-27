"""run_config, the whole command: what the crew says is what the running stack has, what its next start
gets, and what is read back to them. What is not clear changes nothing."""

import math
import random
import re
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import rclpy
from launch import LaunchContext
from launch.launch_description_sources import get_launch_description_from_python_launch_file
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
from rclpy.parameter import Parameter
from vehicle import PACKAGE, Vehicle, of_simulator, write

from sub_bringup import entities, host, run_config
from sub_description.game import load_game
from sub_mission_interfaces.msg import MissionStatus

pytestmark = pytest.mark.usefixtures("own_domain")  # nor is a stack already running changed
SUPERVISOR = "sub_mission_restart"
LEFT, RIGHT, BEHIND = math.pi / 2, -math.pi / 2, math.pi
MAP = "sigma: 0.5\nprops:\n  slalom_1: {x: 3.4, y: 0.1, z: -1.2, yaw: 0.0}\n"
# What the parts of a stack that take the crew's words have, by their name for it
TAKES = {
    "mission": [SUPERVISOR],
    "role": [SUPERVISOR],
    "start_heading": [SUPERVISOR, "sub_vision"],
    "left_role": [SUPERVISOR],
    "run_time": [SUPERVISOR],
    "course_map": ["sub_vision"],
    "record": ["recorder"],
}
DEFAULTS = {
    "mission": "competition",
    "role": "SURVEY",
    "start_heading": 0.0,
    "left_role": "",
    "run_time": 900.0,
    "course_map": "",
    "record": True,
}


@pytest.fixture
def vehicle(tmp_path, monkeypatch):
    """Whose stack is not running yet."""
    vehicle = Vehicle(tmp_path, monkeypatch)
    vehicle.topics.streams.clear()
    shutil.rmtree(vehicle.computer / "proc")
    write(vehicle.workspace / "maps" / "Woollett_D1.yaml", MAP)
    yield vehicle
    vehicle.stop()


@pytest.fixture
def say(vehicle, capsys, monkeypatch):
    """Types words after run_config: gives its exit status and all that it prints. Its calls share one
    DDS participant, which is there while a node is: a process's fourth is met only after 3 s."""
    rclpy.init(args=[])
    kept = rclpy.create_node("kept")
    monkeypatch.setattr(rclpy, "init", lambda args: None)
    leave = rclpy.shutdown
    monkeypatch.setattr(rclpy, "shutdown", lambda: None)

    def say(words: str) -> tuple[int, str]:
        # Nobody is there to be waited for
        patience = run_config.DISCOVERY if vehicle.is_up else 0.3
        monkeypatch.setattr(run_config.ask_stack, "__defaults__", (patience,))
        status = run_config.main([*words.split(), "--file", str(vehicle.run_env)])
        out, err = capsys.readouterr()
        return status, out + err

    yield say
    kept.destroy_node()
    leave()


def in_stack(vehicle: Vehicle) -> dict:
    """What it has; its nodes agree."""
    found = {}
    for name, nodes in TAKES.items():
        found[name], *others = [vehicle.has(node, name) for node in nodes]
        assert all(run_config.same(other, found[name]) for other in others), name
    return found


def saved(vehicle: Vehicle) -> dict[str, str]:
    """As scripts/stack.sh reads it."""
    lines = vehicle.run_env.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if not line.startswith("#"))


# What the crew says


@dataclass(frozen=True)
class Phrase:
    words: str
    sets: dict
    read_out: tuple[str, ...]


PHRASES = [
    Phrase(
        "search tails",
        {"role": "SEARCH", "start_heading": BEHIND},
        ("role +SEARCH & Rescue", r"gate +BEHIND the vehicle \(tails\)"),
    ),
    Phrase(
        "Competition SURVEY Heads Left",
        {"mission": "competition", "role": "SURVEY", "start_heading": LEFT},
        ("mission +competition", r"to the vehicle's LEFT \(heads\)", "SURVEY & Repair"),
    ),
    Phrase(
        "right heads rescue",
        {"start_heading": RIGHT, "role": "SEARCH"},
        (r"gate +to the vehicle's RIGHT \(heads\)",),
    ),
    Phrase("heads gate=-75", {"start_heading": math.radians(-75)}, ("75 degrees to .* RIGHT",)),
    Phrase("gate=20", {"start_heading": math.radians(20)}, ("20 degrees to .* LEFT",)),
    Phrase("ahead", {"start_heading": 0.0}, ("gate +AHEAD of the vehicle",)),
    Phrase("unknown", {"start_heading": math.nan}, ("gate +UNKNOWN: it searches all around",)),
    Phrase(
        "repair 12:30 no-record",
        {"role": "SURVEY", "run_time": 750.0, "record": False},
        (r"run time +12:30 \(NOT THE WHOLE 15:00\)", "recording +OFF"),
    ),
    Phrase("20:00", {"run_time": 1200.0}, (r"20:00 \(MORE THAN A RUN'S 15:00\)",)),
    Phrase("15:00 record", {"run_time": 900.0, "record": True}, ("15:00$", "recording +ON")),
    # The words "gate" and "left" may each be two things: these are not
    Phrase(
        "gate tails",
        {"mission": "gate", "start_heading": BEHIND},
        ("mission +gate$", "gate +BEHIND"),
    ),
    Phrase(
        "mission=gate heads left",
        {"mission": "gate", "start_heading": LEFT},
        ("mission +gate$", "gate +to the vehicle's LEFT"),
    ),
    Phrase(
        "left-role=survey search",
        {"left_role": "SURVEY", "role": "SEARCH"},
        ("role +SEARCH", "gate's left +SURVEY & Repair"),
    ),
    Phrase("LEFT_ROLE=Rescue", {"left_role": "SEARCH"}, ("gate's left +SEARCH & Rescue",)),
    Phrase("left-role=unknown", {"left_role": ""}, ()),
    # In any case, as --help says, and with or without its ending
    Phrase("map=woollett_d1", {"course_map": "Woollett_D1"}, ("map +Woollett_D1, 1 prop$",)),
    Phrase("map=SIM_M1.yaml", {"course_map": "sim_M1"}, (r"map +sim_M1, \d+ props$",)),
    Phrase("map=none", {"course_map": ""}, ("course map +none$",)),
    # Of the same day's run, by its name: copying a file changes its time
    Phrase("map=last", {"course_map": "LAST"}, (r"map +\S+, 0.0 h old, 1 prop$",)),
    Phrase("mission=none", {"mission": ""}, ("NEXT RELEASE DOES NOTHING",)),
    Phrase("tails behind", {"start_heading": BEHIND}, ("gate +BEHIND",)),
]
SEEDS = 3
TYPOS = ("serach", "tails left", "0:00", "map=wollett", "pinger=30k")


@pytest.mark.parametrize("seed", range(SEEDS))
def test_what_was_said_is_what_runs_next(vehicle, say, seed):
    """Whatever was said before, whether the stack runs, is started again, or its mission runs: all of
    its nodes, its next start and what is read out agree with the crew's last words."""
    chance = random.Random(seed)
    last = write(
        vehicle.workspace / "maps" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.yaml", MAP, ago=1e8
    )
    # Whether a start records if nobody has said so is still to be decided (DEFAULTS, and launch's)
    added = {"record": "true", "gains": "control/gains_pool_2026.yaml"}
    vehicle.runs({"mission": "competition", "start_heading": 0.0} | added)
    start_as_saved(vehicle)
    model, up, story = dict(DEFAULTS), True, []

    everything = [*PHRASES, *TYPOS, "restart", "stop", "start", "run"]
    chance.shuffle(everything)
    for what in everything[seed::SEEDS] + chance.sample(everything, 15):
        story.append(what.words if isinstance(what, Phrase) else what)
        if isinstance(what, Phrase):
            asked = {n: last.stem if v == "LAST" else v for n, v in what.sets.items()}
            model |= asked
            status, text = say(what.words)
            # Somebody who asks for no mission, as to try the kill switch, has got it
            assert (status == 0) == bool(model["mission"] or "mission" in asked), text
            for line in what.read_out if up else ():
                assert re.search(line, text, re.M), f"{line}\n{text}"
            head = "THE NEXT RELEASE" if up else "THE STACK IS NOT RUNNING"
            assert text.startswith(head) and "SOMETHING ELSE" not in text.upper(), text
            assert ("for the release after it" in text) == (up and "run" in story[-2:-1])
        elif what in TYPOS:
            before = vehicle.run_env.read_text()
            status, text = say(f"search {what}")
            assert status == 2 and "Nothing was changed." in text
            assert vehicle.run_env.read_text() == before
        elif what == "run" and up:
            vehicle.mission_is(MissionStatus.RUNNING)
            continue
        elif what in ("restart", "stop", "start"):
            vehicle.stop()
            up = what != "stop"
            if up:
                start_as_saved(vehicle)
        if up:
            vehicle.mission_is(MissionStatus.STOPPED)
            for name, value in in_stack(vehicle).items():
                has = Path(value).stem if name == "course_map" else value
                assert run_config.same(has, model[name]), (name, has, story)
        assert saved(vehicle)["GAINS"] == "control/gains_pool_2026.yaml", story


def start_as_saved(vehicle: Vehicle) -> None:
    given = as_launched(saved(vehicle))
    for name, nodes in TAKES.items():
        for node in nodes:
            vehicle.topics.parameters[node][name] = given[node][name]
    vehicle.start()


def as_launched(settings: dict[str, str], **unlike_the_vehicle: str) -> dict[str, dict]:
    """What the vehicle's own launch file, which refuses what it does not know, makes of a run.env: the
    parameters of the nodes that take the crew's words."""
    given = {name.lower(): value for name, value in settings.items() if value}
    context = LaunchContext(argv=[f"{name}:={value}" for name, value in given.items()])
    context.launch_configurations.update(given | unlike_the_vehicle)
    launch_file = str(PACKAGE / "launch" / "pool_test_launch.py")
    try:
        description = get_launch_description_from_python_launch_file(launch_file)
        nodes = {node._Node__node_name: node for node in nodes_of(description, context)}
    finally:
        for lock in entities._stack_locks:
            lock.close()
            Path(lock.name).unlink()
        entities._stack_locks.clear()
    found: dict[str, dict] = {}
    for name in {SUPERVISOR, "sub_vision", "recorder", "ping_detector"} & nodes.keys():
        found[name] = {}
        for part in evaluate_parameters(context, nodes[name]._Node__parameters):
            found[name] |= part if isinstance(part, dict) else {}
    return found


def nodes_of(entity, context) -> list[Node]:
    """The nodes that launch would start."""
    if isinstance(entity, Node):
        return [entity]
    return [node for part in entity.visit(context) or () for node in nodes_of(part, context)]


@pytest.fixture(autouse=True)
def quiet_launch(monkeypatch):
    monkeypatch.setenv("OMP_WAIT_POLICY", "")  # which the launch file sets, here for good


def test_a_vehicle_with_hydrophones_is_told_the_pingers_frequency(vehicle, say, monkeypatch):
    """Only one of the season's band, and only such a vehicle: another's stack would not start."""
    lowest, highest = load_game().pinger["frequencies"]
    before = vehicle.run_env.read_text()
    status, text = say("pinger=30k")
    assert status == 2 and "no hydrophones" in text and vehicle.run_env.read_text() == before

    monkeypatch.setattr(run_config, "_has_hydrophones", lambda _: True)
    vehicle.topics.parameters["ping_detector"] = {"frequency": 0.0}
    vehicle.start()
    for words, frequency in (
        (f"pinger={lowest / 1e3:g}k", lowest),
        (f"pinger={highest:g}Hz", highest),
        ("pinger=37.5kHz", 37500.0),
        ("pinger=off", 0.0),
    ):
        status, text = say(words)
        assert status == 0 and vehicle.has("ping_detector", "frequency") == frequency
        assert (f"{frequency / 1e3:g} kHz" in text) == ("pinger" in text) == (frequency > 0.0)
        detector = as_launched(saved(vehicle), hydrophones="samples").get("ping_detector")
        assert frequency == (detector["frequency"] if detector else 0.0)
    for wrong in (f"{lowest - 1:g}", f"{highest + 1:g}", "30", "many"):
        status, text = say(f"pinger={wrong}")
        assert status == 2 and "25k to 40k, or off" in text


@pytest.mark.parametrize(
    "words, complaint",
    [
        ("serach tails", "Did you mean search"),
        ("gaet", "Did you mean gate"),
        # Both of the handbook's roles are "S&R", and two of the words start alike
        ("sr", "what is sr"),
        ("se", "what is se"),
        ("facing", "There is survey, search; tails, heads left"),
        ("heads", "left, or to its right"),
        ("heads ahead", "left, or to its right"),
        ("heads gate=40", "left, or to its right"),
        ("heads tails", "not both"),
        ("tails left", "say only tails"),
        ("tails ahead", "twice: BEHIND .* and AHEAD"),
        ("search survey", "role is given twice"),
        ("gate=200", "-180 to 180"),
        ("gate=nan", "-180 to 180"),
        ("gate=left", "heads left or heads right"),
        # With competition chosen, it would turn the run into the gate alone
        ("heads gate left", "mission=gate; for the place say heads left"),
        ("gate behind", "mission=gate; for the place say behind"),
        # The vehicle's left, or the pictures on the gate's?
        ("left", "heads left.*left-role=survey"),
        ("left-role=left", "left-role=survey, =search"),
        ("role=search", "There is survey, search"),
        ("mission=serach", "no mission serach"),
        ("mission=", "mission=none"),
        ("map=wollett_d1", "Did you mean Woollett_D1"),
        ("map=M1", "Did you mean .*sim_M1"),
        ("map M1", "map=last, map=NAME"),
        ("map=last", "no run has written a map yet"),
        ("map=/etc/hostname", "is not a course map"),
        ("0:00", "is none"),
        *((time, "such as 8:00") for time in ("12:75", "8", "15m")),
    ],
)
def test_what_is_not_clear_is_refused(vehicle, say, monkeypatch, words, complaint):
    """And the crew told what to type. The stack is not even asked."""
    monkeypatch.setattr(run_config, "ask_stack", lambda *_: pytest.fail("the stack was asked"))
    before = vehicle.run_env.read_text()
    status, text = say(f"no-record {words}")
    assert status == 2 and re.search(complaint, text) and "Nothing was changed" in text
    assert vehicle.run_env.read_text() == before


def test_the_last_map_is_the_last_runs_and_todays(vehicle, say):
    """A run that never saw its gate writes none, and what lies there is another day's."""

    def written(ago: timedelta) -> Path:
        name = f"{datetime.now() - ago:%Y-%m-%d_%H-%M-%S}.yaml"
        return write(vehicle.workspace / "maps" / name, MAP)

    old = written(timedelta(hours=40))
    status, text = say("map=last")
    assert status == 2 and f"map={old.stem}; else map=none" in text
    assert "40.0 h old, NOT FROM TODAY" in text
    # Somebody who says which one it is has looked. A run's map does not hide the crew's own
    assert say(f"map={old.stem}")[0] == 0
    assert saved(vehicle)["COURSE_MAP"] == str(old)
    assert "NOT FROM TODAY" in say("")[1]
    # The clock of a vehicle without a battery for it may have gone back
    ahead = written(timedelta(days=-2))
    assert "NOT FROM TODAY" in say(f"map={ahead.stem}")[1]
    ahead.unlink()
    assert "CANNOT BE READ ANY MORE" in say("")[1]

    # A copy in maps/ that was measured anew goes before the installed one
    copy = write(vehicle.workspace / "maps" / "sim_M1.yaml", MAP)
    assert say("map=sim_M1")[0] == 0 and saved(vehicle)["COURSE_MAP"] == str(copy)


# What may be wrong with the stack


@dataclass(frozen=True)
class Trouble:
    happens: Callable[[Vehicle, pytest.MonkeyPatch], object]
    words: str  # with "search" among them, unless the stack has that role
    status: int
    has_role: bool  # the stack has SEARCH in the end
    kept: bool  # and its next start
    says: tuple[str, ...]  # regular expressions
    never: str = "NEVER"  # what it does not say


def without(*names: str):
    return lambda v, _: [v.topics.parameters.pop(name) for name in names]


def refuses(node: str, why: str):
    return lambda v, _: v.topics.refuses.update({node: why})


def has(node: str, **values):
    return lambda v, _: v.topics.parameters[node].update(values)


def launched_once(v: Vehicle, _) -> None:
    v.topics.parameters["sub_mission"] = v.topics.parameters.pop(SUPERVISOR)


def heard_from_a_laptop(v: Vehicle, patch: pytest.MonkeyPatch) -> None:
    """In a shell that was opened to the vehicle's network."""
    patch.setattr(host, "hears_others", lambda: True)
    shutil.rmtree(v.computer / "etc")


def of_a_simulator(v: Vehicle, _) -> None:
    supervisor = v.topics.parameters[SUPERVISOR]
    v.topics.parameters = of_simulator().parameters
    v.topics.parameters |= {SUPERVISOR: supervisor, "sim_kill_switch": {}}


NO_BAGS = "not recording: 4.2 GB free, a bag needs 10"
# fmt: off
TROUBLES = {
    # What is asked of one node is taken as a whole or not at all
    "a mission that does not load": Trouble(
        refuses(SUPERVISOR, "its log says why"), "mission={workspace}/broken.xml search", 1, False, False,
        ("REFUSED, and not changed: mission .*broken.xml does not load: .*Mvoe", "role +SEARCH"),
        never="its log|NOT TAKEN UP"),
    "a node that takes nothing, and need not": Trouble(
        refuses("recorder", "read only"), "search", 0, True, True, ("SEARCH & Rescue", "The same is saved")),
    "one of two that need it takes nothing": Trouble(
        refuses("sub_vision", "it hangs"), "search tails", 1, True, True,
        ("REFUSED, and not changed: it hangs", "BUT sub_vision has the gate AHEAD")),
    "no recorder": Trouble(
        without("recorder"), "search no-record", 1, True, True, ("ONLY AFTER A RESTART: recording",)),
    "a recorder that cannot": Trouble(
        has("recorder", problem=NO_BAGS), "search", 1, True, True, (f"BUT NOTHING IS RECORDED: {NO_BAGS}",)),
    "a recorder that cannot, and need not": Trouble(
        has("recorder", problem=NO_BAGS), "search no-record", 0, True, True, ("recording +OFF",)),
    "no supervisor": Trouble(
        without(SUPERVISOR), "search", 1, False, True, ("NO MISSION: there is no sub_mission_restart",)),
    "a stack for one run": Trouble(
        launched_once, "search", 1, False, True,
        ("restart:=false: it runs this once", "NOT TAKEN UP", "Rescue, but the stack has SURVEY"),
        never="NO MISSION"),
    "no mission chosen": Trouble(
        has(SUPERVISOR, mission=""), "search", 1, True, True,
        ("NEXT RELEASE DOES NOTHING", "NO MISSION IS CHOSEN: .*run_config competition"), never="RESTART"),
    "a stack started by hand": Trouble(
        has(SUPERVISOR, role="SEARCH"), "tails", 0, True, False,
        ("something else", "role +SURVEY .* but the stack has SEARCH", "run_config --apply"),
        never="The same is saved"),
    "a stack that does not answer yet": Trouble(
        lambda v, _: [v.topics.parameters.clear(), v.launch(13, 1)], "search", 1, False, True,
        (r"STACK DOES NOT ANSWER \(yet\?\)", "role +SEARCH")),
    # It has turned the vehicle as the coin fell, and runs its mission once
    "a simulator": Trouble(
        of_a_simulator, "search", 1, False, True,
        ("NEXT RELEASE OF THE SIMULATOR", "role +SURVEY", "takes what is saved when it starts")),
    # Whose next start would not know of a change
    "the vehicle's stack, heard from a laptop": Trouble(
        heard_from_a_laptop, "search tails", 2, False, False,
        ("runs on another computer", "role +SURVEY", "nothing was changed",
         "THIS IS NOT THE VEHICLE. .*ssh avbotz@.*-e jetson run_config search tails")),
}
# fmt: on


@pytest.mark.parametrize("what", TROUBLES)
def test_what_a_stack_does_not_take_up_is_not_said_to_run(vehicle, say, monkeypatch, what):
    trouble = TROUBLES[what]
    tree = '<root BTCPP_format="4"><BehaviorTree ID="M"><Mvoe/></BehaviorTree></root>'
    write(vehicle.workspace / "broken.xml", tree)
    trouble.happens(vehicle, monkeypatch)
    monkeypatch.setattr(run_config, "DISCOVERY", 2.0)  # [s] that it looks for what is not there
    if vehicle.topics.parameters:
        vehicle.start()
    before = vehicle.run_env.read_text()
    status, text = say(trouble.words.format(workspace=vehicle.workspace))
    assert status == trouble.status, text
    for line in trouble.says:
        assert re.search(line, text), f"{line}\n{text}"
    assert not re.search(trouble.never, text), text
    takes_roles = SUPERVISOR in vehicle.nodes
    has_role = takes_roles and vehicle.has(SUPERVISOR, "role") == "SEARCH"
    assert has_role == trouble.has_role
    after = vehicle.run_env.read_text()
    assert ("ROLE=SEARCH" in after) == trouble.kept and (status != 2 or after == before)


def test_what_is_saved_can_be_applied_to_a_stack_that_has_something_else(vehicle, say):
    vehicle.runs({"mission": "gate", "role": "SEARCH", "start_heading": ".nan"})
    vehicle.start()
    vehicle.nodes["sub_vision"].set_parameters([Parameter("start_heading", value=1.0)])
    status, text = say("")
    assert status == 1 and "BUT sub_vision has the gate 57 degrees to the vehicle's LEFT" in text
    status, text = say("--apply 10:00")
    assert status == 0 and "The same is saved" in text
    expected = {"mission": "gate", "role": "SEARCH", "start_heading": math.nan, "run_time": 600.0}
    for name, value in (DEFAULTS | expected).items():
        assert run_config.same(in_stack(vehicle)[name], value), name


def test_a_node_that_is_found_late_takes_the_change_too(vehicle, say):
    """On a busy computer the last ones turn up seconds after the others."""
    settings = {"recorder": vehicle.topics.parameters.pop("recorder")}
    vehicle.start()

    def appear() -> None:
        vehicle.topics.parameters |= settings
        vehicle.add("recorder")

    late = threading.Timer(run_config.SETTLE + 1.0, appear)
    late.start()
    status, text = say("no-record")
    late.join()
    assert status == 0 and "ONLY AFTER" not in text
    assert vehicle.has("recorder", "record") is False


@pytest.mark.parametrize(
    "line, mended_by",
    [
        ("ROLE=search", "search"),
        ("RUN_TIME=15:00", "15:00"),
        ("RUN_TIME=inf", "15:00"),
        ("RUN_TIME=nan", "15:00"),
        ("START_HEADING=-90", "tails"),  # degrees
        ("RECORD=yes", "record"),
    ],
)
def test_a_run_env_that_somebody_got_wrong_is_mended_by_the_right_word(
    vehicle, say, line, mended_by
):
    """And until then nothing else is changed beside it."""
    text = f"# by hand\n mission = gate\n{line}\nGAINS=control/x.yaml\n"
    write(vehicle.run_env, text)
    status, said = say("map=none")
    name, _, value = line.partition("=")
    assert status == 2 and name.lower() in said and value in said and "Nothing was changed" in said
    assert vehicle.run_env.read_text() == text
    assert say(mended_by)[0] == 0
    after = saved(vehicle)
    assert (after["MISSION"], after["GAINS"]) == ("gate", "control/x.yaml")
    assert after[name] != value


def test_a_mission_can_be_a_file(vehicle, say, monkeypatch):
    """As somebody works at it: the next start finds it from anywhere."""
    path = write(vehicle.workspace / "mine.xml", "<root/>")
    monkeypatch.chdir(vehicle.workspace)
    assert say("mine.xml")[0] == 0
    assert saved(vehicle)["MISSION"] == str(path)


def test_the_words_of_the_help_are_understood(vehicle, say):
    """Its examples, as they stand there."""
    write(vehicle.workspace / "maps" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.yaml", MAP)
    examples = re.findall(r"^    run_config (\S.*?)  ", run_config.__doc__, re.M)
    assert len(examples) == 4
    for words in examples:
        assert say(words)[0] == 0, words
