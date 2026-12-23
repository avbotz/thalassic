import math
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.launch_description_sources import get_launch_description_from_python_launch_file
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

from sub_bringup import entities, run_config
from sub_bringup.run_config import DEFAULTS, Stack, parse, report

VEHICLE_LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "pool_test_launch.py"
MISSIONS = ["competition", "gate", "pid_tuning"]
LEFT, RIGHT = math.pi / 2, -math.pi / 2


@pytest.fixture
def maps(tmp_path):
    path = tmp_path / "woollett_d1.yaml"
    path.write_text("sigma: 0.5\nprops:\n  slalom_1: {x: 3.4, y: 0.1, z: -1.2, yaw: 0.0}\n")
    return {"woollett_d1": path, "last": path}


@pytest.mark.parametrize(
    "words, asked",
    [
        ("search tails", {"role": "SEARCH", "start_heading": math.pi}),
        (
            "Competition SURVEY Heads Left",
            {"mission": "competition", "role": "SURVEY", "start_heading": LEFT},
        ),
        ("right heads rescue", {"start_heading": RIGHT, "role": "SEARCH"}),
        ("heads gate=-75", {"start_heading": math.radians(-75)}),
        ("ahead", {"start_heading": 0.0}),
        ("repair 12:30 no-record", {"role": "SURVEY", "run_time": 750.0, "record": False}),
        ("map=none mission=gate", {"course_map": "", "mission": "gate"}),
        ("tails behind search rescue", {"start_heading": math.pi, "role": "SEARCH"}),
        ("pinger=30k", {"pinger_frequency": 30000.0}),
        ("pinger=37500Hz", {"pinger_frequency": 37500.0}),
        ("pinger=off", {"pinger_frequency": 0.0}),
        ("", {}),
    ],
)
def test_words(words, asked, maps):
    assert parse(words.split(), MISSIONS, maps) == pytest.approx(asked)


def test_an_unknown_start_is_said_not_guessed(maps):
    assert math.isnan(parse(["unknown"], MISSIONS, maps)["start_heading"])


def test_a_map_by_name(maps):
    assert parse(["map=last"], MISSIONS, maps) == {"course_map": str(maps["last"].resolve())}


@pytest.mark.parametrize(
    "words, complaint",
    [
        ("serach tails", "Did you mean search"),
        ("tials", "Did you mean tails"),
        ("gaet", "Did you mean gate"),
        # Both of the handbook's roles are "S&R", and two of the words start alike.
        ("sr", "what is sr"),
        ("se", "what is se"),
        ("heads", "left, or to its right"),
        ("heads ahead", "left, or to its right"),
        ("heads unknown", "left, or to its right"),
        ("heads tails", "not both"),
        ("tails left", "twice"),
        ("search survey", "role is given twice"),
        ("gate=200", "-180 to 180"),
        ("gate=nan", "-180 to 180"),
        ("mission=serach", "no mission serach"),
        ("map=wollett_d1", "Did you mean woollett_d1"),
        ("role=search", "what is role=search"),
        ("pinger=30", "25k to 40k"),
        ("pinger=300k", "25k to 40k"),
        ("0:00", "is none"),
        ("12:75", "what is 12:75"),
    ],
)
def test_what_is_not_clear_is_refused(words, complaint, maps):
    with pytest.raises(ValueError, match=complaint):
        parse(words.split(), MISSIONS, maps)


def test_a_file_that_is_no_course_map_is_refused(tmp_path):
    path = tmp_path / "ekf.yaml"
    path.write_text("frequency: 50.0\n")
    with pytest.raises(ValueError, match="not a course map"):
        parse([f"map={path}"], MISSIONS, {})


def test_run_env_keeps_what_was_added_by_hand(tmp_path):
    path = tmp_path / "thalassic" / "run.env"
    values = {name: run_config.to_text(value) for name, value in DEFAULTS.items()}
    run_config.save(path, {**values, "role": "SEARCH", "gains": "control/gains_pool_2026.yaml"})
    text = run_config.load(path)
    assert text["gains"] == "control/gains_pool_2026.yaml"
    read = {name: run_config.from_text(name, text[name]) for name in DEFAULTS}
    assert all(
        run_config.same(read[name], (DEFAULTS | {"role": "SEARCH"})[name]) for name in DEFAULTS
    )
    assert not list(path.parent.glob("*.part"))


def nodes_of(entity, context) -> list[Node]:
    """The nodes that launch would start."""
    if isinstance(entity, Node):
        return [entity]
    return [node for part in entity.visit(context) or () for node in nodes_of(part, context)]


def test_the_next_start_takes_what_was_saved(maps, own_domain, monkeypatch):
    """Each value ends up in the parameters that run_config sets in a running stack."""
    monkeypatch.setenv("OMP_WAIT_POLICY", "")  # which the launch file sets, here for good
    words = ["gate", "search", "heads", "left", "12:30", "record", "pinger=30k", "map=last"]
    asked = parse(words, MISSIONS, maps)
    assert set(asked) == set(DEFAULTS)
    saved = {name: run_config.to_text(value) for name, value in asked.items()}
    # As stack.sh hands them on; launch refuses the names it does not declare.
    context = LaunchContext(argv=[f"{name}:={text}" for name, text in saved.items()])
    # The vehicle has no hydrophones yet.
    context.launch_configurations.update(saved | {"hydrophones": "samples"})
    try:
        description = get_launch_description_from_python_launch_file(str(VEHICLE_LAUNCH))
        nodes = {node._Node__node_name: node for node in nodes_of(description, context)}
    finally:
        for lock in entities._stack_locks:
            lock.close()
            Path(lock.name).unlink()
        entities._stack_locks.clear()

    for name, takes in run_config.NODES.items():
        parameters = {}
        for given in evaluate_parameters(context, nodes[name]._Node__parameters):
            parameters |= given if isinstance(given, dict) else {}
        for argument, parameter in takes.items():
            assert run_config.same(parameters[parameter], asked[argument]), (name, parameter)


@pytest.mark.parametrize(
    "name, text", [("role", "search"), ("run_time", "15:00"), ("record", "yes")]
)
def test_a_wrong_run_env_is_refused(name, text):
    with pytest.raises(ValueError, match=text):
        run_config.from_text(name, text)


def test_an_unknown_heading_survives_the_file():
    """launch takes nan, and not YAML's .nan, which people write."""
    text = run_config.to_text(math.nan)
    assert text == "nan" and math.isnan(run_config.from_text("start_heading", text))
    assert math.isnan(run_config.from_text("start_heading", ".nan"))


def test_what_the_crew_reads_out():
    lines = "\n".join(
        run_config.summary(
            {
                "mission": "competition",
                "role": "SEARCH",
                "start_heading": LEFT,
                "course_map": "/home/avbotz/thalassic/maps/woollett_d1.yaml",
                "run_time": 750.0,
                "record": True,
            }
        )
    )
    for said in (
        "competition",
        "SEARCH & Rescue",
        "vehicle's LEFT (heads)",
        " woollett_d1",
        "12:30",
        "ON",
    ):
        assert said in lines
    assert "BEHIND" in run_config.say("start_heading", -math.pi)
    assert "20 degrees to the vehicle's RIGHT" in run_config.say("start_heading", math.radians(340))


NODES = ["sub_mission_restart", "sub_vision", "recorder", "sub_control"]


def told(asked, saved=None, **stack):
    saved = DEFAULTS | {"mission": "gate"} | (saved or {}) | asked
    values = saved | stack.pop("values", {})
    lines, good = report(asked, saved, Stack(nodes=NODES, values=values, **stack), Path("run.env"))
    return "\n".join(lines), good


def test_the_stack_has_what_was_asked():
    text, good = told({"role": "SEARCH"})
    assert good and "as the stack itself says" in text and "SEARCH & Rescue" in text


def test_a_stack_that_did_not_take_it_up_is_not_good():
    text, good = told({"role": "SEARCH"}, values={"role": "SURVEY"})
    assert not good
    assert "NOT TAKEN UP" in text and "SEARCH & Rescue, but the stack has SURVEY & Repair" in text


def test_a_refusal_says_why():
    why = "mission 'gate' does not load: its log says why"
    text, good = told(
        {"mission": "gate"}, values={"mission": "pid_tuning"}, refused={"mission": why}
    )
    assert not good and why in text
    # Said once, not again as a difference
    assert "NOT TAKEN UP" not in text


def test_recording_that_cannot_be_is_not_said_to_be_on():
    text, good = told({}, unrecorded="not recording: 4.2 GB free, a bag needs 10")
    assert not good and "NOTHING IS RECORDED: not recording: 4.2 GB free" in text


def test_a_stack_launched_with_something_else_is_shown():
    text, _ = told({}, values={"mission": "pid_tuning"})
    assert "gate, but the stack has pid_tuning" in text and "--apply" in text


def test_two_nodes_that_heard_different_things_are_not_good():
    """sub_vision tells our gate from the neighbours' by the heading that the mission turns to."""
    disagreement = "sub_vision has the gate AHEAD of the vehicle"
    text, good = told({"start_heading": math.pi}, disagreements=[disagreement])
    assert not good and disagreement in text


def test_a_pinger_is_only_for_a_vehicle_that_hears_it(tmp_path, capsys, monkeypatch):
    """Its launch would refuse the argument, and the stack would not start."""
    monkeypatch.setattr(run_config, "ask_stack", lambda *_: pytest.fail("the stack was asked"))
    path = tmp_path / "run.env"
    assert run_config.main(["pinger=30k", "--file", str(path)]) == 2
    assert not path.exists() and "no hydrophones" in capsys.readouterr().err
    assert "pinger" not in "\n".join(run_config.summary(DEFAULTS))
    assert "30 kHz" in "\n".join(run_config.summary(DEFAULTS | {"pinger_frequency": 30e3}))


def test_without_a_mission_nothing_is_good():
    stack = Stack(nodes=["sub_control", "sub_vision"], values={"course_map": ""})
    lines, good = report({"role": "SEARCH"}, DEFAULTS | {"mission": "gate"}, stack, Path("run.env"))
    assert not good and "NO MISSION" in "\n".join(lines)


def test_without_a_stack_it_says_so():
    saved = DEFAULTS | {"mission": "gate"}
    lines, good = report({}, saved, Stack(), Path("run.env"))
    assert good and lines[0].startswith("THE STACK IS NOT RUNNING")
    lines, good = report({}, saved, Stack(launched=True), Path("run.env"))
    assert not good and "DOES NOT ANSWER" in lines[0]
    _, good = report({}, DEFAULTS, Stack(), Path("run.env"))
    assert not good  # its next start would run nothing


def test_a_disk_that_is_full_is_said(tmp_path, capsys, monkeypatch):
    """The stack that runs has it; one that starts after a battery swap would not."""
    path = tmp_path / "run.env"
    run_config.save(path, {"mission": "gate", "role": "SURVEY"})
    values = DEFAULTS | {"mission": "gate", "role": "SEARCH"}
    monkeypatch.setattr(run_config, "ask_stack", lambda *_: Stack(nodes=NODES, values=values))

    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(run_config.os, "fsync", full)
    assert run_config.main(["search", "--file", str(path)]) == 1
    out = capsys.readouterr().out
    assert "SEARCH & Rescue" in out and "NOT SAVED" in out and "No space left" in out
    assert "is saved" not in out and run_config.load(path)["role"] == "SURVEY"


def test_a_shortened_run_is_not_overlooked():
    """Set for the second run of a slot, it would cost the next slot's first run its last tasks."""
    assert run_config.say("run_time", 900.0) == "15:00"
    assert run_config.say("run_time", 510.0) == "8:30 (NOT THE WHOLE 15:00)"


def test_a_typo_changes_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run_config, "ask_stack", lambda *_: pytest.fail("the stack was asked"))
    path = tmp_path / "run.env"
    assert run_config.main(["search", "tials", "--file", str(path)]) == 2
    assert not path.exists() and "Nothing was changed" in capsys.readouterr().err
