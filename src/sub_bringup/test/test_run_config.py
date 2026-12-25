import math
import os
import re
import time
from datetime import datetime
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.launch_description_sources import get_launch_description_from_python_launch_file
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

from sub_bringup import entities, host, preflight, run_config
from sub_bringup.run_config import DEFAULTS, OLD, Stack, parse, report

VEHICLE_LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "pool_test_launch.py"
MISSIONS = ["competition", "gate", "pid_tuning"]
LEFT, RIGHT = math.pi / 2, -math.pi / 2


MAP = "sigma: 0.5\nprops:\n  slalom_1: {x: 3.4, y: 0.1, z: -1.2, yaw: 0.0}\n"


@pytest.fixture
def maps(tmp_path, monkeypatch):
    """Those of a workspace in which somebody made a map, and no run has written one."""
    monkeypatch.setenv("PIXI_PROJECT_ROOT", str(tmp_path))
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "Woollett_D1.yaml").write_text(MAP)
    return run_config.course_maps()


def written_by_a_run(folder, ago: float) -> Path:
    """`ago` [s], as sub_vision names it. Its file is new: somebody copied it."""
    path = folder / "maps" / f"{datetime.fromtimestamp(time.time() - ago):%Y-%m-%d_%H-%M-%S}.yaml"
    path.write_text(MAP)
    return path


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
        ("mission=none", {"mission": ""}),
        ("gate tails", {"mission": "gate", "start_heading": math.pi}),
        ("mission=gate heads left", {"mission": "gate", "start_heading": LEFT}),
        ("left-role=survey search", {"left_role": "SURVEY", "role": "SEARCH"}),
        ("LEFT_ROLE=Rescue", {"left_role": "SEARCH"}),
        ("left-role=unknown", {"left_role": ""}),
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


@pytest.mark.parametrize("name", ["woollett_d1", "Woollett_D1.yaml", "SIM_D1"])
def test_a_map_by_name(maps, name):
    """In any case, as --help says."""
    found = Path(parse([f"map={name}"], MISSIONS, maps)["course_map"])
    assert found.is_file() and found.name.lower() == f"{name.lower().removesuffix('.yaml')}.yaml"


def test_a_copy_that_was_measured_anew_is_the_one(maps, tmp_path):
    copy = tmp_path / "maps" / "sim_D1.yaml"
    copy.write_text(MAP)
    asked = parse(["map=sim_D1"], MISSIONS, run_config.course_maps())
    assert asked == {"course_map": str(copy.resolve())}


def test_the_last_map_is_a_runs_and_todays(maps, tmp_path):
    """A run that never saw its gate writes none, and what lies there is another day's."""
    with pytest.raises(ValueError, match="no run has written a map yet"):
        parse(["map=last"], MISSIONS, maps)
    old = written_by_a_run(tmp_path, 40 * 3600.0)
    with pytest.raises(ValueError, match=rf"40 h OLD, NOT FROM TODAY.*map={old.stem}; else map="):
        parse(["map=last"], MISSIONS, run_config.course_maps())
    # Somebody who says which one it is has looked.
    assert parse([f"map={old.stem}"], MISSIONS, run_config.course_maps())
    new = written_by_a_run(tmp_path, 12 * 60.0)
    os.utime(new, (1e9, 1e9))
    maps = run_config.course_maps()
    assert parse(["map=last"], MISSIONS, maps) == {"course_map": str(new.resolve())}


def test_how_old_a_map_is(maps, tmp_path):
    def about(ago: float) -> str:
        return run_config.say("course_map", str(written_by_a_run(tmp_path, ago)))

    assert about(12 * 60.0).endswith(", 12 min old, 1 prop")
    assert about(95 * 60.0).endswith(", 95 min old, 1 prop")
    assert re.search(r", \d+ h OLD(, NOT FROM TODAY)?, 1 prop$", about(OLD + 3600.0))
    assert about(3 * 86400.0).endswith(", 3 days OLD, NOT FROM TODAY, 1 prop")
    # The clock of a vehicle without a battery for it may have gone back
    assert "OLD" in about(-2 * 86400.0)
    # Of one made by hand nobody can say when it was measured, and of an installed one not even that
    byhand = run_config.say("course_map", str(maps["Woollett_D1"]))
    assert byhand == f"Woollett_D1, changed on {datetime.now():%Y-%m-%d}, 1 prop"
    assert run_config.say("course_map", str(maps["sim_D1"])) == "sim_D1, 12 props"
    gone = written_by_a_run(tmp_path, 60.0)
    gone.unlink()
    assert "CANNOT BE READ" in run_config.say("course_map", str(gone))


@pytest.mark.parametrize(
    "words, complaint",
    [
        ("serach tails", "Did you mean search"),
        ("tials", "Did you mean tails"),
        ("gaet", "Did you mean gate"),
        # Both of the handbook's roles are "S&R", and two of the words start alike.
        ("sr", "what is sr"),
        ("se", "what is se"),
        ("facing", "There is survey, search; tails, heads left"),
        ("heads", "left, or to its right"),
        ("heads ahead", "left, or to its right"),
        ("heads unknown", "left, or to its right"),
        ("coin=heads", "left, or to its right"),
        ("heads tails", "not both"),
        ("tails left", "say only tails"),
        ("tails ahead", "twice: BEHIND .* and AHEAD"),
        ("search survey", "role is given twice"),
        ("gate=200", "-180 to 180"),
        ("gate=nan", "-180 to 180"),
        ("gate=left", "heads left or heads right"),
        ("gate=unknown", "if nobody can tell, unknown"),
        # With competition chosen, it would turn the run into the gate alone
        ("heads gate left", "mission=gate; for the place say heads left"),
        ("gate right heads", "mission=gate; for the place say heads right"),
        ("gate behind", "mission=gate; for the place say behind"),
        # The vehicle's left, or the pictures on the gate's?
        ("left", "heads left.*left-role=survey"),
        ("search right", "heads right.*left-role=survey"),
        ("left-role=left", "left-role=survey, =search"),
        # "say only survey" would change the role
        ("leftrole=survey", "is left-role=survey or left-role=search"),
        ("left=search", "is left-role=survey or left-role=search"),
        ("right-role=search", "is left-role=survey or left-role=search"),
        ("mission=serach", "no mission serach"),
        ("mission=", "mission=none"),
        ("map=wollett_d1", "Did you mean Woollett_D1"),
        ("map=D1", "Did you mean .*sim_D1"),
        ("map D1", "map=last, map=NAME"),
        ("none", "mission=none"),
        ("role=search", "say only search"),
        ("time:=8:30", "say only 8:30"),
        ("run_time=600", "such as 8:30"),
        ("start_delay=4", "as START_DELAY=4, and counts after"),
        ("gains=control/x.yaml", "as GAINS=control/x.yaml"),
        ("min_depth=0.7", "sub_control's safety.min_depth, in config/control/vehicle.yaml"),
        ("thrusters.aft_stbd_vert.health=0", "vert.health, in config/control/vehicle.yaml"),
        ("aft_stbd_vert=0", "sub_control's thrusters.aft_stbd_vert.health, in"),
        ("health=0", "fwd_port_vert.health or .* or thrusters.aft_stbd_horiz.health, in"),
        ("gains.x.kp=1.2", "sub_control's gains.x.kp, in config/control/gains.yaml"),
        ("colour=red", "With a = there is mission="),
        ("yaw=90", "With a = there is mission="),
        ("pinger=30", "25k to 40k"),
        ("pinger=300k", "25k to 40k"),
        ("30k", "pinger=30k"),
        ("0:00", "is none"),
        *((time, "such as 8:00") for time in ("12:75", "8", "15m", "7.30", "900", "8:5")),
        ("stop", "pixi run .*stop"),
    ],
)
def test_what_is_not_clear_is_refused(words, complaint, maps):
    """And the crew told what to type."""
    with pytest.raises(ValueError, match=complaint):
        parse(words.split(), MISSIONS, maps)


@pytest.mark.parametrize("word", ["wollett_d1", "D1", "semi", "m1"])
def test_what_it_suggests_it_takes(word, maps):
    with pytest.raises(ValueError, match="Did you mean") as refused:
        parse([f"map={word}"], MISSIONS, maps)
    names = re.search(r"Did you mean (.*)\?", str(refused.value))[1].split(" or ")
    for name in names:
        assert parse([f"map={name}"], MISSIONS, maps)["course_map"]


def test_a_file_that_is_no_course_map_is_refused(tmp_path):
    path = tmp_path / "ekf.yaml"
    path.write_text("frequency: 50.0\n")
    with pytest.raises(ValueError, match="not a course map"):
        parse([f"map={path}"], MISSIONS, {})


def test_run_env_keeps_what_was_added_by_hand(tmp_path):
    path = tmp_path / "thalassic" / "run.env"
    values = {name: run_config.to_text(name, value) for name, value in DEFAULTS.items()}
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


def test_none_is_not_the_launch_files_own_choice():
    """The simulator's launch has a course map of its own if it is given nothing."""
    for name in run_config.NONE:
        assert run_config.to_text(name, "") == "none"
        assert run_config.from_text(name, "none") == ""
    # As files have it that were written before, or by hand
    assert run_config.from_text("course_map", "") == "" and run_config.from_text("role", "")
    assert run_config.to_text("left_role", "") == ""


@pytest.mark.parametrize(
    "words",
    [
        "competition search heads left left-role=survey 12:30 record pinger=30k map=woollett_d1",
        "mission=none survey tails left-role=search 15:00 no-record pinger=35k map=none",
    ],
)
def test_the_next_start_takes_what_was_saved(maps, own_domain, monkeypatch, words):
    """Each value ends up in the parameters that run_config sets in a running stack."""
    monkeypatch.setenv("OMP_WAIT_POLICY", "")  # which the launch file sets, here for good
    asked = parse(words.split(), MISSIONS, maps)
    assert set(asked) == set(DEFAULTS)
    assert {name for takes in run_config.NODES.values() for name in takes} == set(DEFAULTS)
    saved = {name: run_config.to_text(name, value) for name, value in asked.items()}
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
    "name, text",
    [
        ("role", "search"),
        ("run_time", "15:00"),
        ("run_time", "inf"),
        ("run_time", "nan"),
        ("start_heading", "-90"),
        ("record", "yes"),
    ],
)
def test_a_wrong_run_env_is_refused(name, text):
    with pytest.raises(ValueError, match=text):
        run_config.from_text(name, text)


@pytest.mark.parametrize(
    "line, others, mends",
    [
        ("ROLE=search", "tails", "search"),
        ("RUN_TIME=15:00", "search", "15:00"),
        ("START_HEADING=tails", "search", "tails"),
        ("START_HEADING=90", "search", "gate=90"),
        ("LEFT_ROLE=left", "search", "left-role=survey"),
        ("RECORD=yes", "search", "record"),
    ],
)
def test_a_wrong_run_env_says_that_it_is_and_can_be_mended(
    tmp_path, capsys, monkeypatch, line, others, mends
):
    """Not the word that was typed is wrong."""
    path = tmp_path / "run.env"
    path.write_text(f"{line}\nMISSION=gate\nGAINS=control/x.yaml\n")
    monkeypatch.setattr(run_config, "ask_stack", lambda *_: Stack())
    assert run_config.main([others, "--file", str(path)]) == 2
    said = capsys.readouterr().err
    assert f"in {path}, " in said and "To mend it, say here " in said and "Nothing" in said
    assert path.read_text().startswith(f"{line}\n")
    assert run_config.main([mends, "--file", str(path)]) == 0
    text = run_config.load(path)
    assert (text["mission"], text["gains"]) == ("gate", "control/x.yaml")
    assert all(run_config.from_text(name, text[name]) is not None for name in DEFAULTS)


def test_an_unknown_heading_survives_the_file():
    """launch takes nan, and not YAML's .nan, which people write."""
    text = run_config.to_text("start_heading", math.nan)
    assert text == "nan" and math.isnan(run_config.from_text("start_heading", text))
    assert math.isnan(run_config.from_text("start_heading", ".nan"))


def test_what_the_crew_reads_out():
    lines = "\n".join(
        run_config.summary(
            {
                "mission": "competition",
                "role": "SEARCH",
                "start_heading": LEFT,
                "left_role": "SURVEY",
                "run_time": 750.0,
                "record": True,
            }
        )
    )
    for said in (
        "competition",
        "SEARCH & Rescue",
        "vehicle's LEFT (heads)",
        "gate's left SURVEY & Repair",
        "12:30",
        "ON",
    ):
        assert said in lines
    assert "BEHIND" in run_config.say("start_heading", -math.pi)
    assert "20 degrees to the vehicle's RIGHT" in run_config.say("start_heading", math.radians(340))


NODES = ["sub_mission_restart", "sub_vision", "recorder", "sub_control"]


def told(asked, saved=None, more_nodes=(), **stack):
    saved = DEFAULTS | {"mission": "gate"} | (saved or {}) | asked
    values = saved | stack.pop("values", {})
    stack = Stack(nodes=[*NODES, *more_nodes], values=values, **stack)
    lines, good = report(asked, saved, stack, Path("run.env"))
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


def test_the_simulator_turns_the_vehicle_only_when_it_starts():
    """Told so in between, the mission would turn its back on the gate that it faces."""
    simulator = {"more_nodes": ["sim_referee"]}
    text, good = told({"start_heading": math.pi}, values={"start_heading": 0.03}, **simulator)
    assert not good and "THE NEXT RELEASE OF THE SIMULATOR" in text
    assert "ONLY AFTER A RESTART: gate." in text and "NOT TAKEN UP" not in text
    # The seed draws the side of heads, and docks do not quite face their gate.
    for asked, has in ((LEFT, -1.4), (0.0, 0.03), (math.pi, -3.1)):
        text, good = told({"start_heading": asked}, values={"start_heading": has}, **simulator)
        assert good and "RESTART" not in text, text
    text, good = told({"role": "SEARCH"}, {"start_heading": math.nan}, **simulator)
    assert good and "The same is saved" in text
    # What nobody said of the pictures, its crew has seen.
    looked = {"values": {"left_role": "SURVEY"}}
    assert "The same is saved" in told({"role": "SEARCH"}, **looked, **simulator)[0]
    assert "gate's left not said" in told({"role": "SEARCH"}, **looked)[0]
    text, good = told({"left_role": ""}, **looked, **simulator)
    assert not good and "NOT TAKEN UP" in text


def test_two_stacks_are_not_one():
    """Either may have answered, and a release starts both."""
    text, good = told({"role": "SEARCH"}, more_nodes=["sub_mission_restart"])
    assert not good and "TWO STACKS ANSWER" in text and "are two sub_mission_restart" in text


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
    assert not good and "NO MISSION: there is no sub_mission_restart" in "\n".join(lines)
    text, good = told({"role": "SEARCH"}, {"mission": ""})
    assert not good and "RELEASE DOES NOTHING" in text and "run_config competition" in text
    assert "restart" not in text  # the supervisor is there, and takes one at the next release


def test_no_mission_can_be_chosen():
    """To try the kill switch on the bench: a release then starts nothing."""
    text, good = told({"mission": ""})
    assert good and "THE NEXT RELEASE DOES NOTHING" in text and "NO MISSION" not in text
    lines, good = report({"mission": ""}, DEFAULTS, Stack(), Path("run.env"))
    assert good and "NONE: a release does nothing" in "\n".join(lines)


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
    assert run_config.say("run_time", 1200.0) == "20:00 (MORE THAN A RUN'S 15:00)"


@pytest.mark.parametrize("program", [run_config, preflight])
def test_on_the_vehicle_only_its_own_environment_hears_the_stack(
    program, tmp_path, capsys, monkeypatch
):
    """`pixi run` without -e jetson: it would save the choice, and not tell the stack."""
    monkeypatch.setattr(run_config, "ask_stack", lambda *_: pytest.fail("the stack was asked"))
    monkeypatch.setattr(host, "is_vehicle", lambda: True)
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "default")
    path = tmp_path / "run.env"
    assert program.main(["--file", str(path)]) == 2 and not path.exists()
    name = program.__name__.rpartition(".")[2]
    assert f"Say: pixi run -e jetson {name} --file {path}\n" in capsys.readouterr().err


def test_a_typo_changes_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run_config, "ask_stack", lambda *_: pytest.fail("the stack was asked"))
    path = tmp_path / "run.env"
    assert run_config.main(["search", "tials", "--file", str(path)]) == 2
    assert not path.exists() and "Nothing was changed" in capsys.readouterr().err
