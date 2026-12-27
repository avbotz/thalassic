"""The batch runner against a pretend `ros2 launch`: what it makes of runs that end, break, hang or are
interrupted, and that nothing is left running."""

import contextlib
import json
import os
import signal
import statistics
import subprocess
import sys
import textwrap
import time
from dataclasses import replace
from pathlib import Path

import pytest
from pilot import VEHICLE

from sub_description.vehicle import Actuators
from sub_sim import score

# Plays `ros2 launch`: reports a run after a while, or fails, as $FAKE says of each course's tries. It
# starts a child in a session of its own that ignores SIGINT, as a hung node would.
FAKE_ROS2 = """
    import json, os, subprocess, sys, time
    from pathlib import Path

    arguments = dict(argument.split(":=", 1) for argument in sys.argv[4:])
    folder = Path(arguments["score_dir"])
    tries = json.loads(os.environ.get("FAKE", "{}")).get(arguments["course"], ["ends"])
    how = tries[-1] if folder.name.endswith("_again") else tries[0]
    (folder / "arguments.json").write_text(json.dumps(arguments))
    child = "import signal, time; signal.signal(2, signal.SIG_IGN); time.sleep(600)"
    child = subprocess.Popen([sys.executable, "-c", child], start_new_session=True)
    (folder.parent / f"child_{folder.name}").write_text(str(child.pid))

    def report(clock, state):
        seed = int(arguments["seed"])
        ended = {"is cut short": "killed during bins", "blows up": "the simulation blew up"}
        held = {"slalom_2": 12.0} if how == "is held" else {}
        run = {"clock": clock, "state": state, "score": 1000.0 + 10 * seed, "time": 61.0,
               "tasks": {"gate": 250.0, "slalom": 750.0 + 10 * seed}, "role": arguments["role"],
               "ended": ended.get(how, "mission finished"), "events": [], "held": held,
               "touched": {**held, "bins": 1.5} if held else {}, "start": {"x": 1.0},
               "errors": {"bearing": seed}}
        (folder / "new").write_text(json.dumps(run))
        (folder / "new").replace(folder / "score.json")

    if how == "a node dies":
        print("[ERROR] [sub_control-4]: process has died [pid 7, exit code -11]", flush=True)
    if how == "the mission dies":
        print("[restart-8] [ERROR] [1.2]: Mission process 7 was killed by signal 11", flush=True)
    if how == "exits":
        sys.exit(3)
    if how in ("a node dies", "the mission dies", "is silent"):
        time.sleep(600)
    report(1.0, "running")
    if how == "hangs":
        time.sleep(600)
    time.sleep(0.2)
    report(9.0, "over")
    time.sleep(600)
"""


@pytest.fixture
def batch(tmp_path, monkeypatch):
    """Runs the command in this process with the pretend ros2; gives its exit status."""
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    (folder / "ros2").write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE_ROS2))
    (folder / "ros2").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
    # Whatever is fitted to the real one by now
    vehicle = replace(VEHICLE, devices={}, actuators=Actuators(2, 2, False))
    monkeypatch.setattr(score, "load_vehicle", lambda: vehicle)

    def run(*arguments: str, out=tmp_path / "out", **courses: list[str]) -> int | str | None:
        monkeypatch.setenv("FAKE", json.dumps(courses))
        folder = ["--out", str(out)] if out else []
        monkeypatch.setattr(sys, "argv", ["score", *folder, *arguments])
        try:
            score.main()
        except SystemExit as end:
            return end.code
        return 0

    yield run
    for child in tmp_path.rglob("child_*"):
        assert not Path(f"/proc/{child.read_text()}").exists(), child.name


@pytest.fixture
def out(tmp_path) -> Path:
    return tmp_path / "out"


def results(out: Path) -> dict[str, dict]:
    lines = (out / "results.jsonl").read_text().splitlines()
    return {result["name"]: result for result in map(json.loads, lines)}


BROKEN = {
    "A1": (["the mission dies"], "Mission process 7 was killed"),
    "A2": (["a node dies"], "[sub_control-4]: process has died"),
    "B2": (["exits"], "the launch ended by itself (3)"),
    "C1": (["blows up"], "the simulation blew up after 61 s"),
}


def test_a_batch_counts_the_runs_that_say_something_about_the_mission(batch, out, capsys):
    """One that breaks is tried once more, and then told apart."""
    fine = {"C2": ["a node dies", "ends"], "D1": ["is held"], "D2": ["is cut short"]}
    courses = {**{course: tries for course, (tries, _) in BROKEN.items()}, **fine}
    named = ",".join(courses)
    status = batch("--courses", named, "--seeds", "3,", "--jobs", "7", "rate:=3", **courses)
    assert status == 2
    found = results(out)
    for course, (_, why) in BROKEN.items():
        run = found[f"{course}_SURVEY_3_none"]
        assert "score" not in run
        assert len(run["broken"]) == 2 and all(why in reason for reason in run["broken"]), course
    assert len(found["C2_SURVEY_3_none"]["broken"]) == 1
    run = found["D1_SURVEY_3_none"]
    assert (run["score"], run["ended"], run["broken"]) == (1030.0, "mission finished", [])
    assert (run["start"], run["errors"]) == ({"x": 1.0}, {"bearing": 3})
    assert 1.0 < run["real_time_factor"] <= 8.0 / 0.1  # 8 s in no less than it takes to look twice

    total = json.loads((out / "summary.json").read_text())
    assert (total["runs"], total["mean"], total["worst"]) == (3, 1030.0, 1030.0)
    assert (total["held"], total["cut_short"], total["touched"]) == (1, 1, 1)
    assert total["tasks"]["slalom"] == {"scored": 3, "mean": 780.0}
    assert set(total["broken"]) == {f"{course}_SURVEY_3_none" for course in BROKEN}
    shown = capsys.readouterr().out.split("runs to go")[1]
    table = shown[shown.rindex("touched  ended") :]
    assert "   14 s  mission finished, HELD by slalom_2 for 12 s" in table
    assert "      -  killed during bins" in table
    assert "3 runs: mean 1030" in table and "too few to say what to expect: that takes 24" in table
    assert "broken, not counted: A2_SURVEY_3_none" in table


@pytest.mark.parametrize(
    "how, limit, why",
    [
        ("is silent", "START_TIMEOUT", "no odometry in 0 s"),
        ("hangs", "STALL_TIMEOUT", "no simulated progress for 0 s, at 1 s"),
    ],
)
def test_a_run_that_hangs_is_given_up(batch, out, monkeypatch, how, limit, why):
    monkeypatch.setattr(score, limit, 0.4)  # [s] on the wall
    assert batch(D1=[how]) == 2
    [run] = results(out).values()
    assert run["broken"] == [why, why]


def test_who_asks_for_nothing_gets_a_pool_and_is_told_what_it_assumes(batch, tmp_path, capsys):
    assert batch("--pinger", "random", "grabber:=true", out=None) == 0
    [out] = (tmp_path / ".ros" / "score").iterdir()  # at home
    arguments = json.loads((out / "D1_SURVEY_0_none" / "arguments.json").read_text())
    expected = {"headless": "true", "mission": "competition", "course": "D1", "seed": "0"}
    expected |= {"conditions": "pool", "pinger": "random", "grabber": "true"}
    assert expected.items() <= arguments.items()
    shown = capsys.readouterr().out
    for part in shown.split("runs to go"):  # what people copy is the table at the end
        assert "  name: pool\n" in part
        assert "as if it had grabber, hydrophones, WHICH IS NOT FITTED" in part


def test_it_carries_on_where_it_stopped_and_compares(batch, out, tmp_path, capsys):
    before = tmp_path / "before.jsonl"
    old = {"D1_SURVEY_0_none": 900, "D1_SURVEY_1_none": 931, "D1_SURVEY_7_none": 0}
    before.write_text("\n".join(json.dumps({"name": n, "score": s}) for n, s in old.items()))
    assert batch("--courses", "D1,A1", A1=["exits"]) == 2
    asked = ("--courses", "D1,A1", "--seeds", "2", "--jobs", "3", "--min-score")
    assert batch(*asked, "1005", "--against", str(before)) == 0
    names = [json.loads(line)["name"] for line in (out / "results.jsonl").read_text().splitlines()]
    assert names.count("D1_SURVEY_0_none") == 1  # not again
    assert names.count("A1_SURVEY_0_none") == 2
    shown = capsys.readouterr().out
    # 100 and 79 more
    assert "+90 +-10 over 2 runs" in shown and "made with other settings" not in shown

    (tmp_path / "batch.json").write_text('{"mission": "competition", "pinger": "random"}')
    assert "below 1200" in batch(*asked, "1200", "--against", str(before))
    shown = capsys.readouterr().out
    assert "was made with other settings: pinger" in shown
    assert "other settings" in batch("--mission", "gate")


def test_the_worst_tenth_says_what_to_expect():
    ends = {"ended": "killed", "tasks": {}, "held": {}, "touched": {}}
    scores = [100.0 * i for i in range(20)]
    total = score.summary([{"name": str(s), "score": s, **ends} for s in scores])
    assert (total["worst"], total["worst_tenth"], total["best"]) == (0.0, 50.0, 1900.0)
    assert total["spread"] == pytest.approx(statistics.stdev(scores), abs=0.1)


def test_the_coin_is_the_seeds():
    asked = ["--coin-flip", "random", "--seeds", "20", "--roles", "SURVEY,SEARCH", "--out", "x"]
    runs = score.runs_of(score.parse(asked))
    assert runs == score.runs_of(score.parse(asked))
    assert len({run.name for run in runs}) == 40
    assert {run.coin_flip for run in runs} == {"heads", "tails"}


@pytest.mark.parametrize(
    "arguments, says",
    [
        (["--seeds", "0"], "that makes no runs"),
        (["seed=3"], "not name:=value: seed=3"),
        (["conditions:=dark"], "say --conditions instead of conditions:="),
    ],
)
def test_what_cannot_be_run_is_refused(batch, capsys, arguments, says):
    assert batch(*arguments) == 2
    assert says in capsys.readouterr().err


@pytest.mark.parametrize(
    "how, ignored",
    [
        (signal.SIGINT, signal.SIGQUIT),
        (signal.SIGTERM, signal.SIGQUIT),
        (signal.SIGKILL, signal.SIGINT),  # which a script's background job ignores
    ],
)
def test_interrupted_it_takes_everything_along(batch, out, how, ignored):
    """Even killed outright: then launch gets a SIGINT, and stops what it can."""
    code = "from sub_sim.score import main; main()"
    process = subprocess.Popen(
        [sys.executable, "-c", code, "--out", str(out), "--seeds", "3"],
        preexec_fn=lambda: signal.signal(ignored, signal.SIG_IGN),
    )
    child, deadline = out / "child_D1_SURVEY_0_none", time.monotonic() + 30
    while not (child.exists() and child.read_text()) and time.monotonic() < deadline:
        time.sleep(0.02)
    process.send_signal(how)
    process.wait(timeout=60)
    if how == signal.SIGKILL:
        # The pretend launch dies of it and leaves its child, which the real one does not
        os.kill(int(child.read_text()), signal.SIGKILL)
    else:
        assert process.returncode == 130
    while (left := _running(str(out))) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not left


def _running(folder: str) -> list[str]:
    """The commands that have it in their arguments."""
    commands = []
    for command in Path("/proc").glob("[0-9]*/cmdline"):
        with contextlib.suppress(OSError):  # gone
            commands.append(command.read_text(errors="replace"))
    return [command for command in commands if folder in command]
