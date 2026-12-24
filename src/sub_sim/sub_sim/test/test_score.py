"""The batch runner against a pretend `ros2 launch`: what it makes of runs that end, break or hang,
and that nothing is left behind."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from dataclasses import replace
from pathlib import Path

import pytest

from sub_description.vehicle import Actuators, load_vehicle
from sub_sim import score

# Plays `ros2 launch`: reports a score after a while, or fails as FAKE_<course> says. It starts a
# child in a session of its own that ignores SIGINT, as a hung node would.
FAKE_ROS2 = """
    import json, os, signal, subprocess, sys, time
    from pathlib import Path

    arguments = dict(a.split(":=", 1) for a in sys.argv[4:])
    folder = Path(arguments["score_dir"])
    how = os.environ.get("FAKE_" + arguments["course"], "ok").split(",")
    tries = folder.parent / ("tries_" + folder.name.split("_again")[0])
    tries.write_text(str(int(tries.read_text()) + 1 if tries.exists() else 1))
    how = how[min(int(tries.read_text()), len(how)) - 1]
    (folder / "arguments.json").write_text(json.dumps(arguments))
    child = subprocess.Popen(
        [sys.executable, "-c", "import signal, time; signal.signal(2, signal.SIG_IGN); time.sleep(600)"],
        start_new_session=True)
    (folder.parent / f"child_{folder.name}").write_text(str(child.pid))

    def report(clock, state):
        seed = int(arguments["seed"])
        new = folder / "score.new"
        held = {"slalom_2": 12.0} if how == "held" else {}
        ended = "the simulation blew up during slalom" if how == "blows up" else "mission finished"
        new.write_text(json.dumps({"clock": clock, "state": state, "score": 1000.0 + seed, "time": 61.0,
            "tasks": {"gate": 250.0, "slalom": 750.0 + seed}, "ended": ended,
            "role": arguments["role"], "events": [], "touched": {**held, "bins": 1.5} if held else {},
            "held": held, "start": {"x": 1.0}, "errors": {"bearing": seed}}))
        new.replace(folder / "score.json")

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if how == "silent":
        time.sleep(600)
    report(1.0, "running")
    if how == "died":
        print("[ERROR] [sub_control-4]: process has died [pid 1, exit code -11]", flush=True)
        time.sleep(600)
    if how == "stuck":
        time.sleep(600)
    if how == "exits":
        sys.exit(3)
    time.sleep(1.2)
    report(9.0, "over")
    time.sleep(600)
"""


@pytest.fixture
def batch(tmp_path, monkeypatch):
    """Runs the command in this process with the pretend ros2; gives its exit status."""
    folder = tmp_path / "bin"
    folder.mkdir()
    fake = folder / "ros2"
    fake.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE_ROS2))
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
    monkeypatch.setattr(score, "START_TIMEOUT", 3.0)
    monkeypatch.setattr(score, "STALL_TIMEOUT", 3.0)
    # Whatever is fitted to the real one by now
    vehicle = replace(load_vehicle("marlin_v3"), devices={}, actuators=Actuators(2, 2, False))
    monkeypatch.setattr(score, "load_vehicle", lambda _: vehicle)
    # sub_bringup's, which depends on this package
    speeds = {score.GAINS: 0.55, score.VEHICLES_GAINS: 0.4}
    monkeypatch.setattr(score, "top_speed", speeds.get)

    def run(*arguments) -> int | str | None:
        out = tmp_path / "out"
        monkeypatch.setattr(sys, "argv", ["score", "--out", str(out), *arguments])
        try:
            score.main()
        except SystemExit as end:
            return end.code
        return 0

    yield run
    for child in (tmp_path / "out").glob("child_*"):
        assert not Path(f"/proc/{child.read_text()}").exists(), child.name


def results(tmp_path) -> dict[str, dict]:
    lines = (tmp_path / "out" / "results.jsonl").read_text().splitlines()
    return {result["name"]: result for result in map(json.loads, lines)}


def test_a_batch(batch, tmp_path, capsys):
    status = batch(
        "--seeds", "2", "--courses", "D1,A1", "--roles", "SURVEY,SEARCH", "--jobs", "4", "rate:=3"
    )
    assert status == 0
    found = results(tmp_path)
    assert len(found) == 8
    one = found["A1_SEARCH_1_none"]
    assert (one["score"], one["ended"], one["broken"]) == (1001.0, "mission finished", [])
    assert one["real_time_factor"] == pytest.approx(8 / 1.2, rel=0.6)
    assert (one["start"], one["errors"]) == ({"x": 1.0}, {"bearing": 1})
    arguments = json.loads((tmp_path / "out" / "A1_SEARCH_1_none" / "arguments.json").read_text())
    assert arguments["headless"] == "true" and arguments["rate"] == "3"
    assert (arguments["mission"], arguments["seed"]) == ("competition", "1")
    total = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert (total["runs"], total["mean"], total["worst"]) == (8, 1000.5, 1000.0)
    assert total["tasks"]["slalom"] == {"scored": 8, "mean": 750.5}
    shown = capsys.readouterr().out
    assert "8 runs: mean 1000.5" in shown and "slalom     scored in   8 of 8" in shown


def test_who_asks_for_nothing_gets_a_pool(batch, tmp_path, capsys):
    """And reads above the scores what they assume, with what the vehicle has not."""
    assert batch("--pinger", "random") == 0
    arguments = json.loads((tmp_path / "out" / "D1_SURVEY_0_none" / "arguments.json").read_text())
    assert arguments["conditions"] == "pool"
    assert "quality" not in arguments  # which would win over them
    assumed = json.loads((tmp_path / "out" / "batch.json").read_text())
    assert assumed["conditions"]["gyro"] == {"scale": 0.003, "drift": 1.0}
    assert assumed["conditions"]["networks"]["quality"]["front"]["opening"][1] == [3.2, 0.58]
    assert (assumed["vehicle"], assumed["pretended"]) == ("marlin_v3", ["hydrophones"])
    assert assumed["fitted"] == ["torpedoes", "droppers"]
    first, last = capsys.readouterr().out.split("runs to go")
    for shown in (first, last):  # the table at the end is what people copy
        assert "conditions: pool" in shown.split("D1_SURVEY_0_none")[0 if shown is first else 1]
        assert "as if it had hydrophones, WHICH IS NOT FITTED" in shown
        assert "up to 0.55 m/s, WHERE THE VEHICLE GOES 0.4" in shown
    assert "too few to say what to expect: that takes 24" in last


def test_a_gripper_that_is_not_there_is_said(batch, tmp_path, capsys):
    assert batch("--conditions", "ideal", "--quality", "poor", "grabber:=true") == 0
    arguments = json.loads((tmp_path / "out" / "D1_SURVEY_0_none" / "arguments.json").read_text())
    assert (arguments["conditions"], arguments["quality"]) == ("ideal", "poor")
    shown = capsys.readouterr().out
    assert "as if it had grabber, WHICH IS NOT FITTED" in shown
    assert "asked for: mission competition, pinger off, grabber:=true" in shown
    assert "find 70% of what is in view" in shown  # poor's
    assert "say --conditions instead of conditions:=" in refused(capsys, "conditions:=dark")
    assert "no conditions 'poll'" in batch("--conditions", "poll")


def refused(capsys, *arguments) -> str:
    with pytest.raises(SystemExit) as end:
        score.parse(["--out", "x", *arguments])
    assert end.value.code == 2
    return capsys.readouterr().err


def test_what_held_the_vehicle_is_in_the_table(batch, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_A1", "held")
    assert batch("--courses", "D1,A1", "--jobs", "2") == 0
    table = capsys.readouterr().out.split("touched  ended")[-1].splitlines()
    [there] = [line for line in table if line.startswith("A1_")]
    assert "   14 s  mission finished, HELD by slalom_2 for 12 s" in there
    [free] = [line for line in table if line.startswith("D1_")]
    assert "      -  mission finished" in free
    assert "  held by something in 1, cut short during a task in 0, touched something in 1" in table
    total = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert (total["held"], total["cut_short"], total["touched"]) == (1, 0, 1)


def test_the_worst_tenth():
    results = [
        {"name": str(i), "score": 100.0 * i, "tasks": {}, "ended": ended, "held": {}, "touched": {}}
        for i, ended in enumerate(
            ["surfaced outside the octagon during bins"] * 2 + ["killed"] * 18
        )
    ]
    total = score.summary(results)
    assert (total["worst"], total["worst_tenth"], total["cut_short"]) == (0.0, 50.0, 2)


@pytest.mark.parametrize(
    "how, why",
    [
        ("silent", "no odometry in 3 s"),
        ("died", "sub_control-4]: process has died"),
        ("stuck", "no simulated progress for 3 s"),
        ("exits", "the launch ended by itself (3)"),
        ("blows up", "the simulation blew up during slalom after 61 s"),
    ],
)
def test_a_broken_run_is_tried_again_and_not_counted(
    batch, tmp_path, monkeypatch, capsys, how, why
):
    monkeypatch.setenv("FAKE_A1", how)
    assert batch("--courses", "D1,A1", "--jobs", "2") == 2
    found = results(tmp_path)
    broken = found["A1_SURVEY_0_none"]
    assert "score" not in broken
    assert len(broken["broken"]) == 2 and all(why in reason for reason in broken["broken"])
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["mean"] == 1000.0
    assert "broken, not counted: A1_SURVEY_0_none" in capsys.readouterr().out


def test_the_second_try_counts(batch, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_D1", "died,ok")
    assert batch() == 0
    [result] = results(tmp_path).values()
    assert result["score"] == 1000.0
    assert len(result["broken"]) == 1


def test_it_carries_on_where_it_stopped(batch, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_A1", "exits")
    assert batch("--courses", "D1,A1") == 2
    monkeypatch.setenv("FAKE_A1", "ok")
    assert batch("--courses", "D1,A1", "--seeds", "2") == 0
    lines = (tmp_path / "out" / "results.jsonl").read_text().splitlines()
    names = [json.loads(line)["name"] for line in lines]
    assert names.count("D1_SURVEY_0_none") == 1  # not again
    assert names.count("A1_SURVEY_0_none") == 2
    assert "other settings" in batch("--mission", "gate")


def test_a_low_score_fails(batch):
    assert batch("--min-score", "1000") == 0
    assert "below 1200" in batch("--min-score", "1200")


def test_against_another_version(batch, tmp_path, capsys):
    before = tmp_path / "before.jsonl"
    old = [
        {"name": f"D1_SURVEY_{seed}_none", "score": s} for seed, s in ((0, 900), (1, 921), (7, 0))
    ]
    before.write_text("\n".join(map(json.dumps, old)))
    assert batch("--seeds", "3", "--jobs", "3", "--against", str(before)) == 0
    shown = capsys.readouterr().out
    assert "+90 +-10 over 2 runs" in shown and "other settings" not in shown
    # Made in other conditions, it says nothing about the version
    (tmp_path / "batch.json").write_text('{"mission": "competition", "quality": "good"}')
    assert batch("--seeds", "3", "--against", str(before)) == 0
    shown = capsys.readouterr().out
    assert "was made with other settings" in shown and "conditions" in shown.split("settings")[1]


def test_the_coin_is_the_seeds():
    args = score.parse(["--coin-flip", "random", "--seeds", "20", "--courses", "D1", "--out", "x"])
    runs = score.runs_of(args)
    assert runs == score.runs_of(args)
    assert {run.coin_flip for run in runs} == {"heads", "tails"}
    assert score.parse(["--seeds", "3,8,"]).seeds == [3, 8]


def test_no_runs_are_no_success(batch, capsys):
    assert batch("--seeds", "0") == 2
    assert "that makes no runs" in capsys.readouterr().err


@pytest.mark.parametrize(
    "how, ignored",
    [
        (signal.SIGINT, signal.SIGQUIT),
        (signal.SIGTERM, signal.SIGQUIT),
        (signal.SIGKILL, signal.SIGQUIT),
        (signal.SIGKILL, signal.SIGINT),  # as a script's background job
    ],
)
def test_interrupted_it_takes_everything_along(batch, tmp_path, how, ignored):
    """Even killed outright: then launch gets a SIGINT, and stops what it can."""
    out = tmp_path / "out"
    code = "from sub_sim.score import main; main()"
    process = subprocess.Popen(
        [sys.executable, "-c", code, "--out", str(out), "--seeds", "3"],
        preexec_fn=lambda: signal.signal(ignored, signal.SIG_IGN),
    )
    child = out / "child_D1_SURVEY_0_none"
    deadline = time.monotonic() + 30
    while not child.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    process.send_signal(how)
    process.wait(timeout=60)
    if how == signal.SIGKILL:
        # The pretend launch dies of it and leaves its child, which real ones do not
        os.kill(int(child.read_text()), signal.SIGKILL)
        time.sleep(0.5)
    else:
        assert process.returncode == 130
    commands = []
    for command in Path("/proc").glob("[0-9]*/cmdline"):
        with contextlib.suppress(OSError):  # gone
            commands.append(command.read_text(errors="replace"))
    assert not [command for command in commands if str(out) in command]
