"""sim_referee by its topics: it scores a run as the referee does, says how it ended, what the
vehicle ran into, and how wrong the vehicle was."""

import json
import math
from dataclasses import replace

import pytest
from deeds import LARGE, OUR_CRATE, OUR_ROW, SURFACING, THE_GATE, worth
from pilot import Pilot
from rcl_interfaces.msg import Log
from std_msgs.msg import String

import sub_sim.referee_node
from sub_mission_interfaces.msg import MissionStatus
from sub_sim.randomize_locs import nominal_truth
from sub_sim.referee_node import SimReferee
from sub_sim.truth import Errors, at, bodies
from sub_vision_interfaces.msg import Prop, PropArray

RUNNING, WAITING = MissionStatus.RUNNING, MissionStatus.WAITING


@pytest.fixture
def referee(world):
    """A pilot in front of the node, released, with its mission running."""

    def make(side=1, truth=None, **parameters) -> Pilot:
        truth = truth or nominal_truth("D1")
        pilot = Pilot(None, truth, side, dt=0.04)
        pilot.judge = world(SimReferee, truth, role=pilot.role, **parameters)
        pilot.judge.kill_switch(0.0, True)
        pilot.release()
        pilot.judge.mission(RUNNING)
        return pilot

    return make


def tasks(pilot: Pilot) -> dict[str, float]:
    return pilot.judge.report()["tasks"]


def skip(pilot: Pilot, seconds: float) -> None:
    """Without what happens meanwhile."""
    pilot.time += seconds
    pilot.wait(0.1)


def test_a_run_is_scored_from_the_simulators_topics(referee, tmp_path, monkeypatch):
    pilot = referee(side=-1, output_dir=tmp_path / "score")
    file = tmp_path / "score" / "score.json"
    deeds = [THE_GATE, OUR_ROW, OUR_CRATE, LARGE, SURFACING]
    for deed in deeds:
        deed.fly(pilot)
    assert tasks(pilot) == worth(deeds)
    assert json.loads(file.read_text())["state"] == "running"
    pilot.judge.mission(MissionStatus.SUCCEEDED)
    monkeypatch.setattr(sub_sim.referee_node, "SAVE_PERIOD", 0.0)  # that is on the wall clock
    pilot.wait(5.5)
    report = pilot.judge.report()
    assert (report["state"], report["ended"]) == ("over", "mission finished")
    minutes = (900.0 - report["time"]) / 60
    assert tasks(pilot) == {**worth(deeds), "time": pytest.approx(100 * minutes, abs=0.2)}
    saved = json.loads(file.read_text())
    assert saved.pop("clock") == pytest.approx(pilot.time, abs=0.03)  # it still runs
    assert saved == report

    pilot.judge.kill_switch(pilot.time, True)
    pilot.release()
    report = json.loads(file.read_text())
    assert (report["run"], report["state"], report["score"]) == (2, "running", 0)
    assert report["events"] == []


@pytest.mark.parametrize(
    "states, silence, ended",
    [
        ([MissionStatus.SUCCEEDED], 0.0, "mission finished"),
        ([MissionStatus.FAILED], 0.0, "mission failed"),
        ([], 32.0, "the mission fell silent"),
        ([], 28.0, ""),  # what supervises it may still replace one that hangs
        ([MissionStatus.STOPPED], 20.0, ""),
        ([MissionStatus.STOPPED, RUNNING], 20.0, ""),  # started again
    ],
)
def test_a_run_ends_with_its_mission(referee, states, silence, ended):
    pilot = referee()
    pilot.wait(0.5)
    for state in states:
        pilot.judge.mission(state)
        skip(pilot, silence)
    skip(pilot, silence if not states else 0.0)
    skip(pilot, 3.0)
    assert pilot.judge.report()["state"] == "running"  # a marker may still be falling
    skip(pilot, 2.0)
    assert pilot.judge.report()["ended"] == ended


def test_the_next_run_is_the_next_missions(referee):
    """Whose role the crew may have changed, and which takes a while to start."""
    pilot = referee()
    pilot.judge.mission(WAITING, role="SEARCH")
    pilot.judge.mission(RUNNING, task="slalom")
    pilot.wait(0.1)
    assert pilot.judge.report()["role"] == "SURVEY"
    pilot.judge.kill_switch(pilot.time, True)
    pilot.wait(0.1)
    assert pilot.judge.report()["ended"] == "killed during slalom"
    pilot.release()
    skip(pilot, 40.0)
    report = pilot.judge.report()
    assert (report["run"], report["state"], report["role"]) == (2, "running", "SEARCH")
    pilot.judge.kill_switch(pilot.time, True)
    pilot.wait(0.1)
    assert pilot.judge.report()["ended"] == "killed"


def test_the_end_says_during_which_task_also_if_the_mission_was_just_being_replaced(referee):
    """Another process that takes over waits first, and has no task yet."""
    pilot = referee()
    pilot.judge.mission(RUNNING, task="bins")
    pilot.judge.mission(WAITING)
    pilot.judge.kill_switch(pilot.time, True)
    pilot.wait(0.1)
    assert pilot.judge.report()["ended"] == "killed during bins"


def test_a_release_before_the_first_odometry_counts_from_there(world):
    """The simulator's clock need not start at zero."""
    pilot = Pilot(None, nominal_truth("D1"))
    pilot.judge = world(SimReferee, pilot.truth)
    pilot.judge.kill_switch(0.0, False)
    skip(pilot, 5000.0)
    pilot.wait(0.9)
    pilot.judge.kill_switch(pilot.time, True)
    pilot.wait(0.1)
    report = pilot.judge.report()
    assert (report["ended"], report["time"]) == ("killed", pytest.approx(1.0, abs=0.05))


def test_what_the_vehicle_runs_into_is_said(referee):
    """What holds it, while it does, as a warning: such a run is over for a real one."""
    truth = replace(nominal_truth("D1"), conditions="pool", errors=Errors(bearing=7.5))
    pilot = referee(truth=truth)
    logged = pilot.judge.hear(Log, "/rosout", 100)
    names = {prop: body for body, prop in bodies(truth).items()}

    def touch(*what: str) -> None:
        pilot.judge.say("sim/contacts", String(data="\n".join(what)))

    for touched, seconds in (
        (["nut_bolt"], 0.5),  # an object is there to be touched
        ([names["bins"]], 0.5),
        ([], 0.7),
        ([names["bins"], names["slalom_2"]], 0.7),
        ([names["slalom_2"]], 8.7),
    ):
        touch(*touched)
        pilot.wait(seconds)
    assert not [m for m in logged if m.level == Log.WARN]
    pilot.wait(1.2)
    [warning] = [m.msg for m in logged if m.level == Log.WARN]
    assert "HELD by slalom_2 for 10 s" in warning
    touch()
    pilot.wait(1.3)
    report = pilot.judge.report()
    assert report["held"] == {"slalom_2": pytest.approx(10.6, abs=0.3)}
    assert report["touched"] == {"bins": pytest.approx(1.9, abs=0.3), **report["held"]}
    pilot.judge.kill_switch(pilot.time, True)
    pilot.wait(0.1)
    table = next(m.msg for m in logged if m.msg.startswith("run 1: 0 points as SURVEY, killed"))
    assert f"HELD by slalom_2 for {report['held']['slalom_2']:g} s" in table
    assert "pool: bearing 7.5" in table


def test_how_wrong_the_vehicle_was_is_noted_with_every_event(referee):
    """About itself, and about where it had the prop from there: it never scores, but says why something
    was missed. A pose reset in the middle of the run takes the error along."""
    pilot = referee()
    world = pilot.judge
    world.pose_reset()
    pilot.wait(0.3)
    exact, drift = world.odom, at(0.05, 0.2, 0.0, 0.01)
    world.odom = drift @ exact

    def believed(name: str, place) -> Prop:
        prop = Prop(name=name, times_seen=42)
        prop.pose.pose.orientation.w = 1.0
        p = prop.pose.pose.position
        p.x, p.y, p.z = (world.odom @ place).xyz
        return prop

    def check(deed, name: str) -> dict:
        """Of its last event."""
        deed.fly(pilot)
        event = [event for event in pilot.judge.report()["events"] if event.get("prop") == name][-1]
        off = pilot.pose.inverse() @ exact.inverse() @ world.odom @ pilot.pose
        assert event["off"]["position"] == pytest.approx(off.xyz, abs=0.03)
        assert event["off"]["heading"] == pytest.approx(math.degrees(0.01), abs=0.03)
        return event["off"]

    # The mission has the gate 5 cm further away than it is, and does not know which crate is 1
    gate = believed("gate", pilot.props["gate"] @ at(0.05, 0.0))
    crate = believed("bin_SURVEY_2", pilot.props["bin_SURVEY_1"])
    world.say("vision/props", PropArray(props=[gate, crate]), 10)
    off = check(THE_GATE, "gate")
    assert (off["prop"], off["seen"]) == (pytest.approx([0.05, 0.0, 0.0], abs=0.01), 42)
    assert check(OUR_CRATE, "bin_SURVEY_1")["prop"] == pytest.approx([0.0, 0.0, 0.0], abs=0.01)

    exact = world.pose_reset(at(1.0, -2.0, 0.0, 0.4)) @ exact
    pilot.wait(0.3)
    assert "prop" not in check(OUR_ROW, "slalom_1")
