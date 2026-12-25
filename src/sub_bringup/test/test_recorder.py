"""The recorder, once with a real `ros2 bag record`, else with a stand-in for it."""

import importlib.util
import os
import signal
import time
from datetime import datetime
from pathlib import Path

import pytest
import rclpy
from diagnostic_updater import DiagnosticStatusWrapper
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage

from sub_bringup import recorder
from sub_bringup.recorder import LATCHED, Recorder, Runs, new_folder
from sub_mission_interfaces.msg import MissionStatus

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "bags.py"
spec = importlib.util.spec_from_file_location("bags", SCRIPT)
bags = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bags)


pytestmark = pytest.mark.usefixtures("own_domain")  # a stack already running is not recorded


def test_what_is_a_run():
    runs = Runs()
    # Released from the start: sub_control does not arm either.
    assert runs.switched(False) == "" and runs.switched(True) == ""
    assert runs.switched(False) == "released" and runs.switched(False) == ""
    # However short the kill was
    assert runs.switched(True) == "killed" and runs.switched(True) == ""
    assert runs.switched(False) == "released"


def test_two_boots_at_the_same_time_make_two_bags(tmp_path):
    now = datetime(2027, 8, 1, 9, 30)
    first = new_folder(tmp_path, "marlin_v3_gate", now)
    assert first.name == "2027-08-01_09-30-00_marlin_v3_gate"
    first.mkdir()
    assert new_folder(tmp_path, "marlin_v3_gate", now).name == f"{first.name}_2"
    assert new_folder(tmp_path, "", now).name == "2027-08-01_09-30-00"


@pytest.fixture
def make(tmp_path, monkeypatch):
    """A recorder with parameters, whose bags are in tmp_path."""
    nodes = []
    monkeypatch.setattr(Recorder, "_free", lambda _: 100e9)

    def make(**parameters):
        given = {"bag_dir": tmp_path / "bags", "label": "marlin_v3"} | parameters
        words = [w for name, value in given.items() for w in ("-p", f"{name}:={value}")]
        rclpy.init(args=["--ros-args", "-r", "__ns:=/marlin_v3", *words])
        nodes.append(Recorder())
        return nodes[-1]

    yield make
    for node in nodes:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def stand_in(monkeypatch):
    """For `ros2 bag record`: it only makes the folder."""
    script = 'mkdir -p "$1"; trap "exit 0" TERM; while :; do sleep 0.05; done'
    monkeypatch.setattr(
        Recorder, "command", lambda _, bag: ["bash", "-c", script, "bash", str(bag)]
    )


def report(node) -> DiagnosticStatusWrapper:
    return node._diagnose(DiagnosticStatusWrapper())


def test_it_does_not_start_on_a_nearly_full_disk(make, stand_in, monkeypatch, tmp_path):
    monkeypatch.setattr(Recorder, "_free", lambda _: 9.9e9)
    node = make()
    assert node.process is None
    assert report(node).level == b"\2" and "9.9 GB free, a bag needs 10" in report(node).message
    assert not list((tmp_path / "bags").iterdir())


def test_it_stops_before_the_disk_is_full(make, stand_in, monkeypatch):
    node = make()
    node.step()
    assert node.process is not None and report(node).level == b"\0"
    monkeypatch.setattr(Recorder, "_free", lambda _: 4.9e9)
    node.step()
    assert node.process is None and "stopped with 4.9 GB free" in report(node).message
    node.step()
    assert node.process is None
    # There is room again: the next bag needs no restart of the stack.
    monkeypatch.setattr(Recorder, "_free", lambda _: 100e9)
    node.step()
    assert node.process is not None


def test_a_folder_that_cannot_be_made_is_said(make, stand_in, tmp_path):
    """BAG_DIR on a disk that is not plugged in."""
    (tmp_path / "mnt").write_text("")
    node = make(bag_dir=tmp_path / "mnt" / "bags")
    assert node.process is None
    assert report(node).level == b"\2" and "no bag folder" in report(node).message


def test_run_config_switches_it(make, stand_in, monkeypatch):
    """And hears at once how it went."""
    node = make(record="false")
    assert node.process is None and report(node).level == b"\1"
    node.set_parameters([rclpy.Parameter("record", value=True)])
    assert node.process is not None and node.get_parameter("problem").value == ""
    node.set_parameters([rclpy.Parameter("record", value=False)])
    assert node.process is None
    monkeypatch.setattr(Recorder, "_free", lambda _: 4.9e9)
    node.set_parameters([rclpy.Parameter("record", value=True)])
    assert node.process is None and "GB free" in node.get_parameter("problem").value


def test_the_metadata_does_not_claim_the_role_of_later_runs(make, monkeypatch):
    monkeypatch.setattr(Recorder, "start", lambda _: None)
    node = make(custom_data="[role=SURVEY, gains=control/gains.yaml]")
    command = node.command(Path("bag"))
    said = command[command.index("--custom-data") + 1 :]
    assert said[:2] == ["launched_role=SURVEY", "gains=control/gains.yaml"]


def test_a_recorder_that_died_is_replaced(make, stand_in):
    node = make()
    first = node.bag
    while not first.exists():
        time.sleep(0.01)
    node.process.send_signal(signal.SIGKILL)
    node.process.wait()
    node.step()
    assert node.process is None and "ended by itself" in report(node).message
    node.retry_at = 0.0
    node.step()
    assert node.process is not None and node.bag != first


def test_a_split_that_nobody_told_of(make, stand_in, monkeypatch):
    """Else its mark would be taken for the next split's, and so on to the end of the bag."""
    monkeypatch.setattr(recorder, "SPLIT_TOLD", 0.0)
    node = make()
    for name in ("b_9.mcap", "b_10.mcap"):
        node.bag.mkdir(exist_ok=True)
        (node.bag / name).touch()
    for killed in (True, False):
        node._on_kill_switch(Bool(data=killed))
    node.step()
    assert "released" in (node.bag / "runs.txt").read_text() and not node.marks
    # One that never got past waiting is still named.
    waiting = MissionStatus(state=MissionStatus.WAITING, mission="gate", role="SEARCH")
    node._on_mission_status(waiting)
    node._on_kill_switch(Bool(data=True))
    node.step()
    lines = (node.bag / "runs.txt").read_text().splitlines()
    assert [line.split("\t")[2] for line in lines] == ["b_10.mcap", "b_9.mcap"]
    assert lines[1].endswith("\tgate SEARCH")
    # A release without one, as to try the kill switch, is a run too.
    node._on_mission_status(MissionStatus(state=MissionStatus.WAITING, mission="", role="SURVEY"))
    for killed in (False, True):
        node._on_kill_switch(Bool(data=killed))
        node.step()
    assert (node.bag / "runs.txt").read_text().endswith("\tno mission\n")


def test_a_run_is_in_files_of_its_own(make):
    """With the real thing: split at the release and the kill, and each file readable alone."""
    node = make()
    stack = rclpy.create_node("stack", namespace="/marlin_v3")
    switch = stack.create_publisher(Bool, "kill_switch", LATCHED)
    status = stack.create_publisher(MissionStatus, "mission/status", LATCHED)
    # The run before was the other role's.
    status.publish(MissionStatus(state=MissionStatus.STOPPED, mission="gate", role="SURVEY"))
    stack.create_publisher(String, "robot_description", LATCHED).publish(String(data="<robot/>"))
    static = stack.create_publisher(TFMessage, "/tf_static", LATCHED)
    static.publish(TFMessage(transforms=[TransformStamped(child_frame_id="marlin_v3/imu_link")]))

    def spin(until, timeout=30.0):
        end = time.monotonic() + timeout
        while not until():
            assert time.monotonic() < end, "it did not happen"
            for each in (node, stack):
                rclpy.spin_once(each, timeout_sec=0.02)

    def marks():
        path = node.bag / "runs.txt"
        return path.read_text().splitlines() if path.exists() else []

    try:
        switch.publish(Bool(data=True))
        spin(lambda: node.splitter.service_is_ready() and node.mission and node.static_transforms)
        switch.publish(Bool(data=False))
        spin(lambda: len(marks()) == 1)
        assert "SURVEY" not in marks()[0]
        status.publish(MissionStatus(state=MissionStatus.RUNNING, mission="gate", role="SEARCH"))
        spin(lambda: "SEARCH" in node.mission)
        # What run_config has chosen for the release after this run is not this run's.
        status.publish(MissionStatus(state=MissionStatus.WAITING, mission="gate", role="SURVEY"))
        spin(lambda: node.next_mission)
        switch.publish(Bool(data=True))
        spin(lambda: len(marks()) == 2)
        assert "Finished" in node.stop()
    finally:
        stack.destroy_node()

    files = sorted(path.name for path in node.bag.glob("*.mcap"))
    assert (node.bag / "metadata.yaml").exists()
    [run] = bags.runs((node.bag / "runs.txt").read_text(), os.listdir(node.bag))
    assert run.mission == "gate SEARCH" and run.killed
    # Without what came before and after it. A slow computer may have been asked for a split twice.
    assert files[0] not in run.files and files[-1] not in run.files
    for topic in (b"/tf_static", b"/marlin_v3/robot_description"):
        assert topic in (node.bag / run.files[0]).read_bytes()
