"""The recorder, with the real `ros2 bag record`."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
import rosbag2_py
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper
from rclpy.parameter import Parameter
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message
from std_msgs.msg import Bool, Int64

from sub_bringup import recorder as module
from sub_bringup.recorder import Recorder

PATIENCE = 15.0  # [s]


@pytest.fixture
def folder(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(module, "BAGS", tmp_path / "bags")
    return tmp_path / "bags"


@pytest.fixture
def recorder(own_domain, folder):
    rclpy.init(args=["--ros-args", "-p", "record:=true", "-p", "exclude_regex:=/secret$"])
    recorder = Recorder()
    yield recorder
    recorder.stop()
    rclpy.shutdown()


@pytest.fixture
def switch(recorder):
    """The kill switch: True kills."""
    latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    publisher = recorder.create_publisher(Bool, "kill_switch", latched)
    return lambda killed: publisher.publish(Bool(data=killed))


def wait_for(condition, meanwhile=lambda: time.sleep(0.1)) -> None:
    end = time.monotonic() + PATIENCE
    while not condition():
        assert time.monotonic() < end, "it did not happen"
        meanwhile()


def spin(recorder: Recorder, until) -> None:
    wait_for(until, meanwhile=lambda: rclpy.spin_once(recorder, timeout_sec=0.1))


def read(bag: Path) -> dict[str, list[bytes]]:
    """Its messages by topic."""
    reader = rosbag2_py.SequentialReader()
    reader.open_uri(str(bag))
    messages: dict[str, list[bytes]] = {}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        messages.setdefault(topic, []).append(data)
    return messages


def report(recorder: Recorder) -> tuple[bytes, str]:
    status = recorder._diagnose(DiagnosticStatusWrapper())
    return status.level, status.message


def test_each_run_is_whole_in_a_bag_of_its_own(recorder, switch, folder):
    counts, secret = (recorder.create_publisher(Int64, name, 100) for name in ("count", "secret"))
    counted = 0

    def count() -> None:
        nonlocal counted
        counted += 1
        counts.publish(Int64(data=counted))
        secret.publish(Int64())

    recorder.create_timer(0.02, count)
    switch(True)
    runs = []
    for _ in range(2):
        spin(recorder, lambda: counts.get_subscription_count() == 1)
        spin(recorder, lambda start=counted: counted > start + 20)
        bag, count_at_release = recorder.bag, counted
        switch(False)
        spin(recorder, lambda: not recorder.killed)
        spin(recorder, lambda start=counted: counted > start + 50)
        assert recorder.bag == bag, "the release ended the bag"
        switch(True)
        runs.append((bag, count_at_release, counted))
        spin(recorder, lambda bag=bag: recorder.bag != bag)

    for bag, count_at_release, count_at_kill in runs:
        messages = read(bag)
        found = [deserialize_message(data, Int64).data for data in messages["/count"]]
        assert found == list(range(found[0], found[-1] + 1)), "some were lost"
        # The last one may still be on its way when the kill arrives.
        assert found[0] < count_at_release and found[-1] >= count_at_kill - 1
        assert "/secret" not in messages
        assert (bag / "released").exists() and (bag / "changes.diff").exists()
    recorder.stop()
    assert not (recorder.bag / "released").exists(), "the wait after the last run passes for one"


def test_it_records_only_while_it_is_told_to(recorder, folder):
    recorder.set_parameters([Parameter("record", value=False)])
    spin(recorder, lambda: report(recorder)[0] == DiagnosticStatus.WARN)
    assert not any(folder.iterdir())
    recorder.set_parameters([Parameter("record", value=True)])
    spin(recorder, lambda: any(folder.glob("*/*.mcap")))
    recorder.set_parameters([Parameter("record", value=False)])
    spin(recorder, lambda: any(folder.glob("*/metadata.yaml")))


def test_a_recording_does_not_outlive_its_node(own_domain, tmp_path):
    """It would go on without the limit on the disk's space, and beside the next one."""
    (tmp_path / "install/share").mkdir(parents=True)
    command = [sys.executable, "-m", "sub_bringup.recorder", "--ros-args", "-p", "record:=true"]
    node = subprocess.Popen(command, env=os.environ | {"PIXI_PROJECT_ROOT": str(tmp_path)})
    try:
        wait_for(lambda: any((tmp_path / "bags").glob("*/*.mcap")))
    finally:
        node.kill()
        node.wait()
    wait_for(lambda: any((tmp_path / "bags").glob("*/metadata.yaml")))


def test_a_recording_that_hangs_at_its_end_costs_no_later_run(
    recorder, switch, folder, monkeypatch, tmp_path
):
    ros2 = tmp_path / "bin/ros2"
    ros2.parent.mkdir()
    ros2.write_text("#!/bin/bash\ntrap '' INT TERM\nmkdir \"$7\"\nwhile :; do sleep 0.1; done\n")
    ros2.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ros2.parent}:{os.environ['PATH']}")
    monkeypatch.setattr(module, "CLOSING_TIME", 0.5)
    spin(recorder, lambda: recorder.is_recording and recorder.bag.exists())
    first, hanging = recorder.bag, recorder.process
    switch(False)
    spin(recorder, lambda: not recorder.killed)
    switch(True)
    spin(recorder, lambda: recorder.is_recording and recorder.bag != first)
    assert hanging.poll() is not None and (first / "released").exists()


def test_it_leaves_room_on_the_disk(recorder, folder, monkeypatch):
    spin(recorder, lambda: any(folder.glob("*/*.mcap")))
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=4e9))
    spin(recorder, lambda: any(folder.glob("*/metadata.yaml")))
    assert report(recorder) == (DiagnosticStatus.ERROR, "the disk is nearly full")
