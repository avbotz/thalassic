"""The recorder: with a real `ros2 bag record` where a bag's content matters, else with a stand-in."""

import contextlib
import signal
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest
import rclpy
from diagnostic_updater import DiagnosticStatusWrapper
from rclpy.executors import SingleThreadedExecutor
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool, Int64, String

from sub_bringup.bag import open_bag
from sub_bringup.recorder import LATCHED, Recorder, new_folder

pytestmark = pytest.mark.usefixtures("own_domain")  # a stack already running is not recorded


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
        given = {"bag_dir": tmp_path / "bags", "label": "marlin_v3", "record": "true"}
        given |= parameters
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


def test_its_parameter_switches_it_and_says_at_once_how_it_went(make, stand_in, monkeypatch):
    node = make(record="false")
    assert node.process is None and report(node).level == b"\1"
    node.set_parameters([rclpy.Parameter("record", value=True)])
    assert node.process is not None and node.get_parameter("problem").value == ""
    node.set_parameters([rclpy.Parameter("record", value=False)])
    assert node.process is None
    monkeypatch.setattr(Recorder, "_free", lambda _: 4.9e9)
    node.set_parameters([rclpy.Parameter("record", value=True)])
    assert node.process is None and "GB free" in node.get_parameter("problem").value


def test_the_metadata_has_what_the_launch_gave(make):
    node = make(record="false", custom_data="[role=SURVEY, gains=control/gains.yaml]")
    command = node.command(Path("bag"))
    said = command[command.index("--custom-data") + 1 :]
    assert said[:2] == ["role=SURVEY", "gains=control/gains.yaml"]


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


def test_what_was_not_committed_is_in_the_bag(make, stand_in, monkeypatch):
    monkeypatch.setattr("sub_bringup.workspace.changes", lambda _: "+one line")
    node = make()
    while not node.bag.exists():
        time.sleep(0.01)
    node.step()
    assert (node.bag / "changes.diff").read_text() == "+one line"


class Counter:
    """A stack that counts at 100 Hz, in a thread of its own, also while the recorder is busy."""

    def __init__(self):
        self.count = 0  # the next to be published
        self.node = rclpy.create_node("counter", namespace="/marlin_v3")
        self.switch = self.node.create_publisher(Bool, "kill_switch", LATCHED)
        self.counts = self.node.create_publisher(Int64, "count", 100)
        self.clock = self.node.create_publisher(Clock, "/clock", 10)
        self.description = self.node.create_publisher(String, "robot_description", LATCHED)
        self.description.publish(String(data="<robot/>"))
        self.node.create_timer(0.01, self._publish)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin)
        self.thread.start()

    def _publish(self) -> None:
        self.clock.publish(Clock(clock=self.node.get_clock().now().to_msg()))
        self.counts.publish(Int64(data=self.count))
        self.count += 1

    def turn(self, killed: bool) -> int:
        """The kill switch, and says the count at which it turned."""
        count = self.count
        self.switch.publish(Bool(data=killed))
        return count

    def close(self) -> None:
        self.executor.shutdown()
        self.thread.join()
        self.node.destroy_node()


@pytest.mark.parametrize("sim", ["false", "true"])
def test_every_message_between_a_release_and_its_kill_is_in_the_bag_of_that_run(make, sim):
    node = make(sim=sim)
    first, runs = node.bag, []

    def spin(until, timeout=30.0):
        end = time.monotonic() + timeout
        while not until():
            assert time.monotonic() < end, "it did not happen"
            rclpy.spin_once(node, timeout_sec=0.02)

    with contextlib.closing(Counter()) as stack:

        def dwell(counts=60):
            end = stack.count + counts
            spin(lambda: stack.count >= end)

        def wait_for_recording():
            spin(lambda: stack.counts.get_subscription_count() == 1)
            dwell()

        wait_for_recording()
        stack.turn(killed=True)
        dwell()
        assert node.process and node.bag == first, "a kill without a release ended a bag"
        for _ in range(2):
            wait_for_recording()
            bag, released = node.bag, stack.turn(killed=False)
            dwell()
            runs.append((bag, released, stack.turn(killed=True)))
            spin(lambda bag=bag: node.bag != bag)

    for bag, released, killed in runs:
        messages = read(bag)
        counts = [deserialize_message(data, Int64).data for data in messages["/marlin_v3/count"]]
        assert counts == list(range(counts[0], counts[-1] + 1)), "some were lost"
        assert counts[0] < released and counts[-1] >= killed - 1
        assert messages["/marlin_v3/robot_description"], "it cannot be read alone"
        assert (bag / "released").exists()
    node.set_parameters([rclpy.Parameter("record", value=False)])
    assert not (node.bag / "released").exists(), "the wait after the last run passes for one"


def read(bag: Path) -> dict[str, list[bytes]]:
    """Its messages by topic."""
    reader = open_bag(bag)
    messages: dict[str, list[bytes]] = {}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        messages.setdefault(topic, []).append(data)
    return messages
