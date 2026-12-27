"""The recorder: through whatever happens to it, second by second, with a stand-in for `ros2 bag
record`; and with a real one, whose bags are read again."""

import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool, Int64, String
from tf2_msgs.msg import TFMessage
from vehicle import write

from sub_bringup import recorder
from sub_bringup.bag import open_bag
from sub_bringup.recorder import LATCHED, Recorder

pytestmark = pytest.mark.usefixtures("own_domain")  # a stack already running is not recorded
OK, WARN, ERROR = DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR


class Stack:
    """A recorder, and what it hears of the vehicle."""

    def __init__(self, folder: Path, **parameters):
        self.disk = folder / "disk"
        self.disk.mkdir()
        given = {"bag_dir": self.disk / "bags", "label": "marlin_v3", "record": "true"} | parameters
        words = [w for name, value in given.items() for w in ("-p", f"{name}:={value}")]
        rclpy.init(args=["--ros-args", "-r", "__ns:=/marlin_v3", *words])
        self.world = rclpy.create_node("world")
        self.reports: list[DiagnosticStatus] = []
        self.world.create_subscription(DiagnosticArray, "/diagnostics", self._on_report, 10)
        self.recorder = Recorder()
        self.switch = self.world.create_publisher(Bool, "kill_switch", LATCHED)

    def unplug_the_disk(self) -> None:
        self.disk.rename(self.disk.with_name("elsewhere"))
        self.disk.write_text("")  # below which no folder can be made

    def plug_it_in(self) -> None:
        if self.disk.is_file():
            self.disk.unlink()
            self.disk.with_name("elsewhere").rename(self.disk)

    def _on_report(self, msg: DiagnosticArray) -> None:
        self.reports += [status for status in msg.status if status.values]  # else it only starts up

    def spin(self, until, what: str, timeout=30.0) -> None:
        end = time.monotonic() + timeout
        while not until():
            assert time.monotonic() < end, f"no {what}"
            for node in (self.recorder, self.world):
                rclpy.spin_once(node, timeout_sec=0.01)

    def report(self) -> DiagnosticStatus:
        for _ in range(5):  # what it said by itself before
            rclpy.spin_once(self.world, timeout_sec=0)
        self.reports.clear()
        self.recorder.diagnostics.force_update()
        self.spin(lambda: self.reports, "report")
        return self.reports[-1]

    def close(self) -> None:
        self.recorder.stop()
        for node in (self.recorder, self.world):
            node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def make(tmp_path, monkeypatch):
    """A Stack, in a workspace that was deployed."""
    for name, text in {"version": "v1-5-gabc", "vehicle_head": "", "changes.diff": "+x\n"}.items():
        write(tmp_path / "thalassic" / "install" / "deployed" / name, text)
    monkeypatch.setenv("PIXI_PROJECT_ROOT", str(tmp_path / "thalassic"))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    stacks = []

    def make(**parameters) -> Stack:
        stacks.append(Stack(tmp_path, **parameters))
        return stacks[-1]

    yield make
    for stack in stacks:
        stack.close()


@pytest.fixture
def seconds(monkeypatch):
    """The recorder's, which pass at once; the disk's free space [GB]; and a stand-in for ros2 bag,
    which needs a moment to finish."""
    script = """mkdir -p "$1"
    trap 'sleep 0.05; touch "$1/finished"; exit 0' TERM; touch "$1/begun"
    while :; do sleep 0.02; done"""
    monkeypatch.setattr(
        Recorder, "command", lambda _, bag: ["bash", "-c", script, "bash", str(bag)]
    )
    now = SimpleNamespace(passed=1000.0, free=100.0)

    def monotonic() -> float:
        now.passed += 1e-6
        return now.passed

    monkeypatch.setattr(recorder, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=now.free * 1e9))

    def one_more(stack: Stack) -> None:
        now.passed += 1.0
        stack.recorder.step()

    now.one_more = one_more
    return now


@pytest.mark.parametrize("seed", range(4))
def test_it_records_whenever_it_should_and_can(make, seconds, monkeypatch, seed):
    """And else says why not. Without a battery for the vehicle's clock, bags may begin at the same
    time as others."""
    boot = SimpleNamespace(now=lambda: datetime(2027, 8, 1, 9, 30))
    monkeypatch.setattr(recorder, "datetime", boot)
    chance = random.Random(seed)
    wanted = chance.random() < 0.7
    stack = make(record=str(wanted).lower())
    node, story = stack.recorder, []
    began, lasted, died = [node.bag] if wanted else [], set(), set()
    waited = 0  # [s] while it could record
    for bag in began:
        stack.spin((bag / "begun").exists, "bag")

    for _ in range(120):
        plugged_in = stack.disk.is_dir()
        events = {
            "nothing": 6,
            "record": 2,
            "disk": 4,
            "died": 2,
            "unplugged": 1 if plugged_in else 6,
        }
        [event] = chance.choices([*events], [*events.values()])
        story.append(event)
        before, was_recording = node.bag, node.process is not None
        if event == "record":
            wanted, waited = not wanted, 0
            node.set_parameters([rclpy.Parameter("record", value=wanted)])
        elif event == "disk":
            seconds.free = chance.choice((100.0, 100.0, 10.1, 9.9, 5.1, 4.9))
            story.append(f"{seconds.free} GB free")
        elif event == "died" and was_recording:
            node.process.kill()
            node.process.wait()
            died.add(node.bag)
            waited = -5  # [s] until it tries again
        elif event == "unplugged" and not was_recording:
            if plugged_in:
                stack.unplug_the_disk()
            else:
                stack.plug_it_in()
                waited = -5
        if event != "record":  # which it is told about at once
            seconds.one_more(stack)

        recording = node.process is not None
        if recording and node.bag == before:
            lasted.add(node.bag)
        elif recording:
            began.append(node.bag)
            stack.spin((node.bag / "begun").exists, "bag")
        can = stack.disk.is_dir() and seconds.free >= 10.0
        waited = waited + 1 if wanted and can else min(waited, 0)
        assert not (recording and not wanted), story
        assert not (recording and seconds.free < 5.0), story
        assert not (recording and node.bag != before and seconds.free < 10.0), story
        assert recording or waited < 1 or event == "died", story
        # It goes on until the disk is nearly full
        if was_recording and wanted and seconds.free > 5.0 and event != "died":
            assert recording and node.bag == before, story

        problem, report = node.get_parameter("problem").value, stack.report()
        assert (problem == "") == (recording or not wanted), (problem, story)
        assert report.level == (OK if recording else ERROR if wanted else WARN), story
        assert (node.bag.name if recording else problem) in report.message, story

    if node.process is not None:
        assert "Finished" in node.stop()
    names = [bag.name for bag in began]
    at_that_time = "2027-08-01_09-30-00_marlin_v3"
    later = [f"{at_that_time}_{number}" for number in range(2, len(names) + 1)]
    assert names == [at_that_time, *later] and len(names) > 2
    stack.plug_it_in()
    for bag in began:
        assert (bag / "finished").exists() == (bag not in died), "it was not waited for"
        assert bag not in lasted or (bag / "changes.diff").read_text() == "+x\n"


@pytest.mark.parametrize(
    "free, says",
    [(9.94, "9.9 GB free, a bag needs 10"), (4.94, "stopped with 4.9 GB free: delete old bags")],
)
def test_the_crew_is_told_how_full_the_disk_is(make, seconds, free, says):
    if "stopped" not in says:
        seconds.free = free
    stack = make()
    seconds.free = free
    if "stopped" in says:
        seconds.one_more(stack)
    assert says in stack.recorder.get_parameter("problem").value


def test_it_says_how_fast_the_bag_grows(make, seconds):
    """preflight tells by it how long the disk will last."""
    stack = make()
    stack.spin((stack.recorder.bag / "begun").exists, "bag")
    seconds.one_more(stack)
    (stack.recorder.bag / "b_0.mcap").write_bytes(bytes(2_000_000))
    seconds.one_more(stack)
    values = {pair.key: float(pair.value) for pair in stack.report().values}
    assert values["bytes"] >= 2e6 and 0.9e6 < values["bytes_per_second"] < 2.1e6


@pytest.mark.parametrize("sim", ["false", "true"])
def test_every_message_between_a_release_and_its_kill_is_in_the_bag_of_that_run(make, sim):
    """Which begins with the wait before it, and can be read alone."""
    stack = make(custom_data="[role=SURVEY, gains=control/gains.yaml]", sim=sim)
    node, world = stack.recorder, stack.world
    world.create_publisher(String, "robot_description", LATCHED).publish(String(data="<robot/>"))
    static = world.create_publisher(TFMessage, "/tf_static", LATCHED)
    static.publish(TFMessage(transforms=[TransformStamped(child_frame_id="marlin_v3/imu_link")]))
    beats, beat = [0], world.create_publisher(Int64, "beat", 100)
    clock = world.create_publisher(Clock, "/clock", 10)

    def tick() -> None:
        clock.publish(Clock(clock=world.get_clock().now().to_msg()))
        beats[0] += 1
        beat.publish(Int64(data=beats[0]))

    world.create_timer(0.01, tick)

    def dwell() -> None:
        until = beats[0] + 60
        stack.spin(lambda: beats[0] >= until, "beats")

    def wait_for_recording() -> None:
        stack.spin(lambda: beat.get_subscription_count() == 1, "ros2 bag")
        dwell()

    def turn(killed: bool) -> int:
        """The beat at which the switch turned. It says so again and again."""
        turned = beats[0]
        for _ in range(3):
            stack.switch.publish(Bool(data=killed))
        stack.spin(lambda: node.released != killed, "switch")
        return turned

    wait_for_recording()
    first, runs = node.bag, []
    stack.switch.publish(Bool(data=True))
    dwell()
    assert node.process and node.bag == first, "a kill without a release before it ended a bag"
    for _ in range(2):
        wait_for_recording()
        bag, released = node.bag, turn(killed=False)
        dwell()
        runs.append((bag, released, turn(killed=True)))
        stack.spin(lambda bag=bag: node.bag != bag, "bag after the run")
    wait_for_recording()
    assert "Finished" in node.stop()

    assert not (node.bag / "released").exists(), "the wait after the last run passes for one"
    for bag, released, killed in runs:
        topics = read(bag)
        said = [message.data for message in topics["/marlin_v3/beat"]]
        assert said == list(range(said[0], said[-1] + 1)), "some were lost"
        assert said[0] < released and killed - 1 <= said[-1]
        assert topics["/tf_static"] and topics["/marlin_v3/robot_description"]
        assert (bag / "released").exists()
        metadata = yaml.safe_load((bag / "metadata.yaml").read_text())
        custom = metadata["rosbag2_bagfile_information"]["custom_data"]
        given = {"role": "SURVEY", "gains": "control/gains.yaml", "commit": "v1-5-gabc"}
        assert custom == given


def read(bag: Path) -> dict[str, list]:
    """Its messages by topic."""
    reader = open_bag(bag)
    kinds = {
        "/marlin_v3/beat": Int64,
        "/tf_static": TFMessage,
        "/marlin_v3/robot_description": String,
    }
    found: dict[str, list] = {}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic in kinds:
            found.setdefault(topic, []).append(deserialize_message(data, kinds[topic]))
    return found
