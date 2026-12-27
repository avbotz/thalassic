"""preflight, against a pretend stack and a pretend Jetson."""

import math
import shutil
import threading
from types import SimpleNamespace

import pytest
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSDurabilityPolicy, QoSProfile

from sub_bringup import preflight
from sub_mission_interfaces.msg import MissionStatus

OK, WARN, ERROR = DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR
STALE = DiagnosticStatus.STALE
BOARD = "/Vehicle/Drivers/sub_low: board"
WELL = {
    "/Vehicle": (ERROR, "Error"),  # A group: what is wrong in it is said by its items
    BOARD: (OK, "killed"),
    "/Vehicle/Control/sub_control: arming": (OK, "killed"),
}


class Stack:
    """Its diagnostics, its next run, and how many of each of its nodes there are."""

    def __init__(self):
        self.diagnostics = dict(WELL)
        self.run = MissionStatus(mission="competition", role="SEARCH", start_heading=math.pi)
        self.count = 1

    def __enter__(self) -> "Stack":
        self.context = rclpy.Context()
        rclpy.init(context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        for _ in range(self.count):
            self.executor.add_node(rclpy.create_node("sub_control", context=self.context))
        node = rclpy.create_node("aggregator", namespace="marlin_v3", context=self.context)
        self.executor.add_node(node)
        if self.run:
            node.create_publisher(MissionStatus, "mission/status", latched).publish(self.run)
        if self.diagnostics:
            publisher = node.create_publisher(DiagnosticArray, "/diagnostics_agg", 1)
            items = [
                DiagnosticStatus(name=name, level=level, message=message)
                for name, (level, message) in self.diagnostics.items()
            ]
            node.create_timer(0.1, lambda: publisher.publish(DiagnosticArray(status=items)))
        self.thread = threading.Thread(target=self.executor.spin)
        self.thread.start()
        return self

    def __exit__(self, *_) -> None:
        self.executor.shutdown()
        self.thread.join()
        self.context.shutdown()


@pytest.fixture
def stack(own_domain) -> Stack:
    return Stack()


@pytest.fixture
def jetson(tmp_path, monkeypatch) -> dict[str, str]:
    """Its files by path, for a test to change before check() writes them."""
    files = {
        "var/lib/nvpmodel/status": "pmode:0000 fmode:quiet",
        "sys/class/thermal/thermal_zone0/type": "cpu-thermal\n",
        "sys/class/thermal/thermal_zone8/type": "tj-thermal\n",
        "sys/class/thermal/thermal_zone8/temp": "51250\n",
    }
    monkeypatch.setattr(preflight, "ROOT", tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=60e9))
    return files


@pytest.fixture
def check(stack, jetson, tmp_path, monkeypatch, capsys):
    """Its exit status, and what it prints."""

    def check() -> tuple[int, str]:
        for name, text in jetson.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)
        monkeypatch.setattr("sys.argv", ["preflight"])
        monkeypatch.setattr(preflight, "DISCOVERY", 0.5)
        monkeypatch.setattr(preflight, "TIMEOUT", 1.0)
        with stack:
            return preflight.main(), capsys.readouterr().out

    return check


def test_a_vehicle_that_is_well_passes(check):
    status, printed = check()
    assert status == 0 and "PREFLIGHT PASSED: 0 of 7 failed" in printed
    assert "ok   Drivers/sub_low: board: killed\n" in printed
    assert "competition as SEARCH, the gate at 180 deg to the left" in printed
    assert "->" not in printed


def test_what_the_nodes_report_comes_with_what_to_do_and_the_worst_last(stack, check):
    stack.diagnostics |= {
        BOARD: (ERROR, "not connected"),
        "/Vehicle/Vision/sub_vision: front_camera": (WARN, "not calibrated"),
        "/Vehicle/Vision/sub_vision: down_camera": (STALE, "looking"),
    }
    status, printed = check()
    assert status == 1
    assert printed.splitlines()[-6:] == [
        "WARN Vision/sub_vision: front_camera: not calibrated",
        "FAIL Drivers/sub_low: board: not connected",
        "     -> is the thruster board on? ls -l /dev/maritime",
        "FAIL Vision/sub_vision: down_camera: silent: its node died, or has not started",
        "     -> pixi run -e jetson logs",
        "PREFLIGHT FAILED: 2 of 9 failed",
    ]


@pytest.mark.parametrize(
    "run, status, message",
    [
        (None, 1, "FAIL next run: sub_mission_restart is silent\n     -> pixi run -e jetson logs"),
        (MissionStatus(), 1, "FAIL next run: none: a release does nothing\n     -> ros2 param set"),
        (
            MissionStatus(mission="gate", role="SURVEY", start_heading=math.nan),
            0,
            "WARN next run: gate as SURVEY, start_heading is not known",
        ),
    ],
)
def test_the_next_run(stack, check, run, status, message):
    stack.run = run
    exit_status, printed = check()
    assert exit_status == status and message in printed


def test_a_second_stack_is_seen(stack, check):
    stack.count = 2
    status, printed = check()
    assert status == 1 and "FAIL nodes: a second stack runs: two of /sub_control" in printed


def test_without_a_stack_the_computer_is_still_checked(stack, check):
    stack.diagnostics, stack.run = {}, None
    status, printed = check()
    assert status == 1 and "FAIL stack: nothing on /diagnostics_agg" in printed
    assert "ok   temperature: 51 C" in printed


@pytest.mark.parametrize(
    "file, text, status, message",
    [
        ("sys/class/thermal/thermal_zone8/temp", "92000", 1, "FAIL temperature: 92 C"),
        (
            "var/lib/nvpmodel/status",
            "pmode:0002 fmode:cool",
            0,
            "WARN power mode: pmode:0002: sudo systemctl restart",
        ),
    ],
)
def test_the_jetson(jetson, check, file, text, status, message):
    jetson[file] = text
    exit_status, printed = check()
    assert exit_status == status and message in printed


def test_a_full_disk(check, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=9e9))
    status, printed = check()
    assert status == 1 and "FAIL disk: 9 GB free" in printed
