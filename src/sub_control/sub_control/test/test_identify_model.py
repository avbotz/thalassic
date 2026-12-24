"""identify_model, with a sub_control that only says how things are."""

import importlib.machinery
import importlib.util
import threading
import time
from pathlib import Path

import pytest
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor

from sub_control_interfaces.msg import ControllerStatus, MotionSetpoint

SCRIPT = str(Path(__file__).parents[1] / "scripts" / "identify_model")


@pytest.fixture
def script():
    loader = importlib.machinery.SourceFileLoader("identify_model", SCRIPT)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    rclpy.init()
    yield module
    rclpy.shutdown()


@pytest.mark.parametrize(
    "stopped", [{"killed": True}, {"armed": True, "let_go": True}], ids=["killed", "let go"]
)
def test_what_was_stopped_is_not_started_again(script, stopped):
    identifier = script.Identifier()
    vehicle = rclpy.create_node("vehicle")
    status = vehicle.create_publisher(ControllerStatus, "control/status", 10)
    odometry = vehicle.create_publisher(Odometry, "odometry/filtered", 10)
    asked: list[MotionSetpoint] = []
    vehicle.create_subscription(MotionSetpoint, "motion_setpoint", asked.append, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(identifier)
    executor.add_node(vehicle)

    def until(done, limit: float = 10.0, **is_so) -> bool:
        end = time.monotonic() + limit
        while not done() and time.monotonic() < end:
            status.publish(ControllerStatus(**is_so))
            odometry.publish(Odometry())
            for _ in range(10):
                executor.spin_once(timeout_sec=0.002)
        return done()

    ended = []

    def run():
        try:
            identifier.run()
        except script.Stopped:
            ended.append(True)

    running = threading.Thread(target=run, daemon=True)
    # Let go until its first command, which is what it says since the release
    running.start()
    assert until(lambda: asked, armed=True, let_go=True), "it never set out"
    assert not until(lambda: ended, limit=0.5, armed=True)
    assert until(lambda: ended, **stopped), "it goes on"
    asked.clear()
    assert not until(lambda: asked, limit=1.0, armed=True)
    with pytest.raises(script.Stopped):
        identifier.hold(1.0)
