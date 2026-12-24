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


def test_a_release_after_a_kill_starts_nothing(script):
    identifier = script.Identifier()
    vehicle = rclpy.create_node("vehicle")
    status = vehicle.create_publisher(ControllerStatus, "control/status", 10)
    odometry = vehicle.create_publisher(Odometry, "odometry/filtered", 10)
    asked: list[MotionSetpoint] = []
    vehicle.create_subscription(MotionSetpoint, "motion_setpoint", asked.append, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(identifier)
    executor.add_node(vehicle)

    def until(done, killed: bool, limit: float = 10.0) -> bool:
        end = time.monotonic() + limit
        while not done() and time.monotonic() < end:
            status.publish(ControllerStatus(killed=killed, armed=not killed))
            odometry.publish(Odometry())
            for _ in range(10):
                executor.spin_once(timeout_sec=0.002)
        return done()

    ended = []

    def run():
        try:
            identifier.run()
        except script.Killed:
            ended.append(True)

    running = threading.Thread(target=run, daemon=True)
    running.start()
    assert until(lambda: asked, killed=False), "it never set out"
    assert until(lambda: ended, killed=True), "it goes on"
    asked.clear()
    assert not until(lambda: asked, killed=False, limit=1.0)
    with pytest.raises(script.Killed):
        identifier.hold(1.0)
