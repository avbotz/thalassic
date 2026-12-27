"""identify_model, with a hull whose model is known in place of sub_control and the vehicle."""

import importlib.machinery
import importlib.util
import re
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.time import Time
from rosgraph_msgs.msg import Clock

from sub_control_interfaces.msg import ControllerStatus, MotionSetpoint

SCRIPT = str(Path(__file__).parents[1] / "scripts" / "identify_model")
DT = 0.04  # [s] of the pool's time
# x, y, z, roll, pitch, yaw
MASS = np.array([82.0, 95.0, 140.0, 7.0, 9.0, 8.0])  # [kg, kg m^2]
LINEAR = np.array([25.0, 32.0, 70.0, 5.0, 6.0, 4.0])
QUADRATIC = np.array([120.0, 150.0, 90.0, 0.0, 0.0, 6.0])
NET_BUOYANCY = 12.0  # [N]
RIGHTING = 30.0  # [N m] per radian
LAG = 0.15  # [s] between a command and its thrust, as the script takes it to be


class Pool:
    """Each axis on its own. An axis that is not in EFFORT is brought back to where it should be."""

    def __init__(self):
        self.asked: list[MotionSetpoint] = []
        self.thrusts: list[np.ndarray] = []
        self.time = 100.0
        self.position, self.velocity = np.array([0.0, 0.0, -1.5, 0.0, 0.0, 0.0]), np.zeros(6)
        self.node = rclpy.create_node("pool")
        self.clock = self.node.create_publisher(Clock, "/clock", 10)
        self.status = self.node.create_publisher(ControllerStatus, "control/status", 50)
        self.odometry = self.node.create_publisher(Odometry, "odometry/filtered", 50)
        self.node.create_subscription(MotionSetpoint, "motion_setpoint", self.asked.append, 10)

    def step(self, **state):
        effort = np.zeros(6)
        pushed = np.zeros(6, dtype=bool)
        if self.asked:
            pushed = np.array(self.asked[-1].mode) == MotionSetpoint.EFFORT
            effort = np.array(self.asked[-1].effort)
        weight = np.array([0, 0, NET_BUOYANCY, 0, 0, 0]) - RIGHTING * np.sin(
            self.position * [0, 0, 0, 1, 1, 0]
        )
        home = np.array([0, 0, -1.5, 0, 0, 0])
        hold = MASS * (0.6 * (home - self.position) - 1.5 * self.velocity) - weight
        self.thrusts.append(np.where(pushed, effort, hold))
        thrust = self.thrusts[max(0, len(self.thrusts) - 1 - round(LAG / DT))]
        drag = LINEAR * self.velocity + QUADRATIC * np.abs(self.velocity) * self.velocity
        self.velocity += DT * (thrust + weight - drag) / MASS
        self.position += DT * self.velocity
        self.time += DT

        stamp = Time(nanoseconds=round(self.time * 1e9)).to_msg()
        odometry = Odometry()
        odometry.header.stamp = stamp
        at, turned = odometry.pose.pose.position, odometry.pose.pose.orientation
        at.x, at.y, at.z = self.position[:3]
        # Turned about one axis at a time, by little
        turned.x, turned.y, turned.z = np.sin(self.position[3:] / 2)
        turned.w = float(np.sqrt(1 - np.sum(np.sin(self.position[3:] / 2) ** 2)))
        twist = odometry.twist.twist
        twist.linear.x, twist.linear.y, twist.linear.z = self.velocity[:3]
        twist.angular.x, twist.angular.y, twist.angular.z = self.velocity[3:]
        self.odometry.publish(odometry)
        status = ControllerStatus(**state)
        status.header.stamp = stamp
        status.wrench_achieved = self.thrusts[-1]
        self.status.publish(status)
        self.clock.publish(Clock(clock=stamp))


@pytest.fixture
def script():
    loader = importlib.machinery.SourceFileLoader("identify_model", SCRIPT)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    rclpy.init()
    yield module
    rclpy.shutdown()


@pytest.fixture
def flying(script):
    """Runs identify_model in the pool: a function that lets time pass until something is so."""
    pool = Pool()
    identifier = script.Identifier()
    identifier.set_parameters(
        [Parameter("use_sim_time", value=True), Parameter("settle", value=4.0)]
    )
    executor = SingleThreadedExecutor()
    executor.add_node(identifier)
    executor.add_node(pool.node)
    ended = []

    def run():
        try:
            identifier.run()
            ended.append("done")
        except script.Stopped:
            ended.append("stopped")

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    def until(done, limit: float = 30.0, **state) -> bool:
        end = time.monotonic() + limit
        while not done() and time.monotonic() < end:
            pool.step(**state)
            for _ in range(6):
                executor.spin_once(timeout_sec=0)
        return done()

    pool.until, pool.ended, pool.identifier = until, ended, identifier
    return pool


def test_finds_the_model_of_the_hull_it_is_given(flying, capsys):
    assert flying.until(lambda: flying.ended, armed=True, limit=60.0) and flying.ended == ["done"]
    printed = capsys.readouterr().out
    found = {
        name: [float(value) for value in values.split(",")]
        for name, values in re.findall(r"^\s+(\w+): \[?([-\d., ]+)\]?$", printed, re.MULTILINE)
    }
    np.testing.assert_allclose(found["mass"] + found["inertia"], MASS, rtol=0.05)
    np.testing.assert_allclose(found["net_buoyancy"], NET_BUOYANCY, atol=0.5)
    # What it pushes the hull up to, by the drag that it found and by the real one
    for axis, speed in enumerate([0.5, 0.4, 0.15, 0.2, 0.2, 0.8]):
        by_model = found["linear"][axis] * speed + found["quadratic"][axis] * speed**2
        assert by_model == pytest.approx(LINEAR[axis] * speed + QUADRATIC[axis] * speed**2, rel=0.2)
    moment = re.search(r"buoyancy x \(CB - CG\).*\[.*, ([\d.]+)\]", printed)
    assert float(moment[1]) == pytest.approx(RIGHTING, rel=0.05)


@pytest.mark.parametrize(
    "stopped", [{"killed": True}, {"armed": True, "let_go": True}], ids=["killed", "let go"]
)
def test_what_was_stopped_is_not_started_again(flying, stopped):
    # Let go until its first command, which is what sub_control says since the release
    assert flying.until(lambda: flying.asked, armed=True, let_go=True), "it never set out"
    assert not flying.until(lambda: flying.ended, limit=0.3, armed=True)
    assert flying.until(lambda: flying.ended, **stopped) and flying.ended == ["stopped"]
    flying.asked.clear()
    assert not flying.until(lambda: flying.asked, limit=0.3, armed=True)
