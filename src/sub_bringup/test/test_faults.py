"""What must not end a run, in the headless simulator: a lost DVL or depth sensor, a gap in the IMU's data, a crashed
EKF and a crashed sub_control. And what must: a kill, and losing what no other sensor makes up for. Nor may any of it
start a vehicle that was let go. Judged by the simulator's ground truth. Takes three minutes of simulation."""

import math
import os
import re
import signal
import time
import unittest
from pathlib import Path

import numpy as np
import pytest
import rclpy
from composition_interfaces.srv import ListNodes, LoadNode, UnloadNode
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from sub_control_interfaces.msg import Error, MotionSetpoint, PoseReset, ThrusterCommand
from sub_description.vehicle import load_vehicle

ROBOT = "marlin_v3"
WALL_LIMIT = (
    6.0  # a slow computer runs the simulation this many times slower than real time at worst
)


class Pilot(Node):
    """Commands sub_control and sees where the vehicle really is, in the frame of the last pose reset."""

    def __init__(self):
        super().__init__(
            "pilot", namespace=ROBOT, parameter_overrides=[Parameter("use_sim_time", value=True)]
        )
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.error: Error | None = None
        self.truth: Odometry | None = None
        self.estimate: Odometry | None = None
        self.resets: list[PoseReset] = []
        self.thrust: list[tuple[float, float]] = []  # time, largest command
        self.origin = (np.zeros(2), 0.0)
        self.id = 0
        self.setpoints = self.create_publisher(MotionSetpoint, "motion_setpoint", 10)
        self.kill_switch = self.create_publisher(Bool, "sim/kill_switch", 10)
        self.create_subscription(Error, "control/error", self._on_error, 10)
        self.create_subscription(Odometry, "sim/odometry", self._on_truth, qos_profile_sensor_data)
        self.create_subscription(Odometry, "odometry/filtered", self._on_estimate, 10)
        self.create_subscription(PoseReset, "control/pose_reset", self._on_reset, latched)
        self.create_subscription(ThrusterCommand, "control/thrusters", self._on_thrusters, 10)

    def _on_error(self, msg: Error):
        self.error = msg

    def _on_truth(self, msg: Odometry):
        self.truth = msg

    def _on_estimate(self, msg: Odometry):
        self.estimate = msg

    def _on_thrusters(self, msg: ThrusterCommand):
        self.thrust.append((self.now(), max(map(abs, msg.command))))

    def _on_reset(self, msg: PoseReset):
        self.resets.append(msg)
        if msg.new_run:
            xy, _, yaw = self._raw()
            self.origin = (xy, yaw)
            return
        # The new origin as sub_control says it lies in the old frame: a wrong one shows in every pose() after it.
        xy, yaw = self.origin
        self.origin = (xy + rotation(yaw) @ np.array([msg.x, msg.y]), yaw + msg.yaw)

    def _raw(self) -> tuple[np.ndarray, float, float]:
        """x, y north and west, height, and yaw of the nose, from base_link_ned in the simulator's NED."""
        p, q = self.truth.pose.pose.position, self.truth.pose.pose.orientation
        # base_link_ned's nose is its -y axis.
        north, east = -2 * (q.x * q.y - q.w * q.z), -(1 - 2 * (q.x**2 + q.z**2))
        return np.array([p.x, -p.y]), -p.z, math.atan2(-east, north)

    def pose(self) -> tuple[np.ndarray, float]:
        """Where the vehicle really is [x, y, z] and its yaw, as odom should have it."""
        xy, z, yaw = self._raw()
        origin, turned = self.origin
        x, y = rotation(-turned) @ (xy - origin)
        return np.array([x, y, z]), math.remainder(yaw - turned, math.tau)

    def drift(self) -> np.ndarray:
        """How far the vehicle is from where it believes to be [m]. What each fault left behind adds up."""
        p = self.estimate.pose.pose.position
        return self.pose()[0] - [p.x, p.y, p.z]

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def wait(self, seconds: float, until=None) -> bool:
        """For so much simulated time, or until `until`; whether that came."""
        start, deadline = self.now(), time.monotonic() + 30.0 + WALL_LIMIT * seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if until and until():
                return True
            if self.now() - start >= seconds:
                break
        return until is None

    def go(self, **axes: float) -> None:
        """POSITION on the axes named; x and y go together."""
        msg = self._setpoint()
        for i, axis in enumerate(("x", "y", "z", "roll", "pitch", "yaw")):
            if axis in axes:
                msg.mode[i] = MotionSetpoint.POSITION
                msg.position[i] = axes[axis]
        self.setpoints.publish(msg)

    def stop(self) -> None:
        """As a mission ends."""
        msg = self._setpoint()
        msg.mode = [MotionSetpoint.HOLD] * 6
        msg.mode[3] = msg.mode[4] = MotionSetpoint.POSITION  # level
        self.setpoints.publish(msg)

    def let_go(self) -> None:
        """As a mission that ended at the surface."""
        msg = self._setpoint()
        msg.mode = [MotionSetpoint.EFFORT] * 6
        self.setpoints.publish(msg)

    def _setpoint(self) -> MotionSetpoint:
        msg = MotionSetpoint()
        msg.header.stamp = self.get_clock().now().to_msg()
        self.id += 1
        msg.id = self.id
        return msg

    def still(self, seconds: float) -> bool:
        """Whether every thruster was neutral for so long, and still is."""
        self.wait(seconds)
        return not any(command for t, command in self.thrust if t > self.now() - seconds)

    def kill(self, killed: bool) -> None:
        self.kill_switch.publish(Bool(data=killed))


def rotation(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def crash(executable: str) -> None:
    """SIGKILL to the one process of this test's stack that runs `executable`."""
    domain = f"ROS_DOMAIN_ID={os.environ['ROS_DOMAIN_ID']}".encode()
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                name = f.read().split(b"\0")[0].decode()
            with open(f"/proc/{pid}/environ", "rb") as f:
                ours = domain in f.read().split(b"\0")
        except OSError:
            continue
        if ours and name.endswith(f"/{executable}"):
            found.append(int(pid))
    assert len(found) == 1, f"{executable}: {found}"
    # Its shared memory stays behind: that of which it has the lock open. The others keep what they
    # have mapped.
    files = [str(file.resolve()) for file in Path(f"/proc/{found[0]}/fd").iterdir()]
    os.kill(found[0], signal.SIGKILL)
    for lock in files:
        if re.search(r"/fastrtps_[0-9a-f]{16}_el$", lock):
            for file in (lock, lock.removesuffix("_el")):
                Path(file).unlink(missing_ok=True)


@pytest.fixture
def heard(simulation, request):
    """What the stack said during a test, for one that fails."""
    request.cls.simulation = simulation
    before = len(simulation.said())
    yield
    print(simulation.said()[before:])


@pytest.mark.usefixtures("heard")
class TestFaults(unittest.TestCase):
    """One run, so in order: each fault leaves the vehicle flying for the next."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.pilot = Pilot()

    @classmethod
    def tearDownClass(cls):
        cls.pilot.destroy_node()
        rclpy.shutdown()

    def assert_at(self, x: float, y: float, z: float, within: float):
        position, _ = self.pilot.pose()
        self.assertLess(np.linalg.norm(position - [x, y, z]), within, f"really at {position}")

    def test_1_neutral_until_commanded(self):
        pilot = self.pilot
        self.assertTrue(pilot.wait(60.0, lambda: pilot.resets), "never armed")
        self.assertTrue(pilot.resets[0].new_run)
        self.assertTrue(pilot.still(3.0))
        pilot.go(z=-1.0)
        pilot.wait(10.0)
        self.assert_at(0.0, 0.0, -1.0, within=0.15)

    def test_2_a_kill_ends_the_run(self):
        pilot = self.pilot
        pilot.go(x=2.0, y=0.0)
        pilot.wait(3.0)
        resets = len(pilot.resets)
        pilot.kill(True)
        pilot.wait(0.5)
        pilot.kill(False)
        # A mission that has not heard of it yet carries on, and then stops.
        pilot.go(x=2.0, y=0.0)
        self.assertTrue(pilot.wait(5.0, lambda: len(pilot.resets) > resets), "it did not arm")
        self.assertTrue(pilot.resets[-1].new_run)
        pilot.stop()
        self.assertTrue(pilot.still(3.0), "the thrusters started by themselves")
        pilot.go(x=0.0, y=0.0, z=-1.0, yaw=0.0)
        pilot.wait(10.0)
        self.assert_at(0.0, 0.0, -1.0, within=0.2)

    def test_3_ekf_crash_in_a_turn(self):
        pilot = self.pilot
        pilot.go(x=0.5, y=0.0, yaw=2.0)
        pilot.wait(2.0)
        resets = len(pilot.resets)
        crash("ekf_node")
        self.assertTrue(pilot.wait(10.0, lambda: len(pilot.resets) > resets), "nobody noticed")
        self.assertFalse(pilot.resets[-1].new_run)
        self.assertLess(pilot.pose()[0][2], -0.5, "it nearly surfaced")
        # They come on different topics.
        self.assertTrue(pilot.wait(2.0, lambda: pilot.error.command_id == 0), "a target survived")
        # pose() counts from the origin it announced: here is there only if that is right.
        pilot.go(x=0.0, y=0.0, z=-1.0, yaw=0.0)
        pilot.wait(8.0)
        self.assert_at(0.0, 0.0, -1.0, within=0.5)
        self.assertLess(abs(pilot.pose()[1]), math.radians(8.0), "the new frame's heading is off")

    def test_4_sub_control_crash(self):
        pilot = self.pilot
        (x, y, _), _ = pilot.pose()
        resets = len(pilot.resets)
        crash("sub_control")
        self.assertTrue(pilot.wait(12.0, lambda: len(pilot.resets) > resets), "it did not arm")
        # Nothing has moved, but its targets are gone.
        reset = pilot.resets[-1]
        self.assertEqual((reset.new_run, reset.x, reset.y, reset.yaw), (False, 0.0, 0.0, 0.0))
        self.assertGreater(reset.count, pilot.resets[-2].count)
        pilot.wait(4.0)
        self.assert_at(x, y, -1.0, within=0.8)
        pilot.go(z=-1.0)
        pilot.wait(6.0)
        self.assertEqual(pilot.error.command_id, pilot.id)

    def test_5_imu_gap_in_a_turn(self):
        pilot = self.pilot
        pilot.go(x=0.0, y=0.0, z=-1.0, yaw=0.0)
        pilot.wait(8.0)
        resets, before = len(pilot.resets), pilot.drift()
        pilot.go(yaw=2.0)
        pilot.wait(1.0)
        unload(pilot, "sim_imu_remapper")
        load(
            pilot,
            "sim_imu_remapper",
            "SimIMURemapper",
            imu_link=load_vehicle(ROBOT).devices["imu"].frame,
        )
        pilot.wait(1.0)
        pilot.go(yaw=0.0)
        pilot.wait(10.0)
        self.assertEqual(len(pilot.resets), resets, "it took the gap for a new frame")
        gained = pilot.drift() - before
        self.assertLess(np.linalg.norm(gained), 0.15, f"{gained} further off than before")
        self.assertLess(abs(pilot.pose()[1]), math.radians(5.0))

    def test_6_lost_depth_and_lost_dvl(self):
        pilot = self.pilot
        pilot.go(x=0.0, y=0.0, z=-1.0)
        pilot.wait(12.0)
        # Without the depth sensor the DVL's vertical velocity carries z on.
        unload(pilot, "sim_pressure_to_depth")
        self.simulation.wait_for("no depth for 2 s: z goes on by the DVL alone", timeout=20)
        pilot.wait(4.0)
        self.assertLess(abs(pilot.pose()[0][2] + 1.0), 0.2)
        vehicle = load_vehicle(ROBOT)
        load(
            pilot,
            "sim_pressure_to_depth",
            "SimPressureToDepth",
            frame_id=vehicle.frame("odom"),
            child_frame_id=vehicle.frame("base_link"),
            sensor_position=list(vehicle.depth_position),
            z_variance=vehicle.depth.z_variance,
        )
        pilot.wait(2.0)
        start = pilot.pose()[0]
        pilot.go(x=3.0, y=0.0)
        pilot.wait(2.0)
        unload(pilot, "sim_dvl_remapper")
        pilot.wait(14.0)
        self.assertFalse(pilot.error.xy_measured)
        moved = pilot.pose()[0] - start
        self.assertLess(np.linalg.norm(moved - [3.0, 0.0, 0.0]), 1.0, f"moved {moved}")

    def test_7_nothing_starts_what_was_let_go(self):
        pilot = self.pilot
        pilot.let_go()
        self.assertTrue(pilot.wait(3.0, lambda: pilot.error.command_id == pilot.id))
        faults = {
            "the EKF crashed": lambda: crash("ekf_node"),
            "sub_control crashed": lambda: crash("sub_control"),
            "reset_pose": lambda: call(
                pilot, Trigger, f"/{ROBOT}/sub_control/reset_pose", Trigger.Request()
            ),
        }
        for name, strike in faults.items():
            with self.subTest(name):
                resets = len(pilot.resets)
                strike()
                self.assertTrue(pilot.wait(12.0, lambda: len(pilot.resets) > resets))  # noqa: B023
                self.assertTrue(pilot.still(5.0), "the thrusters started by themselves")
        pilot.go(z=-1.0)
        self.assertFalse(pilot.still(3.0), "it obeys no command any more")

    def test_8_without_depth_and_dvl_it_floats_up_and_without_imu_it_stops(self):
        pilot = self.pilot
        pilot.wait(5.0)
        before = pilot.pose()[0][2]
        unload(pilot, "sim_pressure_to_depth")
        self.simulation.wait_for(r"\(no depth\?\): z feedback off, floating up", timeout=20)
        pilot.wait(3.0)
        self.assertGreater(pilot.pose()[0][2], before + 0.1)
        unload(pilot, "sim_imu_remapper")
        self.simulation.wait_for("no IMU for 1.00 s: thrusters off", timeout=20)
        self.assertTrue(pilot.still(1.0))


CONTAINER = f"/{ROBOT}/sim_sensors_container/_container"


def unload(node: Node, name: str) -> None:
    listing = call(node, ListNodes, f"{CONTAINER}/list_nodes", ListNodes.Request())
    ids = dict(zip(listing.full_node_names, listing.unique_ids, strict=True))
    request = UnloadNode.Request(unique_id=ids[f"/{ROBOT}/{name}"])
    result = call(node, UnloadNode, f"{CONTAINER}/unload_node", request)
    assert result.success, result.error_message


def load(node: Node, name: str, plugin: str, **parameters) -> None:
    request = LoadNode.Request(
        package_name="sub_sim_sensors",
        plugin_name=plugin,
        node_name=name,
        node_namespace=f"/{ROBOT}",
        parameters=[Parameter(k, value=v).to_parameter_msg() for k, v in parameters.items()],
    )
    result = call(node, LoadNode, f"{CONTAINER}/load_node", request)
    assert result.success, result.error_message


def call(node: Node, service_type, name: str, request, timeout: float = 30.0):
    client = node.create_client(service_type, name)
    assert client.wait_for_service(timeout_sec=timeout), f"{name} not available"
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    assert future.done(), f"{name} did not answer"
    return future.result()
