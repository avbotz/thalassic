"""What must not end a run, with the real EKF, processes that really crash and are started again, and the simulator's
sensors: judged by where the simulator has the vehicle. sub_control's own tests have the same faults, and more of them,
to the centimetre; here it is whether the whole stack comes through.

Each test makes its own start, so any can run alone. About two minutes."""

import math
import os
import re
import signal
import time
from collections.abc import Iterator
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

from sub_control_interfaces.msg import Error, MotionSetpoint, PoseReset, ThrusterCommand
from sub_description.domain import own_domain
from sub_description.vehicle import load_vehicle
from sub_sim import score

ROBOT = "marlin_v3"
# A slow computer runs the simulation this many times slower than real time at worst.
WALL_LIMIT = 6.0
DEPTH = 1.4  # [m] deep enough to rise for some seconds without thrust


@pytest.fixture(scope="module")
def log(tmp_path_factory) -> Iterator[Path]:
    """What the stack writes in the headless simulator, without a mission."""
    command = ["ros2", "launch", "sub_sim", "sim_launch.py"]
    command += ["headless:=true", "seed:=3", "groot_port:=0", "foxglove_port:=0"]
    with (
        own_domain() as domain,
        pytest.MonkeyPatch.context() as patch,
        score.launched(command, tmp_path_factory.mktemp("simulation"), domain) as (_, log),
    ):
        patch.setenv("ROS_DOMAIN_ID", str(domain))
        patch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        yield log


class Pilot(Node):
    """Commands sub_control and sees where the vehicle really is, in the frame of the last pose reset."""

    def __init__(self):
        super().__init__(
            "pilot", namespace=ROBOT, parameter_overrides=[Parameter("use_sim_time", value=True)]
        )
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.error: Error | None = None
        self.truth: Odometry | None = None
        self.resets: list[PoseReset] = []
        self.thrust: list[tuple[float, float]] = []  # time, largest command
        self.origin = (np.zeros(2), 0.0)
        self.id = 0
        self.setpoints = self.create_publisher(MotionSetpoint, "motion_setpoint", 10)
        self.kill_switch = self.create_publisher(Bool, "sim/kill_switch", 10)
        self.create_subscription(Error, "control/error", self._on_error, 10)
        self.create_subscription(Odometry, "sim/odometry", self._on_truth, qos_profile_sensor_data)
        self.create_subscription(PoseReset, "control/pose_reset", self._on_reset, latched)
        self.create_subscription(ThrusterCommand, "control/thrusters", self._on_thrusters, 10)

    def _on_error(self, msg: Error):
        self.error = msg

    def _on_truth(self, msg: Odometry):
        self.truth = msg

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

    def place(self) -> np.ndarray:
        """Where the vehicle really is [x, y, z], as odom should have it."""
        xy, z, _ = self._raw()
        origin, turned = self.origin
        return np.array([*(rotation(-turned) @ (xy - origin)), z])

    def yaw(self) -> float:
        return math.remainder(self._raw()[2] - self.origin[1], math.tau)

    def is_at(self, x: float, y: float, z: float, yaw: float, within: float, turned: float) -> bool:
        return np.linalg.norm(self.place() - [x, y, z]) < within and abs(
            math.remainder(self.yaw() - yaw, math.tau)
        ) < math.radians(turned)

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

    def go(self, x: float, y: float, z: float = -DEPTH, yaw: float = 0.0) -> None:
        self.send([MotionSetpoint.POSITION] * 6, [x, y, z, 0.0, 0.0, yaw])

    def let_go(self) -> None:
        self.send([MotionSetpoint.EFFORT] * 6)

    def send(self, mode: list[int], position=(0.0,) * 6) -> None:
        self.id += 1
        msg = MotionSetpoint(mode=mode, position=position, id=self.id)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.setpoints.publish(msg)

    def still(self, seconds: float) -> bool:
        """Whether every thruster was neutral for so long, and still is."""
        self.wait(seconds)
        return not any(command for t, command in self.thrust if t > self.now() - seconds)

    def begin(self) -> None:
        """A new run, holding 0, 0, -DEPTH, however the last test left the vehicle."""
        assert self.wait(60.0, lambda: self.truth and self.resets), "it never armed"
        mend_sensors(self)
        self.kill_switch.publish(Bool(data=True))
        self.wait(0.5)
        before = len(self.resets)
        self.kill_switch.publish(Bool(data=False))
        assert self.wait(15.0, lambda: len(self.resets) > before), "it did not arm"
        assert self.resets[-1].new_run
        self.go(0.0, 0.0)
        assert self.wait(30.0, lambda: self.is_at(0.0, 0.0, -DEPTH, 0.0, within=0.15, turned=4.0))
        self.wait(1.5)

    def reset_after(self, strike) -> PoseReset:
        """What sub_control says of its frame once it has the vehicle again."""
        before = len(self.resets)
        strike()
        assert self.wait(20.0, lambda: len(self.resets) > before), "nobody took over"
        assert not self.resets[-1].new_run
        return self.resets[-1]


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


@pytest.fixture(scope="module")
def ros(log):
    rclpy.init()
    pilot = Pilot()
    yield pilot
    pilot.destroy_node()
    rclpy.shutdown()


@pytest.fixture
def pilot(ros, log) -> Pilot:
    before = len(log.read_text())
    ros.begin()
    yield ros
    print(log.read_text()[before:])  # which pytest shows of a test that failed


@pytest.mark.parametrize("process", ["ekf_node", "sub_control"])
def test_a_process_that_crashes_in_a_turn_does_not_end_the_run(pilot, process):
    pilot.go(0.5, 0.0, yaw=2.0)
    pilot.wait(2.0)
    reset = pilot.reset_after(lambda: crash(process))
    if process == "sub_control":  # nothing has moved, but its targets are gone
        assert (reset.x, reset.y, reset.yaw) == (0.0, 0.0, 0.0)
    assert pilot.wait(3.0, lambda: pilot.error.command_id == 0), "a target survived"
    # is_at() counts from the origin that it announced: here is there only if that is about right. How far the vehicle
    # got to meanwhile depends on how long this computer takes to start a process.
    pilot.go(0.0, 0.0)
    assert pilot.wait(30.0, lambda: pilot.is_at(0.0, 0.0, -DEPTH, 0.0, within=0.8, turned=20.0)), (
        f"really at {pilot.place()}, {math.degrees(pilot.yaw()):.0f} deg"
    )


def test_nothing_starts_what_was_let_go(pilot):
    pilot.let_go()
    assert pilot.wait(3.0, lambda: pilot.error.command_id == pilot.id)
    for process in ("ekf_node", "sub_control"):
        pilot.reset_after(lambda process=process: crash(process))
        assert pilot.still(4.0), f"the thrusters started by themselves after {process} crashed"
    pilot.go(0.0, 0.0)
    assert not pilot.still(2.0), "it obeys no command any more"


def test_a_gap_in_the_imus_data_is_no_new_frame(pilot):
    resets = len(pilot.resets)
    pilot.go(0.0, 0.0, yaw=2.0)
    pilot.wait(1.0)
    unload(pilot, "sim_imu_remapper")
    pilot.wait(0.3)
    mend_sensors(pilot)
    pilot.go(0.0, 0.0)
    assert pilot.wait(30.0, lambda: pilot.is_at(0.0, 0.0, -DEPTH, 0.0, within=0.4, turned=12.0)), (
        f"really at {pilot.place()}, {math.degrees(pilot.yaw()):.0f} deg"
    )
    assert len(pilot.resets) == resets, "it took the gap for a new frame"


def test_either_of_depth_and_dvl_will_do(pilot):
    # Without the depth sensor the DVL's vertical velocity carries z on.
    unload(pilot, "sim_pressure_to_depth")
    pilot.wait(8.0)
    assert pilot.error.z_measured and abs(pilot.place()[2] + DEPTH) < 0.3
    mend_sensors(pilot)
    # Without the DVL it goes on by what the thrusters were asked for.
    pilot.go(2.5, 0.0)
    pilot.wait(2.0)
    unload(pilot, "sim_dvl_remapper")
    assert pilot.wait(5.0, lambda: not pilot.error.xy_measured)
    assert pilot.wait(20.0, lambda: pilot.place()[0] > 1.5), f"only at {pilot.place()}"
    pilot.wait(5.0)
    assert np.linalg.norm(pilot.place() - [2.5, 0.0, -DEPTH]) < 1.0, f"at {pilot.place()}"


def test_without_depth_and_dvl_it_floats_up_and_without_the_imu_it_stops(pilot):
    unload(pilot, "sim_dvl_remapper")
    unload(pilot, "sim_pressure_to_depth")
    assert pilot.wait(20.0, lambda: not pilot.error.z_measured), "it still trusts its depth"
    assert pilot.wait(20.0, lambda: pilot.place()[2] > -DEPTH + 0.4), "it does not float up"
    unload(pilot, "sim_imu_remapper")
    assert pilot.wait(10.0, lambda: pilot.still(1.0)), "it pushes without knowing which way is up"


CONTAINER = f"/{ROBOT}/sim_sensors_container/_container"


def running(node: Node) -> dict[str, int]:
    """The components in the sensors' container, and their ids."""
    listing = call(node, ListNodes, f"{CONTAINER}/list_nodes", ListNodes.Request())
    return dict(zip(listing.full_node_names, listing.unique_ids, strict=True))


def unload(node: Node, name: str) -> None:
    request = UnloadNode.Request(unique_id=running(node)[f"/{ROBOT}/{name}"])
    result = call(node, UnloadNode, f"{CONTAINER}/unload_node", request)
    assert result.success, result.error_message


def mend_sensors(node: Node) -> None:
    """Loads those that a test has taken away, as the launch file does."""
    vehicle = load_vehicle(ROBOT)
    sensors = {
        "SimIMURemapper": {"imu_link": vehicle.devices["imu"].frame},
        "SimDVLRemapper": {"dvl_link": vehicle.devices["dvl"].frame},
        "SimPressureToDepth": {
            "frame_id": vehicle.frame("odom"),
            "child_frame_id": vehicle.frame("base_link"),
            "sensor_position": list(vehicle.depth_position),
            "z_variance": vehicle.depth.z_variance,
        },
    }
    names = ("sim_imu_remapper", "sim_dvl_remapper", "sim_pressure_to_depth")
    there = running(node)
    for name, (plugin, parameters) in zip(names, sensors.items(), strict=True):
        if f"/{ROBOT}/{name}" in there:
            continue
        request = LoadNode.Request(
            package_name="sub_sim_sensors",
            plugin_name=f"sub_sim_sensors::{plugin}",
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
