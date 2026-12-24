"""The two nodes, in this process, fed by the simulator."""

import signal
import time

import numpy as np
import pytest
import rclpy
import tf_transformations as tft
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper
from geometry_msgs.msg import TransformStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import Range
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from sub_acoustics import ros
from sub_acoustics.ping_detector import PingDetector
from sub_acoustics.pinger_locator import SETTLE, PingerLocator
from sub_acoustics.simulate import SQUARE, Bearings, Hydrophones, Pinger
from sub_acoustics_interfaces.msg import HydrophoneBlock, Ping
from sub_control_interfaces.msg import PoseReset
from sub_description.domain import own_domain
from sub_description.game import load_game
from sub_vision_interfaces.msg import Prop, PropArray

# odom of these tests, x ahead, y left, z up, in the pool's frame
ODOM = np.diag([1.0, -1.0, -1.0])
GAME = load_game()
TASKS = {"torpedo_board": (6.0, 3.0), "octagon": (6.0, -4.0)}  # x, y in odom
LISTENING = {
    "frequency": 35000.0,
    "period": 1.0,
    "positions": np.ravel(SQUARE).tolist(),
}


class Bench(Node):
    """The rest of the vehicle: publishes what the nodes need and keeps what they say."""

    def __init__(self, node_types):
        super().__init__("bench")
        self.pings, self.samples, self.props = [], [], []
        self.create_subscription(Ping, "acoustics/ping", self.pings.append, 10)
        self.create_subscription(HydrophoneBlock, "acoustics/ping_samples", self.samples.append, 10)
        self.create_subscription(PropArray, "acoustics/props", self.props.append, 10)
        self._blocks = self.create_publisher(HydrophoneBlock, "hydrophones/samples", 10)
        self._pings = self.create_publisher(Ping, "acoustics/ping", 10)
        self._vision = self.create_publisher(PropArray, "vision/props", 10)
        self._altitude = self.create_publisher(Range, "altitude", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._resets = self.create_publisher(PoseReset, "control/pose_reset", latched)
        self._tf, self._mounts = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        self._executor = SingleThreadedExecutor()
        self.nodes = [node_type() for node_type in node_types]
        for node in (self, *self.nodes):
            self._executor.add_node(node)
        self.spin(0.3)

    def spin(self, seconds: float, until=lambda: False) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            self._executor.spin_once(timeout_sec=0.005)
        return until()

    def pose(self, stamp: float, x=0.0, y=0.0, z=-1.0, rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
        """The vehicle at ``stamp``, with the DVL and, unless `mount` says otherwise, the array at
        its middle."""
        return self._place(self._tf, "auv/odom", "auv/base_link", stamp, (x, y, z), rpy)

    def mount(self, xyz, rpy) -> np.ndarray:
        """The array's place on the vehicle."""
        return self._place(self._mounts, "auv/base_link", "auv/hydrophone_link", 0.0, xyz, rpy)

    def _place(self, broadcaster, parent: str, child: str, stamp: float, xyz, rpy) -> np.ndarray:
        transform = TransformStamped()
        transform.header.stamp = ros.time_message(stamp)
        transform.header.frame_id, transform.child_frame_id = parent, child
        translation, rotation = transform.transform.translation, transform.transform.rotation
        translation.x, translation.y, translation.z = map(float, xyz)
        rotation.x, rotation.y, rotation.z, rotation.w = tft.quaternion_from_euler(*rpy)
        broadcaster.sendTransform(transform)
        return tft.compose_matrix(translate=xyz, angles=rpy)

    def see(self, times=0, **places) -> None:
        """What sub_vision says: seen so many ``times``, 0 is by the course map."""
        message = PropArray()
        for name, (x, y) in places.items():
            prop = Prop(name=name, times_seen=times)
            prop.pose.pose.position.x, prop.pose.pose.position.y = x, y
            prop.pose.covariance = (np.eye(6) * 0.25).ravel().tolist()
            message.props.append(prop)
        self._vision.publish(message)
        self.spin(0.1)

    def altitude(self, height: float) -> None:
        message = Range(min_range=0.05, max_range=50.0, range=height)
        message.header.frame_id = "auv/base_link"
        self._altitude.publish(message)
        self.spin(0.05)

    def reset_pose(self, stamp: float, new_run: bool, x=0.0, y=0.0, yaw=0.0) -> None:
        message = PoseReset(new_run=new_run, x=x, y=y, yaw=yaw)
        message.header.stamp = ros.time_message(stamp)
        self._resets.publish(message)
        self.spin(0.1)

    def hear(self, *messages) -> None:
        """Pings of the vehicle's array, or blocks of its samples for a PingDetector."""
        for message in messages:
            if isinstance(message, Ping):
                self._pings.publish(message)
                self.spin(0.02)
                continue
            before = self.nodes[0]._last_block
            self._blocks.publish(message)
            assert self.spin(5.0, lambda before=before: self.nodes[0]._last_block != before)

    @property
    def pinger(self) -> Prop | None:
        """In the newest set."""
        return self.props[-1].props[0] if self.props and self.props[-1].props else None

    def close(self) -> None:
        for node in (*self.nodes, self):
            self._executor.remove_node(node)
            node.destroy_node()


@pytest.fixture(scope="module")
def domain():
    with own_domain() as number:
        yield number


@pytest.fixture
def bench(monkeypatch, domain):
    """Starts nodes with ``parameters`` next to a Bench; they go away with the test."""
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    benches = []

    def start(*node_types, **parameters) -> Bench:
        arguments = ["--ros-args", "-r", "__ns:=/auv"]
        for name, value in parameters.items():
            arguments += ["-p", f"{name}:={value}"]
        rclpy.init(args=arguments, domain_id=domain)
        benches.append(Bench(node_types))
        return benches[-1]

    yield start
    for each in benches:
        each.close()
    rclpy.try_shutdown()


def pinger_at(task: str, **timing) -> Pinger:
    x, y = TASKS[task]
    return Pinger((x, -y, 1.9), 35000.0, **timing)


def pings_from(task: str, start: float, count: int) -> list[Ping]:
    """A second apart, as an accurate array at the origin hears them."""
    pinger = pinger_at(task, offset=start % 1.0, period=1.0)
    bearings = Bearings(pinger, noise=0.0, bias=0.0, turning=0.0, outliers=0.0, missed=0.0)
    bearings.hear(start - 0.1, [0.0, 0.0, 1.0], ODOM)
    heard = bearings.hear(start + count - 0.5, [0.0, 0.0, 1.0], ODOM)
    return [ros.ping_message(ping, "auv/base_link") for ping in heard]


def diagnose(node, at: float) -> tuple[bytes, str, dict[str, str]]:
    """What ``node`` reports at a time."""
    node._now = lambda: at
    stat = node._diagnose(DiagnosticStatusWrapper())
    del node._now
    return stat.level, stat.message, {value.key: value.value for value in stat.values}


def test_samples_become_pings_and_then_the_task_the_pinger_is_at(bench):
    stack = bench(PingDetector, PingerLocator, **LISTENING)
    end = time.time() - 0.5
    for k in range(40):
        stack.pose(end - 4.0 + 0.105 * k)
    stack.see(**TASKS)
    pinger = pinger_at("torpedo_board", offset=(end - 3.5) % 1.0, period=1.0)
    hydrophones = Hydrophones(SQUARE, [pinger], phase_error=0.0)
    for k in range(78):
        block = hydrophones.record(end - 3.9 + 0.05 * k, [0.0, 0.0, 1.0], ODOM)
        if block is not None:
            stack.hear(ros.block_message(block, "auv/base_link"))
    assert stack.spin(5.0, lambda: stack.pinger is not None)

    ping, samples = stack.pings[0], ros.block(stack.samples[0])
    assert len(stack.pings) >= 3 and ping.header.frame_id == "auv/base_link"
    azimuth = np.degrees(np.arctan2(ping.direction.y, ping.direction.x))
    assert azimuth == pytest.approx(26.6, abs=0.5)
    assert ping.fit > 0.95 and len(ping.phases) == 4
    # From 2 ms before it to 8 ms after
    assert samples.samples.shape == (2000, 4)
    assert ros.seconds(ping.header.stamp) - samples.stamp == pytest.approx(2e-3, abs=1e-5)

    found = stack.pinger
    assert found.name == "pinger" and found.header.frame_id == "auv/odom" and found.times_seen >= 3
    assert [(label.key, label.value) for label in found.labels] == [("at", "torpedo_board")]
    position = found.pose.pose.position
    assert (position.x, position.y) == TASKS["torpedo_board"]
    assert position.z == pytest.approx(GAME.pinger["height"] - GAME.pool_depth, abs=0.01)
    detector, locator = stack.nodes
    level, message, values = diagnose(detector, end)
    assert (level, message) == (DiagnosticStatus.WARN, "not calibrated at 35.0 kHz")
    assert values["tones"].startswith("35.0 kHz") or values["tones"].startswith("35.1 kHz")
    assert diagnose(locator, end)[:2] == (DiagnosticStatus.OK, "at torpedo_board")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"frequency": None}, "frequency is not set"),
        ({"frequency": 12000.0}, "12000 Hz is not a pinger's"),
        ({"period": 0.0}, "0 s is not a pinger's period"),
        ({"positions": None}, "positions must be x, y, z"),
        ({"positions": [0.0, 0.0]}, "positions must be x, y, z"),
        ({"positions": (np.ravel(SQUARE) * 1.5).tolist()}, "at 40.0 kHz"),
        ({"calibration": "/nowhere/hydrophones.yaml"}, "calibration /nowhere/hydrophones.yaml"),
    ],
    ids=lambda v: next(iter(v)) if isinstance(v, dict) else "",
)
def test_a_bad_configuration_stops_the_detector_at_startup(bench, change, reason):
    parameters = {k: v for k, v in {**LISTENING, **change}.items() if v is not None}
    with pytest.raises(ValueError, match=reason):
        bench(PingDetector, **parameters)


def test_the_frequency_can_be_changed_while_listening(bench, tmp_path):
    calibration = tmp_path / "hydrophones.yaml"
    calibration.write_text("30000: [0.0, 0.1, -0.2, 0.3]\n")
    stack = bench(PingDetector, **LISTENING, calibration=str(calibration))
    node = stack.nodes[0]
    assert "not calibrated at 35.0 kHz" in diagnose(node, time.time())[1]
    assert node.set_parameters([Parameter("frequency", value=30000.0)])[0].successful
    assert "not calibrated" not in diagnose(node, time.time())[1]
    refused = node.set_parameters([Parameter("frequency", value=50000.0)])[0]
    assert not refused.successful and "50000 Hz" in refused.reason
    assert node.get_parameter("frequency").value == 30000.0


def test_what_is_wrong_with_the_samples_is_reported_and_survived(bench):
    stack = bench(PingDetector, **LISTENING)
    node, now = stack.nodes[0], time.time()
    assert "no samples from the hydrophones" in diagnose(node, now)[1]
    rng = np.random.default_rng(0)

    def block(k: int, channels: int = 4, dead: int | None = None) -> HydrophoneBlock:
        samples = np.rint(5.0 * rng.standard_normal((10000, channels))).astype(np.int16)
        if dead is not None:
            samples[:, dead] = 0
        return ros.block_message(
            ros.Block(k * 10000, now + 0.05 * k, 200e3, samples), "auv/base_link"
        )

    stack.hear(block(0, channels=3))
    level, message, _ = diagnose(node, node._last_block)
    assert level == DiagnosticStatus.ERROR and "3 channels for 4 hydrophones" in message
    odd = block(0)
    odd.data = odd.data[:-1]
    stack.hear(odd)
    assert "39999 samples do not make 4 channels" in diagnose(node, node._last_block)[1]
    stack.hear(*(block(k, dead=2) for k in range(5)))
    level, message, _ = diagnose(node, node._last_block)
    assert level == DiagnosticStatus.WARN and "hydrophone 2 dead or noisy" in message
    stack.hear(block(9))
    message, values = diagnose(node, now + 60.0)[1:]
    assert "samples were lost" in message and values["lost_samples"] == "40000 in 1 gaps"


def test_channels_that_disagree_are_reported(bench):
    swapped = np.array(SQUARE)[[1, 0, 2, 3]]
    stack = bench(PingDetector, **{**LISTENING, "period": 0.5})
    node, now = stack.nodes[0], time.time()
    pinger = pinger_at("octagon", offset=now % 0.5 + 0.2, period=0.5)
    hydrophones = Hydrophones(swapped, [pinger], phase_error=0.0)
    for k in range(40):
        block = hydrophones.record(now + 0.05 * k, [0.0, 0.0, 1.0], ODOM)
        if block is not None:
            stack.hear(ros.block_message(block, "auv/base_link"))
    level, message, _ = diagnose(node, node._last_block)
    assert level == DiagnosticStatus.WARN and "the channels disagree" in message


def test_another_frequency_is_named_when_ours_is_not_heard(bench):
    stack = bench(PingDetector, **{**LISTENING, "frequency": 30000.0})
    node, now = stack.nodes[0], time.time()
    hydrophones = Hydrophones(SQUARE, [pinger_at("octagon", offset=now % 1.0 + 0.3, period=1.0)])
    for k in range(20):
        block = hydrophones.record(now + 0.05 * k, [0.0, 0.0, 1.0], ODOM)
        if block is not None:
            stack.hear(ros.block_message(block, "auv/base_link"))
    node._last_block = now + 10.0
    message = diagnose(node, now + 10.0)[1]
    assert "30.0 kHz not heard; hearing 35." in message
    assert not stack.pings


@pytest.mark.parametrize("side", ["left", "right"])
def test_bearings_are_turned_with_the_vehicle_and_the_arrays_mount(bench, side):
    """From samples, on a vehicle that is yawed and banked, with the array turned on it."""
    stack = bench(PingDetector, PingerLocator, **{**LISTENING, "period": 0.5})
    detector, locator = stack.nodes
    end = time.time() - 0.3
    yaw, at = np.radians(110.0), (2.0, -1.0, -1.1)
    mount = stack.mount((0.1, 0.05, -0.2), (0.0, 0.0, np.radians(-90.0)))
    for k in range(60):
        vehicle = stack.pose(end - 2.9 + 0.05 * k, *at, rpy=(np.radians(12.0), 0.0, yaw))
    stack.spin(0.2)
    around = yaw + np.radians(80.0 if side == "left" else -80.0)
    x, y = at[0] + 9.0 * np.cos(around), at[1] + 9.0 * np.sin(around)
    pinger = Pinger((x, -y, 1.9), 35000.0, offset=end % 0.5, period=0.5)
    hydrophones = Hydrophones(SQUARE, [pinger], phase_error=0.0)
    array = vehicle @ mount
    for k in range(50):
        block = hydrophones.record(end - 2.5 + 0.05 * k, ODOM @ array[:3, 3], ODOM @ array[:3, :3])
        if block is not None:
            stack.hear(ros.block_message(block, "auv/hydrophone_link"))
    assert stack.spin(5.0, lambda: locator._locator.times_heard >= 3)
    off = np.degrees(np.angle(np.exp(1j * (locator._azimuth - around))))
    assert abs(off) < 5.0
    # In the array's frame, which is turned to the right, it is ahead or behind
    ahead = detector._ping.direction[0]
    assert (ahead < -0.9) if side == "left" else (ahead > 0.9)


def test_a_new_run_forgets_the_pinger_and_a_jump_of_odom_takes_it_along(bench):
    stack = bench(PingerLocator)
    now = time.time()
    for k in range(60):
        stack.pose(now - 5.5 + 0.1 * k)
    # Replayed to a node that started later: everything it hears is in odom as it is by now
    stack.reset_pose(now - 60.0, new_run=False, x=5.0, yaw=1.0)
    assert stack.spin(1.0, lambda: bool(stack.props)) and not stack.props[-1].props
    # sub_vision may not have heard of the reset yet
    stack.see(torpedo_board=TASKS["octagon"], octagon=TASKS["torpedo_board"])
    assert not stack.nodes[0]._locator.probabilities()
    stack.spin(SETTLE)
    stack.see(**TASKS)
    stack.hear(*pings_from("octagon", now - 5.0, 4))
    assert stack.spin(2.0, lambda: stack.pinger is not None)
    before = stack.pinger
    assert before.labels[0].value == "octagon"

    # odom starts again 1 m ahead, turned a quarter to the left
    stack.reset_pose(now, new_run=False, x=1.0, yaw=np.pi / 2.0)
    after = stack.pinger
    assert (after.pose.pose.position.x, after.pose.pose.position.y) == pytest.approx((-4.0, -5.0))
    assert after.id == before.id
    # Pings from before that are in the old odom, and right after it between the two
    for stamp in (now - 1.5, now + 0.05):
        stack.hear(*pings_from("octagon", stamp, 1))
    assert "2 from before the pose reset" in diagnose(stack.nodes[0], now)[2]["not_used"]

    stack.reset_pose(now + 0.1, new_run=True)
    assert stack.pinger is None
    assert diagnose(stack.nodes[0], now)[1] == "not found yet, after 0 pings"


@pytest.mark.parametrize("times", [0, 9], ids=["on the map", "seen"])
def test_the_places_of_a_map_that_is_given_up_are_none(bench, times):
    """sub_vision found out that it is another course's. What it saw it may just not see now."""
    stack = bench(PingerLocator)
    now = time.time()
    for k in range(60):
        stack.pose(now - 5.5 + 0.1 * k)
    stack.see(times, **TASKS)
    stack.hear(*pings_from("octagon", now - 5.0, 4))
    assert stack.spin(2.0, lambda: stack.pinger is not None)
    assert [label.value for label in stack.pinger.labels] == ["octagon"]
    stack.see()
    known = stack.nodes[0]._locator.probabilities
    stack.spin(0.7 if times else 5.0, lambda: not known())
    assert bool(known()) == bool(times)
    stack.spin(0.7)
    labels = [label.value for label in stack.pinger.labels] if stack.pinger else []
    assert labels == (["octagon"] if times else [])


def test_pings_that_cannot_be_used_are_left_out(bench):
    stack = bench(PingerLocator)
    now = time.time()
    for k in range(20):
        stack.pose(now - 2.0 + 0.1 * k, z=-0.2)
    stack.see(**TASKS)
    stack.hear(*pings_from("octagon", now - 1.5, 1))
    for k in range(20):
        stack.pose(now + 0.1 * k)
    stack.spin(0.1)
    broken, muddled = pings_from("octagon", now + 0.5, 2)
    broken.direction.x = float("nan")
    muddled.fit = 0.7
    unknown = pings_from("octagon", now - 1.0, 1)
    unknown[0].header.frame_id = "auv/nowhere"
    tomorrow = pings_from("octagon", now + 86400.0, 1)
    stack.hear(broken, muddled, *unknown, *tomorrow)
    stack.spin(0.3)
    not_used = diagnose(stack.nodes[0], now)[2]["not_used"]
    assert not_used == "1 near the surface; 1 not a direction; 1 not one wave; 2 no pose"
    assert stack.nodes[0]._locator.times_heard == 0


def test_no_exception_ends_a_node(monkeypatch, capfd, domain):
    class Fragile(Node):
        def __init__(self):
            super().__init__("fragile")
            self.ticks = 0
            self.create_timer(0.01, self._tick)

        def _tick(self):
            self.ticks += 1
            if self.ticks == 3:
                rclpy.shutdown()
            raise RuntimeError("broken")

    nodes = []

    def start():
        nodes.append(Fragile())
        return nodes[0]

    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain))
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    interrupted = signal.getsignal(signal.SIGINT)
    try:
        ros.run(start)
        assert nodes[0].ticks == 3 and "RuntimeError: broken" in capfd.readouterr().err
        with pytest.raises(ZeroDivisionError):
            ros.run(lambda: 1 / 0)
        assert not rclpy.ok()
    finally:
        signal.signal(signal.SIGINT, interrupted)


def test_a_ping_with_a_bad_stamp_does_not_block_the_others(bench):
    stack = bench(PingerLocator)
    now = time.time()
    for k in range(20):
        stack.pose(now - 1.0 + 0.1 * k)
    good, bad = pings_from("octagon", now, 1) + pings_from("octagon", now, 1)
    bad.header.stamp.sec = -5
    node, at = stack.nodes[0], Time.from_msg(good.header.stamp)
    assert stack.spin(5.0, lambda: node._tf.can_transform("auv/odom", "auv/base_link", at))
    with pytest.raises(ValueError):  # `ros.run` logs it
        node._on_ping(bad)
    node._on_ping(good)
    assert node._locator.times_heard == 1 and not node._pending


def test_a_ping_waits_for_odometry_to_reach_it(bench):
    stack = bench(PingerLocator)
    locator, now = stack.nodes[0]._locator, time.time()
    stack.pose(now - 1.0)
    stack.hear(*pings_from("octagon", now, 1))
    assert locator.times_heard == 0 and not stack.nodes[0]._ignored
    stack.pose(now + 0.2)
    assert stack.spin(0.3, lambda: locator.times_heard == 1)
    assert stack.nodes[0]._retry.is_canceled()


def test_the_floor_is_where_the_dvl_finds_it(bench):
    stack = bench(PingerLocator)
    now = time.time()

    def go(k: int) -> None:
        """Banked, the DVL's axis meets the floor further away."""
        stack.pose(now - 5.5 + 0.1 * k, x=0.12 * k, rpy=(np.radians(20.0), 0.0, 0.0))

    def floor() -> float:
        return float(diagnose(stack.nodes[0], now)[2]["floor_z"])

    go(0)
    stack.see(**TASKS)
    assert floor() == pytest.approx(-GAME.pool_depth, abs=0.01)
    for k in range(30):
        go(k)
        stack.altitude(3.0 / np.cos(np.radians(20.0)))
    assert floor() == pytest.approx(-4.0, abs=0.01)
    # Two minutes over the table, and now and then out of the DVL's reach
    over_it = Range(min_range=0.05, max_range=50.0)
    over_it.header.frame_id = "auv/base_link"
    for k in range(1200):
        over_it.range = 60.0 if k % 10 == 0 else 2.25 / np.cos(np.radians(20.0))
        stack.nodes[0]._on_altitude(over_it)
    for k in range(30, 60):
        go(k)
    stack.hear(*pings_from("octagon", now - 5.0, 4))
    assert stack.spin(2.0, lambda: stack.pinger is not None)
    assert stack.pinger.pose.pose.position.z == pytest.approx(GAME.pinger["height"] - 4.0, abs=0.01)
