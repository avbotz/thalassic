import contextlib
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import rclpy
from nav_msgs.msg import Odometry
from pilot import VEHICLE
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from stonefish_ros2.srv import Step

from sub_common.domain import own_domain
from sub_sim.replay import still_water
from sub_sim.ros import seconds
from sub_sim.scenario import SIMULATION_RATE

# Deep enough for a simulator that runs as fast as it can
EVERYTHING = QoSProfile(depth=2000, reliability=ReliabilityPolicy.BEST_EFFORT)


def slab(name: str, size: tuple[float, ...], top: tuple[float, ...]) -> str:
    return f"""<static name="{name}" type="box">
    <dimensions xyz="{" ".join(map(str, size))}" />
    <origin xyz="0.0 0.0 {size[2] / 2}" rpy="0.0 0.0 0.0" />
    <material name="plastic" />
    <look name="gray" />
    <world_transform xyz="{" ".join(map(str, top))}" rpy="0.0 0.0 0.0" />
  </static>"""


class Tank:
    def __init__(self, domain: int):
        rclpy.init(domain_id=domain)
        self.node = rclpy.create_node("tank", namespace=f"/{VEHICLE.name}")
        self._publishers = {}
        self._clock = self.hear(Clock, "/clock")
        self.truth = self.hear(Odometry, "sim/odometry")

    def hear(self, kind, topic: str) -> list:
        heard = []
        self.node.create_subscription(kind, topic, heard.append, EVERYTHING)
        self.until(lambda: self.node.count_publishers(topic) > 0)
        return heard

    def until(self, met: Callable[[], object], timeout: float = 30.0) -> None:
        end = time.monotonic() + timeout
        while not met():
            assert time.monotonic() < end, "the simulator does not answer"
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def call(self, kind, name: str, request):
        client = self.node.create_client(kind, name)
        self.until(client.service_is_ready)
        future = client.call_async(request)
        self.until(future.done)
        result = future.result()
        assert result and result.success, result
        return result

    def tell(self, topic: str, message) -> None:
        """The simulator, standing still, takes a moment to hear it."""
        if topic not in self._publishers:
            self._publishers[topic] = self.node.create_publisher(type(message), topic, 10)
            self.until(lambda: self._publishers[topic].get_subscription_count() > 0)
        self._publishers[topic].publish(message)
        for _ in range(20):
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def run(self, duration: float) -> None:
        end = self.call(Step, "/step", Step.Request(steps=round(duration * SIMULATION_RATE))).time
        self.until(lambda: self._clock and seconds(self._clock[-1].clock) > end - 1e-6, 120.0)
        self.until(lambda: self.has_heard(end))

    def has_heard(self, end: float) -> bool:
        """A sensor's last sample may come after the clock's."""
        return bool(self.truth) and seconds(self.truth[-1].header.stamp) > end - 0.0205


@contextlib.contextmanager
def filled(
    make: Callable[[int], Tank], folder: Path, robot: Path, things: str, seed: int = 0
) -> Iterator:
    with pytest.MonkeyPatch.context() as patch, own_domain() as domain:
        patch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        with still_water(folder, robot, domain, things, seed):
            try:
                yield make(domain)
            finally:
                rclpy.try_shutdown()
