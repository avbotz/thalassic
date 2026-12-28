import contextlib
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from course import DATA
from nav_msgs.msg import Odometry
from pilot import VEHICLE
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from stonefish_ros2.srv import Step

from sub_common.domain import own_domain
from sub_sim.processes import launched
from sub_sim.ros import seconds

RATE = 500  # [Hz]

WATER = """<scenario>
  <environment>
    <ned latitude="0.0" longitude="0.0" />
    <ocean><water density="1000.0" jerlov="0.20" /><waves height="0" /></ocean>
  </environment>
  <materials>
    <material name="air" density="1.2" restitution="0.0" />
    <material name="aluminum" density="1500.0" restitution="0.7" />
    <material name="acrylic" density="1000.0" restitution="0.5" />
    <material name="plastic" density="800.0" restitution="0.2" />
  </materials>
  <include file="{robot}" />
  {things}
</scenario>
"""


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
        self._clock = self.hear(Clock, "/clock")
        self.truth = self.hear(Odometry, "sim/odometry")

    def hear(self, kind, topic: str) -> list:
        heard = []
        self.node.create_subscription(kind, topic, heard.append, qos_profile_sensor_data)
        self.until(lambda: self.node.count_publishers(topic) > 0)
        return heard

    def until(self, met: Callable[[], bool], timeout: float = 30.0) -> None:
        end = time.monotonic() + timeout
        while not met():
            assert time.monotonic() < end, "the simulator does not answer"
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def call(self, kind, name: str, request):
        client = self.node.create_client(kind, name)
        self.until(client.service_is_ready)
        future = client.call_async(request)
        self.until(future.done)
        assert future.result().success, future.result().message
        return future.result()

    def tell(self, publisher, message) -> None:
        """The simulator, standing still, takes a moment to hear it."""
        publisher.publish(message)
        for _ in range(20):
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def run(self, duration: float) -> None:
        end = self.call(Step, "/step", Step.Request(steps=round(duration * RATE))).time
        self.until(lambda: self._clock and seconds(self._clock[-1].clock) > end - 1e-6, 120.0)
        self.until(lambda: self.has_heard(end))

    def has_heard(self, end: float) -> bool:
        """A sensor's last sample may come after the clock's."""
        return bool(self.truth) and seconds(self.truth[-1].header.stamp) > end - 0.0205


@contextlib.contextmanager
def filled(
    make: Callable[[int], Tank], folder: Path, robot: Path, things: str, seed: int = 0
) -> Iterator:
    scenario = folder / "water.scn"
    scenario.write_text(WATER.format(robot=robot, things=things))
    program = "lib/stonefish_ros2/stonefish_simulator_nogpu"
    command = [f"{get_package_prefix('stonefish_ros2')}/{program}", str(DATA), str(scenario)]
    command += [str(float(RATE)), "--ros-args", "-p", "start_paused:=true"]
    command += ["-p", "publish_clock:=true", "-p", f"seed:={seed}"]
    with pytest.MonkeyPatch.context() as patch, own_domain() as domain:
        patch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        with launched(command, folder, domain):
            try:
                yield make(domain)
            finally:
                rclpy.try_shutdown()
