"""What the vehicle's servos let go of and grip: in the simulator itself, paused and stepped by hand, with
nothing around the vehicle but water."""

import time
from pathlib import Path

import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from course import DATA
from pilot import VEHICLE
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from stonefish_ros2.srv import Step

from sub_description.domain import own_domain
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.ros import listen, seconds
from sub_sim.score import launched

RATE = 500  # [Hz] of the simulation, as sim_launch.py's
DEPTH = 1.5  # [m] of the vehicle, whose axes are the world's
SHOOTER, GATE = ("shooter_joint",), ("dropper_joint",)
JAWS = ("left_grabber_joint", "right_grabber_joint")
BODIES = ("torpedo_0", "torpedo_1", "dropper_ball_0", "dropper_ball_1")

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
  <include file="tasks/octagon_task/pill/pill.scn">{pill}</include>
  <glue name="grasp_pill" activated="false">
    <first_body name="marlin_v3/base_link_ned" />
    <second_body name="pill" />
    <jaw joint="marlin_v3/left_grabber_joint" />
    <jaw joint="marlin_v3/right_grabber_joint" />
  </glue>
</scenario>
"""


class Tank:
    """Where everything is, in base_link_ned as the vehicle was at the start [m]."""

    def __init__(self, folder: Path, domain: int):
        rclpy.init(domain_id=domain)
        self.node = rclpy.create_node("tank", namespace=f"/{VEHICLE.name}")
        self.clock = 0.0
        self.tracks: dict[str, list] = {}
        self.node.create_subscription(Clock, "/clock", self._on_clock, qos_profile_sensor_data)
        topics = {body: f"sim/{body}/odometry" for body in BODIES}
        topics |= {"vehicle": "sim/odometry", "pill": "/sim/objects/pill/odometry"}
        for name, topic in topics.items():
            self.tracks[name] = []
            listen(self.node, topic, self.tracks[name].append, 1000)
        self.servos = self.node.create_publisher(JointState, "sim/joint_setpoints", 10)
        self.step = self.node.create_client(Step, "/step")
        assert self.step.wait_for_service(timeout_sec=30.0), (folder / "launch.log").read_text()
        self._until(lambda: self.servos.get_subscription_count() > 0)
        self._until(lambda: all(self.node.count_publishers(topic) for topic in topics.values()))
        self.run(0.2)

    def _on_clock(self, message: Clock):
        self.clock = seconds(message.clock)

    def _until(self, met, timeout: float = 30.0):
        end = time.monotonic() + timeout
        while not met():
            assert time.monotonic() < end, "the simulator does not answer"
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def run(self, duration: float) -> None:
        future = self.step.call_async(Step.Request(steps=round(duration * RATE)))
        self._until(future.done)
        assert future.result().success, future.result().message
        self._until(lambda: self.clock > future.result().time - 1e-6)
        # A sensor's last sample may come after the clock's
        self._until(lambda: self.tracks["torpedo_0"][-1].t > self.clock - 0.015)

    def turn(self, joints: tuple[str, ...], *angles: float) -> None:
        names = [f"{VEHICLE.name}/{joint}" for joint in joints]
        self.servos.publish(JointState(name=names, position=list(angles)))
        for _ in range(20):  # on its way to a simulator that stands still
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def place(self, name: str) -> np.ndarray:
        return np.array(self.tracks[name][-1].pose.xyz) - [0.0, 0.0, DEPTH]

    def moved(self, name: str) -> np.ndarray:
        """Since the start, against the vehicle, which hardly turns."""
        first, start = self.tracks[name][0], self.tracks["vehicle"][0]
        way = np.subtract(self.tracks[name][-1].pose.xyz, first.pose.xyz)
        return way - np.subtract(self.tracks["vehicle"][-1].pose.xyz, start.pose.xyz)

    def flight(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """How far it has gone since the start at each sample [m], and how fast it went there [m/s]."""
        t = np.array([sample.t for sample in self.tracks[name]])
        way = np.array([sample.pose.xyz for sample in self.tracks[name]])
        gone = np.linalg.norm(way - way[0], axis=1)
        return gone[1:], np.diff(gone) / np.diff(t)


@pytest.fixture
def tank(tmp_path, request, monkeypatch):
    """`request.param`: where the pill is; else far below."""
    x, y, z = getattr(request, "param", (0.0, 0.0, 5.0))
    robot = render_robot_scenario(VEHICLE, z=DEPTH, cameras=False)
    place = {"x": x, "y": y, "z": z + DEPTH, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
    arguments = "".join(f'<arg name="{name}" value="{value}" />' for name, value in place.items())
    scenario = tmp_path / "water.scn"
    scenario.write_text(WATER.format(robot=robot, pill=arguments))
    prefix = get_package_prefix("stonefish_ros2")
    program = f"{prefix}/lib/stonefish_ros2/stonefish_simulator_nogpu"
    command = [program, str(DATA), str(scenario), str(float(RATE)), "--ros-args"]
    command += ["-p", "start_paused:=true", "-p", "publish_clock:=true", "-p", "seed:=0"]
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")  # which topics.py turns off
    with own_domain() as domain, launched(command, tmp_path, domain):
        try:
            yield Tank(tmp_path, domain)
        finally:
            rclpy.try_shutdown()


def test_the_spring_pushes_a_torpedo_only_while_it_is_in_its_tube(tank):
    tank.turn(SHOOTER, 0.61)
    tank.run(1.0)
    gone, speed = tank.flight("torpedo_0")
    assert 2.5 < speed.max() < 4.0
    assert gone[speed.argmax()] < 0.08, "it is still pushed out there"
    assert tank.place("torpedo_0")[1] < -1.0, "it does not go ahead"
    assert tank.moved("torpedo_1") == pytest.approx(np.zeros(3), abs=0.002)
    tank.turn(SHOOTER, 1.57)
    tank.run(1.0)
    assert tank.moved("torpedo_1")[1] < -0.6


def test_the_way_to_tube_1_is_past_tube_0(tank):
    tank.turn(SHOOTER, 1.57)
    tank.run(1.0)
    for torpedo in ("torpedo_0", "torpedo_1"):
        assert tank.moved(torpedo)[1] < -0.6, torpedo


@pytest.mark.parametrize("ball, angle", [(0, -0.785), (1, 0.785)])
def test_the_gate_drops_one_marker_and_holds_the_other(tank, ball, angle):
    tank.turn(GATE, angle)
    tank.run(1.0)
    aside, _, down = tank.moved(f"dropper_ball_{ball}")
    assert down > 0.4
    assert abs(aside) < 0.03, "the gate throws it aside"
    assert tank.moved(f"dropper_ball_{1 - ball}") == pytest.approx(np.zeros(3), abs=0.002)
    tank.turn(GATE, -angle)
    tank.run(1.0)
    assert tank.moved(f"dropper_ball_{1 - ball}")[2] > 0.4
