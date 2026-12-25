"""Replay a recorded run's thruster commands through the simulator and compare the motion.

    ros2 run sub_bringup replay <bag> [--out replay]

Feeds the bag's control/thrusters to the simulated vehicle, open loop, and compares its velocity
with the bag's odometry/filtered. The two drift apart, so the run is cut into short windows. Prints
the RMS velocity error per axis and writes the velocities to <out>.csv.
"""

import argparse
import csv
import math
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import rclpy
import rosbag2_py
import tf_transformations as tft
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64MultiArray
from stonefish_ros2.srv import Step

from sub_bringup.bag import open_bag
from sub_control_interfaces.msg import ThrusterCommand
from sub_description.domain import own_domain
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.generate_robot import render_robot_scenario
from sub_sim.ros import seconds
from sub_sim.score import launched

AXES = ["surge", "sway", "heave", "roll rate", "pitch rate", "yaw rate"]
SIMULATION_RATE = 500.0  # [Hz], as in sim_launch.py
MAX_COMMAND = 1.0  # the ESCs' clamp
# [s] of a window, and of its start, which does not count
WINDOW, WARMUP = 10.0, 3.0
MIN_DEPTH = 0.4  # [m] of base_link: nearer to the surface it does not count either
# odom is ENU, the simulator's world NED.
ENU_TO_NED = Transform.from_xyz_rpy((0.0, 0.0, 0.0), (math.pi, 0.0, math.pi / 2))

# Open water, with the robot's materials.
SCENARIO = """<?xml version="1.0"?>
<scenario>
  <environment>
    <ned latitude="0.0" longitude="0.0" />
    <ocean>
      <water density="1000.0" jerlov="0.20" />
      <waves height="0" />
    </ocean>
  </environment>
  <materials>
    <material name="air" density="1.2" restitution="0.0"/>
    <material name="aluminum" density="1500.0" restitution="0.7"/>
    <material name="acrylic" density="1000.0" restitution="0.5"/>
    <material name="plastic" density="800.0" restitution="0.2" />
    <material name="concrete" density="2400" restitution="0.8" />
    <material name="pvc" density="1450" restitution="0.2" />
  </materials>
  <include file="{robot}" />
</scenario>
"""


def read_bag(bag: Path, robot: str) -> tuple[np.ndarray, np.ndarray]:
    """Commands [t, 8 commands] and odometry [t, x, y, z, qx, qy, qz, qw, u, v, w, p, q, r]."""
    try:
        reader = open_bag(bag)
    except ValueError as error:
        raise SystemExit(f"replay: {error}") from error
    command_topic, odometry_topic = f"/{robot}/control/thrusters", f"/{robot}/odometry/filtered"
    reader.set_filter(rosbag2_py.StorageFilter(topics=[command_topic, odometry_topic]))
    commands, odometry = [], []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == command_topic:
            msg = deserialize_message(data, ThrusterCommand)
            commands.append([seconds(msg.header.stamp), *msg.command])
        else:
            msg = deserialize_message(data, Odometry)
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            v, w = msg.twist.twist.linear, msg.twist.twist.angular
            pose = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            odometry.append([seconds(msg.header.stamp), *pose, v.x, v.y, v.z, w.x, w.y, w.z])
    if not commands or not odometry:
        raise SystemExit(f"{bag} has no {command_topic} or no {odometry_topic}")
    commands, odometry = np.array(commands), np.array(odometry)
    return commands[np.argsort(commands[:, 0])], odometry[np.argsort(odometry[:, 0])]


class Simulator:
    """A paused headless simulator, stepped on request."""

    def __init__(self, node: Node, robot: str):
        self.node = node
        self.clock = 0.0
        self.velocities: list[list[float]] = []
        best_effort = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        odometry, setpoints = f"/{robot}/sim/odometry", f"/{robot}/sim/thruster_setpoints"
        self.subscriptions = [
            node.create_subscription(Clock, "/clock", self._on_clock, best_effort),
            node.create_subscription(Odometry, odometry, self._on_odometry, 100),
        ]
        self.setpoints = node.create_publisher(Float64MultiArray, setpoints, 10)
        self.step_client = node.create_client(Step, "/step")
        if not self.step_client.wait_for_service(timeout_sec=30.0):
            raise SystemExit("The simulator did not start")
        # Until the simulator subscribes, commands are lost.
        deadline = time.monotonic() + 10.0
        while self.setpoints.get_subscription_count() == 0 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)

    def _on_clock(self, msg: Clock):
        self.clock = seconds(msg.clock)

    def _on_odometry(self, msg: Odometry):
        # base_link_ned (X right, Y back, Z down) to FLU.
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        self.velocities.append([seconds(msg.header.stamp), -v.y, -v.x, -v.z, -w.y, -w.x, -w.z])

    def advance(self, steps: int, command: np.ndarray):
        if steps <= 0:
            return
        clamped = np.clip(np.nan_to_num(command), -MAX_COMMAND, MAX_COMMAND)
        self.setpoints.publish(Float64MultiArray(data=clamped.tolist()))
        rclpy.spin_once(self.node, timeout_sec=0.0)
        future = self.step_client.call_async(Step.Request(steps=steps))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=10.0)
        if future.result() is None or not future.result().success:
            raise SystemExit("The simulator did not step")
        deadline = time.monotonic() + 30.0
        while self.clock < future.result().time - 1e-9 and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def close(self):
        for subscription in self.subscriptions:
            self.node.destroy_subscription(subscription)
        self.node.destroy_publisher(self.setpoints)
        self.node.destroy_client(self.step_client)


def simulate(
    node: Node, args, state: np.ndarray, commands: np.ndarray, begin: float, end: float
) -> np.ndarray:
    """What the simulated vehicle does from `state`, a line of the odometry, on: time from zero, and
    its velocities."""
    vehicle = load_vehicle(args.robot)
    # base_link in odom to base_link_ned in the simulator's world.
    attitude = Transform(tft.quaternion_matrix(state[4:8]))
    roll, pitch, yaw = (ENU_TO_NED @ attitude @ vehicle.pose("base_link_ned")).rpy
    pose = {"z": max(-state[3], 0.3), "roll": roll, "pitch": pitch, "yaw": yaw}
    model = render_robot_scenario(
        vehicle, **pose, cameras=False, battery_voltage=args.battery_voltage
    )
    program = f"{get_package_prefix('stonefish_ros2')}/lib/stonefish_ros2/stonefish_simulator_nogpu"
    data = f"{get_package_share_directory('sub_sim')}/data"
    with tempfile.TemporaryDirectory() as folder:
        scenario = Path(folder, "water.scn")
        scenario.write_text(SCENARIO.format(robot=model.as_posix()))
        command = [program, data, str(scenario), str(SIMULATION_RATE), "--ros-args"]
        command += ["-p", "start_paused:=true", "-p", "publish_clock:=true", "-p", "seed:=0"]
        with launched(command, Path(folder), int(os.environ["ROS_DOMAIN_ID"])):
            simulator, simulated = Simulator(node, args.robot), 0.0
            for row, until in zip(commands, [*commands[1:, 0], end], strict=True):
                steps = round((until - begin - simulated) * SIMULATION_RATE)
                simulator.advance(steps, row[1:])
                simulated += steps / SIMULATION_RATE
            for _ in range(20):
                rclpy.spin_once(node, timeout_sec=0.01)
            simulator.close()
    model.unlink()
    velocities = np.array(simulator.velocities)
    return velocities - [velocities[0, 0], *np.zeros(6)]


def windows(odometry: np.ndarray, begin: float, end: float) -> Iterator[tuple[float, float]]:
    """Each ends when the vehicle is nearly at rest, or at twice its length."""
    speeds = np.linalg.norm(odometry[:, 8:11], axis=1), np.linalg.norm(odometry[:, 11:14], axis=1)
    quiet = np.maximum(*speeds) < 0.03
    while begin + WARMUP + 1.0 <= end:
        later = (odometry[:, 0] >= begin + WINDOW) & quiet
        until = odometry[np.argmax(later), 0] if later.any() else end
        until = min(until, begin + 2.0 * WINDOW, end)
        yield begin, until
        begin = until


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bag", type=Path, help="the recorded run (a rosbag2 directory)")
    parser.add_argument("--robot", default="marlin_v3")
    parser.add_argument("--battery-voltage", type=float, default=16.0)
    parser.add_argument("--out", type=Path, default=Path("replay"), help="output files' prefix")
    args = parser.parse_args()

    commands, odometry = read_bag(args.bag, args.robot)
    driven = commands[np.any(np.abs(commands[:, 1:]) > 1e-3, axis=1)]
    if len(driven) == 0:
        raise SystemExit("The bag's thruster commands are all zero")
    begin, end = max(driven[0, 0], odometry[0, 0]), min(driven[-1, 0], odometry[-1, 0])
    if end - begin < WARMUP + 1.0:
        raise SystemExit("Too little of the bag has both commands and odometry")

    rows = []  # time, whether it counts, recorded, simulated
    with own_domain() as domain:
        os.environ["ROS_DOMAIN_ID"] = str(domain)
        rclpy.init()
        node = Node("replay")
        for start, until in windows(odometry, begin, end):
            state = odometry[np.searchsorted(odometry[:, 0], start)]
            during = commands[(commands[:, 0] >= start) & (commands[:, 0] < until)]
            sim = simulate(node, args, state, during, start, until)
            t = sim[:, 0]
            pose = np.array([np.interp(start + t, odometry[:, 0], v) for v in odometry.T])
            counts = (t >= WARMUP) & (-pose[3] >= MIN_DEPTH)
            rows.append(np.column_stack([start - begin + t, counts, pose[8:].T, sim[:, 1:]]))
            print(f"replayed {until - begin:6.1f} of {end - begin:.1f} s", file=sys.stderr)
        node.destroy_node()
        rclpy.shutdown()
    data = np.concatenate(rows)
    scored = data[data[:, 1] > 0.5]
    recorded, simulated = scored[:, 2:8], scored[:, 8:14]
    print(f"\n{args.bag.name}: {len(scored) / 50.0:.0f} s compared")
    print(f"{'axis':<11}{'RMS error':>11}{'RMS recorded':>14}{'error / recorded':>18}")
    for k, axis in enumerate(AXES):
        error = math.sqrt(float(np.mean((simulated[:, k] - recorded[:, k]) ** 2)))
        size = math.sqrt(float(np.mean(recorded[:, k] ** 2)))
        unit = "m/s" if k < 3 else "rad/s"
        ratio = f"{100.0 * error / size:.0f}%" if size > 1e-3 else "-"
        print(f"{axis:<11}{error:>7.3f} {unit:<5}{size:>8.3f} {unit:<5}{ratio:>12}")

    csv_path = args.out.with_suffix(".csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["time", "scored"] + [f"recorded {a}" for a in AXES] + [f"simulated {a}" for a in AXES]
        )
        writer.writerows(data.tolist())
    print(f"\nvelocities: {csv_path}")


if __name__ == "__main__":
    main()
