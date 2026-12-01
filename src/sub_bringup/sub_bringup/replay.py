"""Replay a recorded run's thruster commands through the simulator and compare the motion.

    ros2 run sub_bringup replay <bag> [--out replay]

Feeds the bag's control/thrusters to the simulated vehicle, open loop, and compares its velocity
with the bag's odometry/filtered. The two drift apart, so the run is cut into short windows. Prints
the RMS velocity error per axis and writes <out>.csv and <out>.png.
"""

import argparse
import csv
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import rclpy
import rosbag2_py
import tf_transformations as tft
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64MultiArray
from stonefish_ros2.srv import Step

from sub_control_interfaces.msg import ThrusterCommand
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.generate_robot import render_robot_scenario

matplotlib.use("Agg")

AXES = ["surge", "sway", "heave", "roll rate", "pitch rate", "yaw rate"]
SIMULATION_RATE = 500.0  # [Hz], as in sim_launch.py
MAX_COMMAND = 0.6  # the ESCs' clamp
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


def stamp_seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def read_bag(bag: Path, robot: str) -> tuple[np.ndarray, np.ndarray]:
    """Commands [t, 8 commands] and odometry [t, x, y, z, qx, qy, qz, qw, u, v, w, p, q, r]."""
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=""),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    command_topic, odometry_topic = f"/{robot}/control/thrusters", f"/{robot}/odometry/filtered"
    reader.set_filter(rosbag2_py.StorageFilter(topics=[command_topic, odometry_topic]))
    commands, odometry = [], []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == command_topic:
            msg = deserialize_message(data, ThrusterCommand)
            commands.append([stamp_seconds(msg.header.stamp), *msg.command])
        else:
            msg = deserialize_message(data, Odometry)
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            v, w = msg.twist.twist.linear, msg.twist.twist.angular
            pose = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            odometry.append([stamp_seconds(msg.header.stamp), *pose, v.x, v.y, v.z, w.x, w.y, w.z])
    if not commands or not odometry:
        raise SystemExit(f"{bag} has no {command_topic} or no {odometry_topic}")
    commands, odometry = np.array(commands), np.array(odometry)
    return commands[np.argsort(commands[:, 0])], odometry[np.argsort(odometry[:, 0])]


class Simulator:
    """A paused headless simulator, stepped on request."""

    def __init__(self, node: Node, scenario: Path, robot: str, domain: int):
        data = Path(get_package_share_directory("sub_sim")) / "data"
        # fmt: off
        command = [
            "ros2", "run", "stonefish_ros2", "stonefish_simulator_nogpu",
            str(data), str(scenario), str(SIMULATION_RATE),
            "--ros-args",
            "-p", "start_paused:=true",
            "-p", "publish_clock:=true",
            "-p", "seed:=0",
        ]
        # fmt: on
        self.process = subprocess.Popen(
            command,
            env={**os.environ, "ROS_DOMAIN_ID": str(domain)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.node = node
        self.clock = 0.0
        self.velocities: list[list[float]] = []
        self.subscriptions = [
            node.create_subscription(
                Clock,
                "/clock",
                self._on_clock,
                QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
            ),
            node.create_subscription(Odometry, f"/{robot}/sim/odometry", self._on_odometry, 100),
        ]
        self.setpoints = node.create_publisher(
            Float64MultiArray, f"/{robot}/sim/thruster_setpoints", 10
        )
        self.step_client = node.create_client(Step, "/step")
        if not self.step_client.wait_for_service(timeout_sec=30.0):
            self.close()
            raise SystemExit("The simulator did not start")
        # Until the simulator subscribes, commands are lost.
        deadline = time.monotonic() + 10.0
        while self.setpoints.get_subscription_count() == 0 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)

    def _on_clock(self, msg: Clock):
        self.clock = stamp_seconds(msg.clock)

    def _on_odometry(self, msg: Odometry):
        # base_link_ned (X right, Y back, Z down) to FLU.
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        self.velocities.append(
            [stamp_seconds(msg.header.stamp), -v.y, -v.x, -v.z, -w.y, -w.x, -w.z]
        )

    def advance(self, steps: int, command: np.ndarray):
        if steps <= 0:
            return
        clamped = np.clip(np.nan_to_num(command), -MAX_COMMAND, MAX_COMMAND)
        self.setpoints.publish(Float64MultiArray(data=[float(c) for c in clamped]))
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
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bag", type=Path, help="the recorded run (a rosbag2 directory)")
    parser.add_argument("--robot", default="marlin_v3")
    parser.add_argument("--window", type=float, default=10.0, help="length of a window [s]")
    parser.add_argument(
        "--warmup", type=float, default=3.0, help="start of each window left out of the errors [s]"
    )
    parser.add_argument(
        "--min-depth",
        type=float,
        default=0.4,
        help="depth of base_link above which the vehicle is at the surface and not compared [m]",
    )
    parser.add_argument("--start", type=float, default=0.0, help="where in the bag to start [s]")
    parser.add_argument("--duration", type=float, default=math.inf, help="how much to replay [s]")
    parser.add_argument("--battery-voltage", type=float, default=16.0)
    parser.add_argument("--out", type=Path, default=Path("replay"), help="output files' prefix")
    parser.add_argument(
        "--domain", type=int, default=90 + os.getpid() % 10, help="ROS domain to run in"
    )
    args = parser.parse_args()

    commands, odometry = read_bag(args.bag, args.robot)
    driven = commands[np.any(np.abs(commands[:, 1:]) > 1e-3, axis=1)]
    if len(driven) == 0:
        raise SystemExit("The bag's thruster commands are all zero")
    begin = max(driven[0, 0], odometry[0, 0]) + args.start
    end = min(driven[-1, 0], odometry[-1, 0], begin + args.duration)
    if end - begin < args.warmup + 1.0:
        raise SystemExit("Too little of the bag has both commands and odometry")

    vehicle = load_vehicle(args.robot)
    base_link_ned = vehicle.pose("base_link_ned")

    os.environ["ROS_DOMAIN_ID"] = str(args.domain)
    rclpy.init()
    node = Node("replay")
    rows = []
    try:
        quiet = (np.linalg.norm(odometry[:, 8:11], axis=1) < 0.03) & (
            np.linalg.norm(odometry[:, 11:14], axis=1) < 0.03
        )
        window_start = begin
        while window_start + args.warmup + 1.0 <= end:
            # Ends at the next quiet moment, or at twice its length.
            later = (odometry[:, 0] >= window_start + args.window) & quiet
            window_end = odometry[np.argmax(later), 0] if later.any() else end
            window_end = min(window_end, window_start + 2.0 * args.window, end)
            # base_link in odom to base_link_ned in the simulator's world.
            state = odometry[
                np.searchsorted(odometry[:, 0], window_start).clip(0, len(odometry) - 1)
            ]
            attitude = Transform(tft.quaternion_matrix(state[4:8]))
            roll, pitch, yaw = (ENU_TO_NED @ attitude @ base_link_ned).rpy
            robot = render_robot_scenario(
                vehicle,
                z=max(-state[3], 0.3),
                roll=roll,
                pitch=pitch,
                yaw=yaw,
                sensor_noise=False,
                cameras=False,
                battery_voltage=args.battery_voltage,
            )
            with tempfile.NamedTemporaryFile("w", suffix=".scn", delete=False) as scenario:
                scenario.write(SCENARIO.format(robot=robot.as_posix()))
            simulator = Simulator(node, Path(scenario.name), args.robot, args.domain)
            try:
                window = commands[(commands[:, 0] >= window_start) & (commands[:, 0] < window_end)]
                simulated = 0.0
                for i, row in enumerate(window):
                    until = (window[i + 1, 0] if i + 1 < len(window) else window_end) - window_start
                    steps = round((until - simulated) * SIMULATION_RATE)
                    simulator.advance(steps, row[1:])
                    simulated += steps / SIMULATION_RATE
                for _ in range(20):
                    rclpy.spin_once(node, timeout_sec=0.01)
                sim = np.array(simulator.velocities)
            finally:
                simulator.close()
                Path(scenario.name).unlink(missing_ok=True)
                robot.unlink(missing_ok=True)
            if len(sim) > 1:
                # Simulator time starts at zero in every window.
                t = sim[:, 0] - sim[0, 0]
                recorded = np.column_stack(
                    [
                        np.interp(window_start + t, odometry[:, 0], odometry[:, 8 + k])
                        for k in range(6)
                    ]
                )
                depth = -np.interp(window_start + t, odometry[:, 0], odometry[:, 3])
                scored = (t >= args.warmup) & (depth >= args.min_depth)
                rows += [
                    [window_start - begin + t[i], scored[i], *recorded[i], *sim[i, 1:]]
                    for i in range(len(t))
                ]
            print(f"replayed {window_end - begin:6.1f} of {end - begin:.1f} s", file=sys.stderr)
            window_start = window_end
    finally:
        node.destroy_node()
        rclpy.shutdown()

    if not rows:
        raise SystemExit("The simulator reported no motion")
    data = np.array(rows, dtype=float)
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

    figure, plots = plt.subplots(6, 1, figsize=(11, 13), sharex=True)
    for k, (axis, plot) in enumerate(zip(AXES, plots, strict=True)):
        plot.plot(data[:, 0], data[:, 2 + k], label="recorded", linewidth=1.0)
        plot.plot(data[:, 0], data[:, 8 + k], label="simulated", linewidth=1.0)
        plot.set_ylabel(f"{axis} [{'m/s' if k < 3 else 'rad/s'}]")
        plot.grid(True, alpha=0.3)
    plots[0].legend(loc="upper right", ncol=2)
    plots[-1].set_xlabel("time [s]")
    figure.suptitle(f"{args.bag.name}: recorded and simulated velocity (base_link)")
    figure.tight_layout()
    figure.savefig(args.out.with_suffix(".png"), dpi=110)
    print(f"plot: {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
