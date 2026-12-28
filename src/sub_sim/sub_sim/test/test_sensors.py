import contextlib
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import tf_transformations as tft
from geometry_msgs.msg import Point, Pose, Quaternion, TwistWithCovarianceStamped
from pilot import VEHICLE
from sensor_msgs.msg import Imu, Range
from std_msgs.msg import Float64MultiArray
from stonefish_ros2.srv import Respawn
from tank import Tank, filled, slab

from sub_sim.generate_robot import render_robot_scenario, true_frames
from sub_sim.ros import seconds, transform
from sub_sim.truth import EXACT, Errors

BOTTOM = 3.0  # [m]
TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
IMU, DVL = (VEHICLE.pose(f"{name}_link", "base_link_ned") for name in ("imu", "dvl"))


class Instruments(Tank):
    def __init__(self, domain: int):
        super().__init__(domain)
        self.imu = self.hear(Imu, "imu/data")
        self.velocities = self.hear(TwistWithCovarianceStamped, "dvl/velocity")
        self.altitudes = self.hear(Range, "altitude")
        self._thrusters = self.node.create_publisher(
            Float64MultiArray, "sim/thruster_setpoints", 10
        )
        self.until(lambda: self._thrusters.get_subscription_count() > 0)

    def push(self, thrust) -> None:
        self.tell(self._thrusters, Float64MultiArray(data=list(thrust)))

    def put(self, z: float, *rpy: float) -> None:
        x, y, zq, w = map(float, tft.quaternion_from_euler(*rpy))
        origin = Pose(position=Point(z=z), orientation=Quaternion(x=x, y=y, z=zq, w=w))
        self.call(Respawn, "/respawn_robot", Respawn.Request(name=VEHICLE.name, origin=origin))

    def with_truth(self, messages: list) -> list[tuple]:
        times = np.array([seconds(truth.header.stamp) for truth in self.truth])
        pairs = []
        for message in messages:
            off = np.abs(times - seconds(message.header.stamp))
            if off.min() < 0.003:
                truth = self.truth[off.argmin()]
                twist = truth.twist.twist
                attitude = transform(truth.pose.pose).M[:3, :3]
                pairs.append((message, attitude, vector(twist.linear), vector(twist.angular)))
        assert len(pairs) > 0.9 * len(messages) > 0
        return pairs


def thrust_to_turn_left() -> np.ndarray:
    layout = VEHICLE.thruster_layout()
    places, pushes = (
        np.reshape(layout[f"allocation.thruster_{what}"], (-1, 3))
        for what in ("positions", "directions")
    )
    hands = np.where(layout["allocation.thruster_reversed"], -1.0, 1.0)
    return 0.4 * hands * np.sign(np.cross(places, pushes)[:, 2].round(3))


def vector(v) -> np.ndarray:
    return np.array([v.x, v.y, v.z])


def attitude_of(imu: Imu) -> np.ndarray:
    return transform(Pose(orientation=imu.orientation)).M[:3, :3]


def leave_out_the_noise(robot: Path) -> None:
    tree = ET.parse(robot)
    for sensor in tree.getroot().iter("sensor"):
        for name in ("bias", "resolution", "latency"):
            for element in sensor.findall(name):
                sensor.remove(element)
        for element in sensor.findall("dropouts"):
            if element.get("exponential") != "false":
                sensor.remove(element)
        for noise in sensor.findall("noise"):
            for name in set(noise.keys()) - {"yaw_drift", "yaw_scale"}:
                noise.set(name, " ".join("0.0" for _ in noise.get(name).split()))
    tree.write(robot)


@contextlib.contextmanager
def simulated(
    folder: Path, errors: Errors = EXACT, noise: bool = False, seed: int = 0
) -> Iterator[Instruments]:
    robot = render_robot_scenario(VEHICLE, z=1.2, cameras=False, errors=errors)
    if not noise:
        leave_out_the_noise(robot)
    bottom = slab("bottom", (60.0, 60.0, 0.2), (0.0, 0.0, BOTTOM))
    with filled(Instruments, folder, robot, bottom, seed) as instruments:
        yield instruments


def test_the_imu_says_how_the_vehicle_lies_and_turns(tmp_path):
    chance = np.random.default_rng(1)
    to_imu = IMU.M[:3, :3].T
    with simulated(tmp_path) as sim:
        for _ in range(25):
            sim.put(1.2, *chance.uniform((-3.1, -1.4, -3.1), (3.1, 1.4, 3.1)))
            sim.push(chance.uniform(-1.0, 1.0, 8))
            sim.run(0.4)
        for imu, attitude, _, rates in sim.with_truth(sim.imu):
            said = attitude_of(imu)
            assert said == pytest.approx(TO_ENU @ attitude @ IMU.M[:3, :3], abs=2e-3)
            assert vector(imu.angular_velocity) == pytest.approx(to_imu @ rates, abs=1e-3)
        assert {imu.header.frame_id for imu in sim.imu} == {VEHICLE.devices["imu"].frame}

        sim.imu.clear()
        sim.push([0.0] * 8)
        for _ in range(15):
            sim.put(1.2, *chance.uniform((-3.1, -1.4, -3.1), (3.1, 1.4, 3.1)))
            sim.run(0.1)
        up = [attitude_of(imu).T @ (0.0, 0.0, 9.81) for imu in sim.imu]
        felt = [vector(imu.linear_acceleration) for imu in sim.imu]
        assert np.median(np.linalg.norm(np.subtract(felt, up), axis=1)) < 1.0


def test_what_the_gyro_gets_wrong_adds_up_in_the_heading(tmp_path):
    scale, drift = 0.02, 30.0  # [deg/min]
    by_itself = math.radians(drift) / 60.0 - 0.00005  # [rad/s], less the scenario's own
    left = thrust_to_turn_left()
    with simulated(tmp_path, Errors(gyro_scale=scale, gyro_drift=drift)) as sim:
        for thrust in (left, left, -left):
            sim.push(thrust)
            sim.run(8.0)
        times, off, turned, before = [], [], [], None
        for imu, attitude, _, rates in sim.with_truth(sim.imu):
            true = TO_ENU @ attitude @ IMU.M[:3, :3]
            said = attitude_of(imu)
            assert said[2] == pytest.approx(true[2], abs=2e-3), "it is tilted otherwise"
            yaw = math.atan2(true[1, 0], true[0, 0])
            times.append(seconds(imu.header.stamp))
            off.append(math.atan2(said[1, 0], said[0, 0]) - yaw)
            step = 0.0 if before is None else math.remainder(yaw - before, math.tau)
            turned.append((turned[-1] if turned else 0.0) + step)
            before = yaw

            true_rates = IMU.M[:3, :3].T @ rates
            wrong = scale * (true[2] @ true_rates) + by_itself
            said_rates = vector(imu.angular_velocity)
            assert said_rates == pytest.approx(true_rates + wrong * true[2], abs=1e-3)
        expected = scale * np.array(turned) + by_itself * np.subtract(times, times[0])
        assert max(turned) > 4.0 and max(turned) - turned[-1] > 1.0, "it hardly turned"
        assert np.unwrap(off) - off[0] == pytest.approx(expected, abs=5e-3)


def test_the_dvl_is_off_by_its_scale_and_its_mount(tmp_path):
    scale, turn = 0.05, 6.0
    errors = Errors(dvl_scale=scale, dvl_turn=turn)
    chance = np.random.default_rng(2)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    turned_back = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    assert true_frames(VEHICLE, errors)["dvl_link"].M[:3, :3] == pytest.approx(
        DVL.M[:3, :3] @ turned_back.T
    )
    with simulated(tmp_path, errors) as sim:
        for _ in range(6):
            sim.put(1.2, *chance.uniform((-0.2, -0.2, -3.1), (0.2, 0.2, 3.1)))
            sim.push(chance.uniform(-1.0, 1.0, 8))
            sim.run(1.5)
        for said, _, velocity, rates in sim.with_truth(sim.velocities):
            there = velocity + np.cross(rates, DVL.xyz)
            expected = (1.0 + scale) * (turned_back @ DVL.M[:3, :3].T @ there)
            assert vector(said.twist.twist.linear) == pytest.approx(expected, abs=0.02)
        assert np.ptp([vector(v.twist.twist.linear) for v in sim.velocities], axis=0).min() > 0.2

        heights = {seconds(altitude.header.stamp): altitude for altitude in sim.altitudes}
        assert set(heights) == {seconds(v.header.stamp) for v in sim.velocities}
        frames = {m.header.frame_id for m in (*sim.velocities, *sim.altitudes)}
        assert frames == {VEHICLE.devices["dvl"].frame}
        variances = {v.twist.covariance[k] for v in sim.velocities for k in (0, 7, 14)}
        assert variances == {1e-4}

        sim.push([0.0] * 8)
        sim.put(1.5, 0.0, 0.0, 0.0)
        sim.run(0.3)
        assert sim.altitudes[-1].range == pytest.approx(BOTTOM - 1.5 - DVL.xyz[2], abs=0.05)
        assert sim.altitudes[-1].min_range < 0.1 and sim.altitudes[-1].max_range > 10.0
        sim.put(1.5, math.pi, 0.0, 0.0)
        sim.run(0.1)
        before = len(sim.velocities), len(sim.altitudes)
        sim.run(0.5)
        assert (len(sim.velocities), len(sim.altitudes)) == before


def test_the_dvl_loses_the_bottom_now_and_then(tmp_path):
    def heard(seed: int, duration: float) -> np.ndarray:
        with simulated(tmp_path, Errors(dvl_gaps=12.0, dvl_gap=3.0), seed=seed) as sim:
            sim.run(duration)
            return np.array([seconds(velocity.header.stamp) for velocity in sim.velocities])

    silent = np.diff(heard(1, 100.0))
    gaps = silent[silent > 0.15]
    assert len(gaps) == pytest.approx(20, abs=8)
    # 31 readings each; now and then one follows the last at once
    at_once = (gaps - 0.1) / 3.1
    assert at_once == pytest.approx(at_once.round(), abs=0.02)
    assert np.median(at_once) == pytest.approx(1.0, abs=0.02)
    again, other = heard(1, 20.0), heard(2, 20.0)
    assert not np.array_equal(again, other)
    assert np.array_equal(again, heard(1, 20.0))


def test_they_say_how_sure_they_are(tmp_path):
    with simulated(tmp_path, noise=True) as sim:
        sim.run(20.0)
        errors = np.array(
            [
                vector(imu.angular_velocity) - IMU.M[:3, :3].T @ rates
                for imu, _, _, rates in sim.with_truth(sim.imu)
            ]
        )
        assert math.sqrt(sim.imu[-1].angular_velocity_covariance[0]) == pytest.approx(
            np.std(errors[:, 0]), rel=0.3
        )
        assert sim.imu[-1].orientation_covariance[8] == pytest.approx(0.002**2)
        assert min(v.twist.covariance[0] for v in sim.velocities) >= 1e-4
