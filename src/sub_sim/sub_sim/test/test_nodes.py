"""sim_perception, sim_referee and sim_hydrophones on fake odometry, without the simulator."""

import contextlib
import json
import math
import os
import re
import subprocess
import sys
import textwrap
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rclpy
import tf_transformations as tft
import yaml
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor, TimeoutException
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Range
from std_msgs.msg import Bool, Header, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

import sub_sim.conditions
import sub_sim.contacts
import sub_sim.hydrophones_node
import sub_sim.randomize_locs
import sub_vision.perception
from sub_acoustics.array import Array
from sub_acoustics.detector import Detector
from sub_acoustics.ros import block
from sub_acoustics.simulate import SECTIONS, SQUARE
from sub_acoustics_interfaces.msg import HydrophoneBlock, Ping
from sub_control_interfaces.msg import PoseReset
from sub_description.game import load_game
from sub_description.vehicle import Device, Transform, load_vehicle
from sub_mission_interfaces.msg import MissionStatus
from sub_sim.course_map import course_map
from sub_sim.hydrophones_node import SimHydrophones
from sub_sim.perception_node import SimPerception
from sub_sim.randomize_locs import nominal_truth
from sub_sim.referee_node import Estimates, SimReferee
from sub_sim.ros import LATCHED, sample
from sub_sim.truth import FLIP, Errors, at
from sub_vision_interfaces.msg import DetectionArray, Prop, PropArray

GAME = load_game()
VEHICLE = load_vehicle("marlin_v3")
TO_NED = VEHICLE.pose("base_link_ned")
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "OFF"


@pytest.fixture(autouse=True)
def in_the_source_tree(monkeypatch):
    package = Path(__file__).parents[1]
    shares = {"sub_sim": package, "sub_vision": package.parents[1] / "sub_vision" / "sub_vision"}
    for module in (
        sub_sim.conditions,
        sub_sim.contacts,
        sub_sim.randomize_locs,
        sub_vision.perception,
    ):
        monkeypatch.setattr(module, "get_package_share_directory", shares.get)


class Executor(SingleThreadedExecutor):
    def settle(self):
        """Runs callbacks until none is ready, so that no test depends on how fast the host is:
        within a process, what is published has arrived when publish() returns."""
        idle = False
        while not idle:
            idle = True
            with contextlib.suppress(TimeoutException):
                while True:
                    callback, *_ = self.wait_for_ready_callbacks(timeout_sec=0)
                    callback()
                    callback.result()  # raises what the callback raised
                    idle = False


class World:
    """Plays the simulator and the vehicle's own localisation, which is off by `drift` in odom."""

    def __init__(self, tmp_path, node_type, drift=(0.0, 0.0), parameters=None, **truth):
        self.truth = replace(nominal_truth("D1"), seed=1, **truth)
        self.places = self.truth.named(GAME)
        self.odom = self.truth.start_frame.inverse()  # the pool frame in odom
        self.drift = at(*drift)
        path = tmp_path / "truth.json"
        self.truth.save(path)
        given = {"truth_file": path, **(parameters or {})}
        arguments = [part for k, v in given.items() for part in ("-p", f"{k}:={v}")]
        rclpy.init(args=["--ros-args", *arguments])
        self.executor = Executor()
        self.node = rclpy.create_node("world")
        self.under_test = node_type()
        self.executor.add_node(self.node)
        self.executor.add_node(self.under_test)
        self.odometry = self.node.create_publisher(Odometry, "sim/odometry", 50)
        self.filtered = self.node.create_publisher(Odometry, "odometry/filtered", 10)
        self.tf = TransformBroadcaster(self.node)
        self.static = StaticTransformBroadcaster(self.node)
        self.static.sendTransform(
            [
                self.transform(VEHICLE.pose(f"{name}_optical"), 0.0, "base_link", f"{name}_optical")
                for name in ("front_camera", "down_camera")
            ]
        )
        self.time = 0.0
        self.pose = self.truth.start_frame @ at(0.0, 0.0, -0.31)
        self.meet()

    def listen(self, kind, topic, qos=10) -> list:
        heard = []
        self.node.create_subscription(kind, topic, heard.append, qos)
        self.meet()
        return heard

    def publisher(self, kind, topic, qos=LATCHED):
        publisher = self.node.create_publisher(kind, topic, qos)
        self.meet()

        def publish(msg):
            publisher.publish(msg)
            self.executor.settle()

        return publish

    def until(self, done, what, timeout=20.0):
        end = time.monotonic() + timeout
        while not done():
            assert time.monotonic() < end, what
            time.sleep(0.01)
            self.executor.settle()

    def meet(self):
        """Waits until the two nodes' publishers and subscriptions have found each other. What was
        latched before then may take a moment longer."""

        def met(one, other) -> bool:
            published = {p.topic_name for p in one.publishers}
            subscribed = {s.topic_name for s in other.subscriptions}
            return all(
                p.get_subscription_count() for p in one.publishers if p.topic_name in subscribed
            ) and all(
                s.get_publisher_count() for s in other.subscriptions if s.topic_name in published
            )

        nodes = (self.node, self.under_test)
        self.until(lambda: met(*nodes) and met(*nodes[::-1]), "the nodes did not find each other")
        self.executor.settle()

    def transform(self, pose: Transform, t, parent, child) -> TransformStamped:
        msg = TransformStamped()
        msg.header.stamp = Time(nanoseconds=round(t * 1e9)).to_msg()
        msg.header.frame_id, msg.child_frame_id = VEHICLE.frame(parent), VEHICLE.frame(child)
        x, y, z = pose.xyz
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = (
            x,
            y,
            z,
        )
        q = msg.transform.rotation
        q.x, q.y, q.z, q.w = tft.quaternion_from_matrix(pose.M)
        return msg

    def message(self, pose: Transform) -> Odometry:
        msg = Odometry()
        msg.header.stamp = Time(nanoseconds=round(self.time * 1e9)).to_msg()
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        p.x, p.y, p.z = pose.xyz
        q.x, q.y, q.z, q.w = tft.quaternion_from_matrix(pose.M)
        return msg

    @property
    def estimate(self) -> Transform:
        return self.drift @ self.odom @ self.pose

    def tick(self, pose):
        """50 Hz of simulated time."""
        self.time += 0.02
        self.pose = pose
        self.odometry.publish(self.message(Transform(FLIP @ pose.M @ TO_NED.M)))
        self.filtered.publish(self.message(self.estimate))
        self.tf.sendTransform(self.transform(self.estimate, self.time, "odom", "base_link"))
        self.executor.settle()

    def wait(self, seconds):
        for _ in range(round(seconds / 0.02)):
            self.tick(self.pose)

    def skip(self, seconds):
        """The same without what happens meanwhile."""
        self.time += seconds
        self.wait(0.1)

    def go(self, target, speed=1.0):
        start, there = np.array(self.pose.xyz), np.array(target.xyz)
        steps = max(1, round(np.linalg.norm(there - start) / speed / 0.02))
        for i in range(1, steps + 1):
            self.tick(at(*(start + i / steps * (there - start)), target.rpy[2]))

    def close(self):
        self.executor.shutdown()
        self.under_test.destroy_node()
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def world(tmp_path):
    worlds = []

    def make(node_type, **options) -> World:
        worlds.append(World(tmp_path, node_type, **options))
        return worlds[-1]

    yield make
    for each in worlds:
        each.close()


def props(message) -> dict[str, Prop]:
    return {prop.name: prop for prop in message.props}


def test_an_odometry_is_read_as_rclpy_reads_it():
    """Whatever the length of the frames' names, which come before the numbers."""
    message = Odometry()
    message.header.stamp = Time(nanoseconds=437_020_000_001).to_msg()
    p, q, w = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist.angular
    p.x, p.y, p.z, w.x, w.y, w.z = 1.5, -2.25, 3.125, 0.3, 0.0, -0.4
    q.x, q.y, q.z, q.w = tft.quaternion_from_euler(0.1, -0.2, 2.5)
    for length in range(9):
        message.header.frame_id, message.child_frame_id = "f" * length, "c" * (length // 2)
        t, pose, turning = sample(serialize_message(message))
        assert t == pytest.approx(437.020000001, abs=1e-9)
        assert pose.xyz == (1.5, -2.25, 3.125)
        assert pose.rpy == pytest.approx((0.1, -0.2, 2.5))
        assert turning == pytest.approx(0.5)


# sim_perception


def test_props_are_where_the_vehicle_believes_them(world):
    """Odometry that is off puts them off by as much: the mission is not given the ground truth."""
    sim = world(SimPerception, drift=(0.4, -0.2), parameters={"quality": "perfect"})
    heard = sim.listen(PropArray, "vision/props")
    front = sim.listen(DetectionArray, "vision/detections", qos_profile_sensor_data)
    down = sim.listen(DetectionArray, "vision/detections_down", qos_profile_sensor_data)
    gate = sim.places["gate"]
    sim.go(gate @ at(-2.6, 0.0, -0.8), speed=0.3)
    sim.wait(1.5)
    seen = props(heard[-1])
    x, y, z = (sim.drift @ sim.odom @ gate).xyz
    p = seen["gate"].pose.pose.position
    assert (p.x, p.y, p.z) == pytest.approx((x, y, z), abs=0.03)
    assert seen["gate"].header.frame_id == "marlin_v3/odom"
    assert seen["gate"].times_seen >= 5
    assert front[-1].header.frame_id == "marlin_v3/front_camera_optical"
    assert "gate" in {d.detection.results[0].hypothesis.class_id for d in front[-1].detections}
    # 8 Hz and 5 Hz of the simulated time, less the frames that the networks still work on
    assert len(front) == pytest.approx(8 * sim.time, abs=3)
    assert len(down) == pytest.approx(5 * sim.time, abs=3)


def test_a_pose_reset_forgets_or_carries_over(world):
    sim = world(SimPerception, parameters={"quality": "perfect"})
    heard = sim.listen(PropArray, "vision/props")
    publish = sim.publisher(PoseReset, "control/pose_reset")
    sim.go(sim.places["gate"] @ at(-2.6, 0.0, -0.8), speed=0.3)
    sim.wait(1.5)

    def reset(**values):
        msg = PoseReset(**values)
        msg.header.stamp = Time(nanoseconds=round(sim.time * 1e9)).to_msg()
        publish(msg)
        return props(heard[-1])

    before = props(heard[-1])["gate"].pose.pose.position
    after = reset(new_run=False, x=1.0, y=0.5, yaw=0.0)["gate"].pose.pose.position
    assert (after.x, after.y) == pytest.approx((before.x - 1.0, before.y - 0.5), abs=1e-6)
    assert reset(new_run=True) == {}


def test_the_start_heading_says_which_gate_is_ours(world):
    """As sub_vision takes it: the mission's if it has one, else the parameter's, which during a run
    is for the next."""
    sim = world(SimPerception, parameters={"start_heading": 2.0})
    told = []
    sim.under_test._perception.set_start_heading = told.append
    status = sim.publisher(MissionStatus, "mission/status")
    reset = sim.publisher(PoseReset, "control/pose_reset")

    def change(heading):
        assert sim.under_test.set_parameters([Parameter("start_heading", value=heading)])[0]
        return told[-1:]

    running, nobody_knows = MissionStatus.RUNNING, math.nan
    assert change(1.0) == [1.0]
    status(MissionStatus(state=running, start_heading=nobody_knows))
    assert change(0.5) == [1.0]
    status(MissionStatus(state=running, start_heading=0.25))
    assert told[-1] == 0.25
    status(MissionStatus(state=MissionStatus.WAITING, start_heading=3.0))  # the next release's
    assert told[-1] == 0.25
    reset(PoseReset(new_run=True))
    assert told[-1] == 0.5


def test_a_file_says_how_well_the_networks_do(world, tmp_path):
    (tmp_path / "ours.yaml").write_text("like: pool\nnetworks: {recall: 0.1}")
    sim = world(SimPerception, parameters={"conditions": tmp_path / "ours.yaml"})
    quality = sim.under_test._detector.quality
    assert (quality.recall, quality.front["opening"]) == (0.1, ((1.5, 0.14), (3.2, 0.58)))
    assert sim.under_test._looked_for["front"] >= {"gate", "opening"}  # what models.yaml knows
    assert "warning" not in sim.under_test._looked_for["down"]


def test_what_a_run_is_made_with_cannot_be_set_later(world):
    """Success would be a lie: nobody looks at it again."""
    sim = world(SimPerception)
    told = {"quality": "poor", "conditions": "dark", "course_map": "none", "front_rate": 1.0}
    for name, value in told.items():
        [result] = sim.under_test.set_parameters([Parameter(name, value=value)])
        assert not result.successful and "read-only" in result.reason, name


@pytest.mark.parametrize("turned", [0.0, 2.0])
def test_a_camera_that_is_not_as_described_puts_props_beside_where_they_are(world, turned):
    """What the vehicle's description says of the cameras is all that perception knows of them."""
    sim = world(SimPerception, parameters={"quality": "perfect"}, errors=Errors(front_y=turned))
    heard = sim.listen(PropArray, "vision/props")
    opening = sim.places["opening_SURVEY_large"]
    sim.go(opening @ at(-3.0, 0.0), speed=50.0)
    sim.go(opening @ at(-1.7, 0.0), speed=0.5)
    sim.wait(1.5)
    p = props(heard[-1])["opening_SURVEY_large"].pose.pose.position
    _, left, _ = (sim.estimate.inverse() @ at(p.x, p.y, p.z)).xyz
    from_lens = 1.7 - VEHICLE.pose("front_camera_link").xyz[0]
    assert left == pytest.approx(math.tan(math.radians(turned)) * from_lens, abs=0.012)


def test_a_late_stamp_puts_props_where_they_were(world):
    """The vehicle has gone on by the time that a frame says it was taken."""
    sim = world(SimPerception, parameters={"quality": "perfect"}, errors=Errors(front_late=0.4))
    heard = sim.listen(PropArray, "vision/props")
    gate = sim.places["gate"]
    sim.go(gate @ at(-4.0, 0.0, -0.8), speed=50.0)
    sim.wait(1.0)
    seen = []
    see = sim.under_test._detector.detect
    sim.under_test._detector.detect = lambda camera, pose, *rest: (
        seen.append((camera.name, sim.pose.xyz[1] - pose.xyz[1])) or see(camera, pose, *rest)
    )
    sim.go(gate @ at(-2.5, 0.0, -0.8), speed=0.5)
    late = {
        name: [abs(by) for camera, by in seen[-8:] if camera == name] for name in ("front", "down")
    }
    assert late["front"] == pytest.approx([0.2] * len(late["front"]), abs=0.011)
    assert late["down"] == pytest.approx([0.0] * len(late["down"]), abs=1e-9)
    assert heard


def test_with_rendered_cameras_detections_are_of_their_images(world):
    """Same stamps, or a viewer draws the boxes on later images. An image is taken between two
    samples of the vehicle's pose."""
    sim = world(SimPerception, parameters={"quality": "perfect", "rendered": "true"})
    found = sim.listen(DetectionArray, "vision/detections", qos_profile_sensor_data)
    image = sim.publisher(CameraInfo, "front_camera/camera_info", qos_profile_sensor_data)
    looked = []
    see = sim.under_test._detector.detect
    sim.under_test._detector.detect = lambda camera, pose, *rest: (
        looked.append(pose.xyz[0]) or see(camera, pose, *rest)
    )
    sim.wait(0.1)
    stamps, places, start = [], [], sim.pose.xyz
    for i in range(1, 26):
        x = start[0] + 0.02 * i
        stamp = Time(nanoseconds=round((sim.time + 0.005) * 1e9)).to_msg()
        image(CameraInfo(header=Header(stamp=stamp)))
        stamps.append(stamp)
        places.append(x - 0.015)  # a quarter of the way to the next sample
        sim.tick(at(x, *start[1:], sim.pose.rpy[2]))
    sim.wait(1.0)
    assert 3 <= len(found) == len(looked) <= 5  # 8 Hz of the images' 50
    at_images = [stamps.index(message.header.stamp) for message in found]
    assert looked == pytest.approx([places[i] for i in at_images], abs=1e-6)


def test_props_become_unsure_while_the_dvl_is_silent(world, tmp_path):
    (tmp_path / "map.yaml").write_text(yaml.safe_dump(course_map("D1")))
    told = {"networks": "nothing", "course_map": str(tmp_path / "map.yaml"), "start_heading": 0.0}
    sim = world(SimPerception, parameters=told)
    heard = sim.listen(PropArray, "vision/props")
    altitude = sim.publisher(Range, "altitude", qos_profile_sensor_data)

    def variance() -> float:
        return next(p for p in heard[-1].props if p.name == "octagon").pose.covariance[0]

    def measured(seconds: float) -> None:
        for _ in range(round(seconds / 0.2)):
            altitude(Range(header=sim.message(sim.pose).header))
            sim.wait(0.2)

    measured(1.0)
    before = variance()
    measured(4.0)
    known = variance()
    sim.wait(4.0)
    assert variance() - known > 10 * (known - before)


def test_props_keep_coming_with_nothing_in_view(world):
    sim = world(SimPerception)
    heard = sim.listen(PropArray, "vision/props")
    sim.wait(4.0)
    assert len(heard) >= 8


@pytest.mark.parametrize(
    "parameters, message",
    [
        ({"quality": "best"}, "quality must be one of perfect, good, poor, measured"),
        ({"networks": "some"}, "networks must be one of all, configured, nothing"),
        ({"conditions": "poll"}, "there are no conditions 'poll'"),
        ({"down_rate": 0.0}, "down_rate must be positive"),
    ],
)
def test_a_wrong_parameter_is_named(world, parameters, message):
    try:
        with pytest.raises(ValueError, match=message):
            world(SimPerception, parameters=parameters)
    finally:
        rclpy.shutdown()


# sim_referee


def test_the_referee_scores_and_explains(world, tmp_path, monkeypatch):
    monkeypatch.setattr(sub_sim.referee_node, "SAVE_PERIOD", 0.0)
    sim = world(
        SimReferee,
        drift=(0.1, 0.0),
        parameters={"output_dir": tmp_path / "score", "role": "SURVEY"},
        coin_flip="heads",
    )
    scores = sim.listen(String, "sim/score", LATCHED)
    kill = sim.publisher(Bool, "kill_switch")
    status = sim.publisher(MissionStatus, "mission/status")
    see = sim.publisher(PropArray, "vision/props", 10)
    reset = sim.publisher(PoseReset, "control/pose_reset")
    kill(Bool(data=True))
    sim.drift = at(0.0, 0.0)  # at the reset odometry is right
    reset(PoseReset(new_run=True))
    sim.wait(0.5)
    kill(Bool(data=False))
    status(MissionStatus(state=MissionStatus.RUNNING))
    sim.wait(0.5)
    sim.drift = at(0.0, 0.1)  # then it drifts to the left
    # The mission has the gate 5 cm further from itself than it is
    gate = Prop(name="gate", times_seen=42)
    x, y, z = (sim.drift @ sim.odom @ sim.places["gate"] @ at(0.05, 0.0)).xyz
    p = gate.pose.pose.position
    p.x, p.y, p.z = x, y, z
    gate.pose.pose.orientation.w = 1.0
    see(PropArray(props=[gate]))
    lane = sim.places["gate"]
    sim.go(lane @ at(-2.0, 0.74, -1.0))
    sim.go(lane @ at(1.5, 0.74, -1.0))
    score = json.loads(scores[-1].data)
    assert (score["score"], score["tasks"]) == (550, {"gate": 550})
    passed = next(e for e in score["events"] if "through the gate's left side" in e["what"])
    assert passed["off"]["position"] == pytest.approx([0.0, 0.1, 0.0], abs=0.02)
    assert passed["off"]["prop"] == pytest.approx([0.05, 0.0, 0.0], abs=0.02)
    assert passed["off"]["seen"] == 42

    file = tmp_path / "score" / "score.json"
    assert json.loads(file.read_text())["state"] == "running"
    status(MissionStatus(state=MissionStatus.SUCCEEDED))
    sim.wait(6.0)
    saved = json.loads(file.read_text())
    assert (saved["state"], saved["ended"], saved["score"]) == ("over", "mission finished", 550)
    assert saved["clock"] == pytest.approx(sim.time)  # it is alive

    kill(Bool(data=True))
    kill(Bool(data=False))
    sim.wait(0.5)
    saved = json.loads(file.read_text())
    assert (saved["run"], saved["state"], saved["score"]) == (2, "running", 0)
    assert [run["score"] for run in saved["earlier"]] == [550]


def test_the_referee_follows_a_change_of_role(world):
    sim = world(SimReferee, parameters={"role": "SURVEY"})
    scores = sim.listen(String, "sim/score", LATCHED)
    kill = sim.publisher(Bool, "kill_switch")
    status = sim.publisher(MissionStatus, "mission/status")

    def played():
        kill(Bool(data=False))
        sim.wait(0.5)
        return json.loads(scores[-1].data)["role"]

    kill(Bool(data=True))
    assert played() == "SURVEY"
    # What run_config says during a run is for the next release
    status(MissionStatus(state=MissionStatus.WAITING, role="SEARCH"))
    sim.wait(0.5)
    assert json.loads(scores[-1].data)["role"] == "SURVEY"
    kill(Bool(data=True))
    assert played() == "SEARCH"


def running(world, **options):
    """A run with a mission, one second old, and what publishes mission/status."""
    sim = world(SimReferee, **options)
    scores = sim.listen(String, "sim/score", LATCHED)
    status = sim.publisher(MissionStatus, "mission/status")
    sim.publisher(Bool, "kill_switch")(Bool(data=False))
    sim.wait(0.2)
    status(MissionStatus(state=MissionStatus.RUNNING))
    sim.wait(0.8)
    return sim, status, lambda: json.loads(scores[-1].data)


@pytest.mark.parametrize(
    "state, ended",
    [
        (MissionStatus.SUCCEEDED, "mission finished"),
        (MissionStatus.FAILED, "mission failed"),
        (None, "the mission fell silent"),
    ],
)
def test_how_the_mission_ended(world, state, ended):
    sim, status, score = running(world)
    if state is not None:
        status(MissionStatus(state=state))
    else:
        sim.skip(20.0)  # the supervisor may still replace one that hangs
        assert score()["state"] == "running"
        sim.skip(11.0)
    sim.skip(4.0)
    assert score()["state"] == "running"  # a marker may still be falling
    sim.skip(2.0)
    assert (score()["state"], score()["ended"]) == ("over", ended)


def test_it_says_in_which_task_a_run_was_cut_short(world):
    sim, status, score = running(world)
    status(MissionStatus(state=MissionStatus.RUNNING, task="slalom"))
    kill = sim.publisher(Bool, "kill_switch")
    kill(Bool(data=True))
    sim.wait(0.1)
    status(MissionStatus(state=MissionStatus.STOPPED))
    assert score()["ended"] == "killed during slalom"
    kill(Bool(data=False))
    sim.wait(0.1)
    kill(Bool(data=True))
    sim.wait(0.1)
    assert score()["ended"] == "killed"


def test_what_holds_the_vehicle_is_said_loudly(world, capfd):
    """While it does, for whoever watches, and once more below the score."""
    sim, status, score = running(world, conditions="pool", errors=Errors(bearing=7.5))
    row = sim.places["slalom_2"]
    sim.go(row @ at(-0.51, 0.35), speed=2.0)  # a side of its frame at the red pole
    sim.wait(11.0)
    said = capfd.readouterr().err
    assert re.search(r"\[WARN\].*HELD by slalom_2 for 10 s now", said)
    sim.go(row @ at(-1.5, 0.35))
    sim.wait(1.5)
    status(MissionStatus(state=MissionStatus.SUCCEEDED))
    sim.wait(6.0)
    said = capfd.readouterr().err
    assert re.search(r"^touched (.*, )?slalom_2 11(\.\d)? s$", said, re.MULTILINE)
    assert re.search(r"^HELD by slalom_2 for 11(\.\d)? s$", said, re.MULTILINE)
    assert re.search(r"^pool: bearing 7.5$", said, re.MULTILINE)
    assert score()["held"] == {"slalom_2": pytest.approx(11.0, abs=0.3)}
    assert (score()["conditions"], score()["errors"]["bearing"]) == ("pool", 7.5)


def test_a_mission_that_is_started_again_goes_on(world):
    sim, status, score = running(world)
    status(MissionStatus(state=MissionStatus.STOPPED))
    sim.skip(10.0)
    status(MissionStatus(state=MissionStatus.RUNNING))
    sim.skip(10.0)
    assert (score()["run"], score()["state"]) == (1, "running")


def test_the_last_missions_silence_does_not_end_the_next_run(world):
    sim, _, score = running(world)
    kill = sim.publisher(Bool, "kill_switch")
    kill(Bool(data=True))
    kill(Bool(data=False))
    sim.skip(20.0)  # for the next mission to start on a busy computer
    sim.skip(20.0)
    assert (score()["run"], score()["state"]) == (2, "running")


def test_a_release_before_the_first_odometry(world):
    """The clock need not start at zero, and the run does with what is seen of it."""
    sim = world(SimReferee)
    scores = sim.listen(String, "sim/score", LATCHED)
    sim.publisher(Bool, "kill_switch")(Bool(data=False))
    sim.skip(5000.0)
    sim.wait(0.9)
    sim.publisher(Bool, "kill_switch")(Bool(data=True))
    sim.wait(0.1)
    score = json.loads(scores[-1].data)
    assert (score["ended"], score["time"]) == ("killed", pytest.approx(1.0, abs=0.05))


def test_a_pose_reset_during_a_run_takes_its_error_along(world):
    """The origin it gives is in the old frame, whose drift goes on in the new one: the vehicle's
    true place is no part of it."""
    sim, _, score = running(world)
    reset = sim.publisher(PoseReset, "control/pose_reset")
    sim.drift = at(0.3, 0.0, 0.0, 0.05)
    sim.go(sim.places["gate"] @ at(-1.0, 0.74, -1.0))

    def errors() -> dict:
        return sim.under_test._estimates.errors(None, None)

    before = errors()
    assert math.hypot(*before["position"][:2]) == pytest.approx(0.3, abs=0.2)
    assert before["heading"] == pytest.approx(math.degrees(0.05), abs=0.1)
    for new_origin in (sim.estimate, at(0.0, 0.0)):  # reset_pose; sub_control crashed
        x, y, _ = new_origin.xyz
        origin = at(x, y, 0.0, new_origin.rpy[2])
        message = PoseReset(new_run=False, x=x, y=y, yaw=origin.rpy[2])
        message.header.stamp = Time(nanoseconds=round(sim.time * 1e9)).to_msg()
        sim.drift = origin.inverse() @ sim.drift
        reset(message)
        assert errors() == {}  # nothing is known in the new frame yet
        sim.wait(0.5)
        after = errors()
        assert after["position"] == pytest.approx(before["position"], abs=0.01)
        assert after["heading"] == pytest.approx(before["heading"], abs=0.1)
    assert score()["state"] == "running"


def test_the_crate_meant_is_the_nearer_of_a_roles_two():
    """Without a course map vision may have them the other way round."""
    crates = {"bin_SURVEY_1": at(0.0, 1.0, -1.5), "bin_SURVEY_2": at(0.0, -1.0, -1.5)}
    known = Estimates()
    known.truth(1.0, at(5.0, 0.0, -0.6))
    known.estimate(1.0, at(0.0, 0.0, -0.6))
    for name, y, seen in (("bin_SURVEY_1", -0.98, 7), ("bin_SURVEY_2", 1.03, 9)):
        known.props[name] = Prop(name=name, times_seen=seen)
        p = known.props[name].pose.pose.position
        p.x, p.y, p.z = -5.0, y, -1.5
    errors = known.errors("bin_SURVEY_1", crates["bin_SURVEY_1"])
    assert (errors["prop"], errors["seen"]) == (pytest.approx([0.0, 0.03, 0.0]), 9)
    assert "prop" not in known.errors("gate", crates["bin_SURVEY_1"])


def test_the_team_lead_may_have_the_pinger_switched(world):
    sim, _, score = running(world, pinger="torpedo_board")
    heard = sim.listen(String, "sim/pinger", LATCHED)
    sim.until(lambda: heard, "no pinger is latched")
    assert [m.data for m in heard] == ["torpedo_board"]
    [result] = sim.under_test.set_parameters([Parameter("pinger", value="gate")])
    assert not result.successful and "pinger must be one of off, torpedo_board" in result.reason
    [result] = sim.under_test.set_parameters([Parameter("pinger", value="octagon")])
    assert result.successful
    sim.wait(0.1)
    assert [m.data for m in heard] == ["torpedo_board", "octagon"]
    assert score()["pinger"] == "octagon"


def test_the_next_run_may_have_another_role(world):
    sim, _, score = running(world)
    [result] = sim.under_test.set_parameters([Parameter("role", value="BOTH")])
    assert not result.successful and "role must be one of SURVEY, SEARCH" in result.reason
    [result] = sim.under_test.set_parameters([Parameter("role", value="SEARCH")])
    assert result.successful
    kill = sim.publisher(Bool, "kill_switch")
    kill(Bool(data=True))
    kill(Bool(data=False))
    sim.wait(0.1)
    assert (score()["run"], score()["role"]) == (2, "SEARCH")


# sim_hydrophones


def bearing_error(sim, directions, task) -> float:
    """Of the median ping [deg], which some that are far out do not spoil."""
    x, y, _ = (sim.pose.inverse() @ sim.truth.pinger_poses()[task]).xyz
    true = math.atan2(y, x)
    errors = [math.remainder(math.atan2(y, x) - true, math.tau) for x, y in directions]
    return abs(math.degrees(np.median(errors)))


def test_pings_come_from_the_pinger_that_is_on(world):
    sim = world(SimHydrophones, pinger="torpedo_board", parameters={"samples": False})
    pings = sim.listen(Ping, "acoustics/ping")
    switch = sim.publisher(String, "sim/pinger")
    middle = at(17.0, 0.0, -1.0, 0.7)
    sim.go(middle, speed=50.0)

    def bearings_since() -> list[tuple[float, float]]:
        pings.clear()
        sim.wait(14.0)
        assert len(pings) >= 4
        assert pings[0].header.frame_id == "marlin_v3/base_link"
        assert pings[0].frequency == pytest.approx(35000, abs=100)  # course D's
        return [(p.direction.x, p.direction.y) for p in pings]

    assert bearing_error(sim, bearings_since(), "torpedo_board") < 12
    switch(String(data="octagon"))
    assert bearing_error(sim, bearings_since(), "octagon") < 12
    switch(String(data="off"))
    sim.wait(2.0)
    pings.clear()
    sim.wait(5.0)
    assert pings == []


@pytest.mark.parametrize("fitted", [False, True])
def test_sub_acoustics_finds_the_pinger_in_the_samples(world, monkeypatch, fitted):
    """With the array that the vehicle's description has, if it has one: ping_detector gets that
    one's positions too."""
    positions = SQUARE
    if fitted:
        positions = tuple((-1.2 * y, 1.2 * x, z) for x, y, z in SQUARE)
        array = Device(VEHICLE.frame("base_link"), positions=positions)
        vehicle = replace(VEHICLE, devices={**VEHICLE.devices, "hydrophones": array})
        monkeypatch.setattr(sub_sim.hydrophones_node, "load_vehicle", lambda _: vehicle)
    sim = world(SimHydrophones, pinger="octagon")
    blocks = sim.listen(HydrophoneBlock, "hydrophones/samples")
    sim.go(at(17.0, 0.0, -1.0, 0.7), speed=50.0)
    sim.wait(9.0)
    detector = Detector(Array(positions), SECTIONS["D"][0])
    pings = [ping for message in blocks for ping in detector.push(block(message))]
    assert detector.gaps == 0
    assert len(pings) >= 3
    assert bearing_error(sim, [ping.direction[:2] for ping in pings], "octagon") < 15
    assert blocks[-1].header.frame_id == "marlin_v3/base_link"


# What they have in common


def test_a_signal_ends_a_node_between_two_messages():
    """Not in the middle of one: Python's own handler would raise KeyboardInterrupt wherever it is,
    in rclpy too, which makes another error of it."""
    code = """
        import os, signal, sys, time
        from rclpy.node import Node
        from std_msgs.msg import String
        from sub_sim.ros import spin

        class Busy(Node):
            def __init__(self):
                super().__init__("busy")
                self.out = self.create_publisher(String, "topic", 10)
                self.create_subscription(String, "topic", self.on_message, 10)
                self.create_timer(0.1, lambda: self.out.publish(String()))

            def on_message(self, _):
                os.kill(os.getpid(), getattr(signal, sys.argv[1]))
                time.sleep(0.2)
                print("done with the message", flush=True)

        spin(Busy)
        print("ended", flush=True)
    """
    for how in ("SIGINT", "SIGTERM"):
        command = [sys.executable, "-c", textwrap.dedent(code), how]
        ended = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert (ended.returncode, ended.stderr) == (0, ""), how
        # Fast DDS may have said something of its own before that, about another process's memory
        assert "done with the message" in ended.stdout.splitlines()
        assert ended.stdout.splitlines()[-1] == "ended"
