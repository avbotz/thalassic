"""The node around stand-ins for the networks and Perception."""

import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import (
    Parameter,
    parameter_dict_from_yaml_file,
    parameter_value_to_python,
)
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Range
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from sub_control_interfaces.msg import PoseReset
from sub_description.domain import own_domain
from sub_mission_interfaces.msg import MissionStatus
from sub_vision import vision_node
from sub_vision.course import CourseMap
from sub_vision.detection import Detection
from sub_vision.detector import Class
from sub_vision.models import Config, Spec
from sub_vision.perception import Perception
from sub_vision.vision_node import LATCHED, VisionNode
from sub_vision_interfaces.msg import DetectionArray, Focus, PropArray

OPTICAL = {"front": "sub/front_camera_optical", "down": "sub/down_camera_optical"}
SIZE = (64, 48)
SECOND = 1_000_000_000


class FakeNetwork:
    """Finds a fire in every image, once ``go`` lets it, or fails."""

    def __init__(self, spec, _model_dir, _device, _options, _log):
        if spec.file == "missing.onnx":
            raise FileNotFoundError("Missing ONNX model: missing.onnx")
        self.spec, self.name = spec, spec.file.removesuffix(".onnx")
        self.provider, self.input_size, self.cost, self.seconds = "fake", (64, 64), 0.001, [0.001]
        self.problem, self.degraded, self.error, self.failures = "", False, "", 0
        self.go, self.looking, self.fail, self.closed = (
            threading.Event(),
            threading.Event(),
            None,
            False,
        )
        self.go.set()

    def infer(self, _picture):
        self.looking.set()
        assert self.go.wait(10.0)
        if self.fail:
            raise self.fail
        return [Detection("fire", 0.9, np.array([10.0, 12.0, 20.0, 30.0]))]

    def close(self):
        self.closed = True


class FakePerception:
    def __init__(self, _game, course_map=None, gate_within=0.0):
        self.map, self.floor, self.fail, self.skipped = course_map, None, None, {"view": 2}
        self.gate_within, self.heading, self.map_refuted = gate_within, None, False
        self.map_doubt = ""
        self.frames, self.resets = [], []

    def heard_dvl(self, stamp):
        self.dvl = stamp

    def set_start_heading(self, heading):
        self.heading = heading

    def process(self, view, detections, image=None, looked_for=None):
        if self.fail:
            raise self.fail
        self.frames.append(
            SimpleNamespace(view=view, detections=detections, image=image, looked_for=looked_for)
        )
        pose = np.array([5.0, 0.0, -1.0, 0.0])
        return [
            SimpleNamespace(name="gate", pose=pose, covariance=np.eye(4) * 0.01, detections=(0,))
        ]

    def props(self, stamp=None):
        assert stamp is None or abs(stamp - time.time()) < 5.0
        return [
            SimpleNamespace(
                name="gate", id=3, pose=np.array([5.0, 1.0, -0.2, 0.5]), covariance=np.eye(4) * 0.01,
                times_seen=len(self.frames), labels={"left_panel": "SURVEY"}, stamp=12.5,
            )
        ]  # fmt: skip

    def reset(self, new_origin):
        self.resets.append(new_origin)
        self.frames.clear()

    def course_map(self):
        return {"sigma": 0.3, "props": {"slalom_1": {"x": 3.0, "y": 0.0, "z": -1.2, "yaw": 0.0}}}


@pytest.fixture(scope="module", autouse=True)
def ros():
    with own_domain() as domain, pytest.MonkeyPatch.context() as patch:
        patch.setenv("ROS_DOMAIN_ID", str(domain))
        rclpy.init()
        yield
        rclpy.shutdown()


@pytest.fixture
def make(monkeypatch, tmp_path):
    """Makes a node in namespace sub, whose networks and Perception are stand-ins."""
    fire = (Class("fire", "fire", 0.5),)
    networks = (Spec("both.onnx", ("front", "down"), fire), Spec("missing.onnx", ("front",), fire))
    monkeypatch.setattr(vision_node, "Network", FakeNetwork)
    monkeypatch.setattr(vision_node, "Perception", FakePerception)
    monkeypatch.setattr(vision_node.Config, "load", lambda _: Config(networks, {}))
    monkeypatch.setattr(vision_node.tempfile, "tempdir", str(tmp_path))
    nodes = []

    def make(capture=True, **parameters):
        settings = {
            "maps_dir": str(tmp_path / "maps"),
            "networks": "models.yaml",
            "front_camera.horizontal_fov": 70.4,
            **parameters,
        }
        overrides = [Parameter(name, value=value) for name, value in settings.items()]
        node = VisionNode(namespace="sub", parameter_overrides=overrides)
        nodes.append(node)
        if not capture:
            return node
        node.sent = SimpleNamespace(props=[], detections=[], detections_down=[])
        node._props_pub = SimpleNamespace(publish=node.sent.props.append)
        node._detections_pub = {
            "front": SimpleNamespace(publish=node.sent.detections.append),
            "down": SimpleNamespace(publish=node.sent.detections_down.append),
        }
        return node

    yield make
    for node in nodes:
        for network in node._networks:
            network.go.set()
        node.destroy_node()


def now(node) -> Time:
    return node.get_clock().now()


def image(stamp: Time, camera="front") -> Image:
    pixels = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    message = Image(
        height=SIZE[1], width=SIZE[0], encoding="rgb8", step=3 * SIZE[0], data=pixels.tobytes()
    )
    message.header.stamp, message.header.frame_id = stamp.to_msg(), OPTICAL[camera]
    return message


def transform(stamp: Time, x: float, camera="front") -> TransformStamped:
    """The camera looks along odom's x from x, 0.5, -1."""
    message = TransformStamped()
    message.header.stamp, message.header.frame_id = stamp.to_msg(), "sub/odom"
    message.child_frame_id = OPTICAL[camera]
    message.transform.translation.x = x
    message.transform.translation.y, message.transform.translation.z = 0.5, -1.0
    q = message.transform.rotation
    q.x, q.y, q.z, q.w = -0.5, 0.5, -0.5, 0.5
    return message


def odometry(node, stamp: Time, camera="front") -> None:
    """From a second before ``stamp`` to it, x growing by 1 m/s to 2 m."""
    node._tf.set_transform(transform(stamp - Duration(seconds=1.0), 1.0, camera), "test")
    node._tf.set_transform(transform(stamp, 2.0, camera), "test")


def show(node, stamp: Time | None = None, camera="front") -> None:
    node._on_frame(node._cameras[camera], image(stamp or now(node), camera))


def until(condition, seconds=5.0) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.005)


def ready(node, focal=100.0) -> None:
    for camera in node._cameras.values():
        k = [focal, 0.0, 32.0, 0.0, focal, 24.0, 0.0, 0.0, 1.0]
        camera.info = CameraInfo(
            width=SIZE[0], height=SIZE[1], distortion_model="plumb_bob", k=k, d=[0.0] * 5
        )


def see(node, camera="front") -> None:
    """A frame that is processed."""
    frames = node._cameras[camera].processed
    stamp = now(node)
    odometry(node, stamp, camera)
    show(node, stamp, camera)
    until(lambda: node._cameras[camera].processed > frames)


def test_a_frame_becomes_detections_and_props(make):
    node = make()
    ready(node)
    stamp = now(node)
    odometry(node, stamp)
    show(node, stamp - Duration(seconds=0.25))
    until(lambda: node.sent.props)

    [frame] = node._perception.frames
    assert (
        frame.view.camera == "front"
        and frame.view.size == SIZE
        and frame.view.matrix[0, 0] == 100.0
    )
    np.testing.assert_allclose(frame.view.position, [1.75, 0.5, -1.0], atol=1e-6)
    np.testing.assert_allclose(frame.view.rotation @ [0, 0, 1], [1, 0, 0], atol=1e-6)
    assert frame.view.stamp == pytest.approx(stamp.nanoseconds * 1e-9 - 0.25)
    assert frame.looked_for == {"fire"} and frame.image.shape == (48, 64, 3)

    [sent] = node.sent.detections
    assert Time.from_msg(sent.header.stamp) == stamp - Duration(seconds=0.25)
    [found] = sent.detections
    assert found.detection.results[0].hypothesis.class_id == "fire"
    assert (found.detection.bbox.center.position.x, found.detection.bbox.size_y) == (15.0, 18.0)
    # 5 m along odom's x is 3.25 m ahead of the camera, and 0.5 m to its right
    at = found.pose.pose.position
    assert found.pose_valid and (at.x, at.y, at.z) == pytest.approx((0.5, 0.0, 3.25))

    [prop] = node.sent.props[-1].props
    assert (prop.name, prop.id, prop.times_seen, prop.header.frame_id) == ("gate", 3, 1, "sub/odom")
    assert prop.pose.pose.orientation.z == pytest.approx(np.sin(0.25))
    assert (
        prop.pose.covariance[0] == prop.pose.covariance[35] == 0.01
        and prop.pose.covariance[21] == 0.0
    )
    assert [(label.key, label.value) for label in prop.labels] == [("left_panel", "SURVEY")]


def test_each_camera_has_its_detections(make):
    node = make()
    ready(node)
    see(node, "down")
    [sent] = node.sent.detections_down
    assert sent.header.frame_id == OPTICAL["down"] and not node.sent.detections
    assert node._perception.frames[0].view.camera == "down"


def test_the_cameras_take_turns_when_both_have_frames(make):
    node = make()
    ready(node)
    node._stopping = True  # the worker, to take its place
    node._worker.join()
    node._stopping = False
    order = []
    for _ in range(4):
        stamp = now(node)
        for camera in ("down", "front"):
            odometry(node, stamp, camera)
            show(node, stamp, camera)
        order += [node._next()[0].name]
    assert order == ["front", "down", "front", "down"]


def test_a_frame_waits_for_odometry(make):
    node = make()
    ready(node)
    stamp = now(node)
    odometry(node, stamp - Duration(seconds=0.1))
    show(node, stamp)
    time.sleep(0.1)
    assert not node._perception.frames
    odometry(node, stamp)
    until(lambda: node._perception.frames)


def test_frames_without_odometry_are_dropped_and_reported(make):
    node = make()
    ready(node)
    front = node._cameras["front"]
    show(node)
    until(lambda: front.dropped["no pose"] == 1)
    front.appeared -= 10.0
    front.last_received = time.monotonic()
    status = report(node, "front_camera")
    assert status.level == DiagnosticStatus.ERROR and "no pose" in status.message


def report(node, name) -> DiagnosticStatusWrapper:
    """What /diagnostics says about it."""
    [task] = [task for task in node._diagnostics.tasks if task.name == name]
    return task.run(DiagnosticStatusWrapper())


def test_no_callback_waits_for_a_network(make):
    node = make()
    ready(node)
    [network] = node._networks
    network.go.clear()
    stamp = now(node)
    odometry(node, stamp)
    show(node, stamp)
    assert network.looking.wait(5.0)
    began = time.monotonic()
    for _ in range(10):
        show(node)
        node._on_focus(Focus(props=["bin_*"]))
        node._on_pose_reset(PoseReset(new_run=True))
        node._last_props = 0.0
        node._on_timer()
    assert time.monotonic() - began < 1.0
    assert len(node.sent.props) == 20


def test_a_driver_that_never_returns_ends_it(make, monkeypatch):
    """Launch starts it anew: blind for a minute, and not for the rest of the run."""
    ended = []
    monkeypatch.setattr(vision_node.os, "_exit", ended.append)
    node = make()
    ready(node)
    see(node)
    [network] = node._networks
    network.go.clear()
    network.looking.clear()
    stamp = now(node)
    odometry(node, stamp)
    show(node, stamp)
    assert network.looking.wait(5.0)
    node._on_timer()
    assert not ended
    monkeypatch.setattr(vision_node, "STUCK_AFTER", 0.0)
    node._on_timer()
    assert ended == [1]
    network.go.set()
    until(lambda: node._cameras["front"].processed == 2)
    until(lambda: node._looking_since == float("inf"))
    node._on_timer()  # nor does one that waits for frames
    assert ended == [1]


@pytest.mark.parametrize("new_run", [True, False])
def test_a_pose_reset_voids_the_frame_being_looked_at(make, new_run):
    node = make()
    ready(node)
    [network] = node._networks
    network.go.clear()
    stamp = now(node)
    odometry(node, stamp)
    show(node, stamp)
    assert network.looking.wait(5.0)
    before = node._perception
    reset = PoseReset(new_run=new_run, x=1.0, y=2.0, yaw=0.5)
    reset.header.stamp = now(node).to_msg()
    node._on_pose_reset(reset)
    assert before.resets == ([] if new_run else [(1.0, 2.0, 0.5)])
    assert (node._perception is not before) == new_run
    network.go.set()
    dropped = node._cameras["front"].dropped
    until(lambda: dropped["before the pose reset"] == 1)
    assert not node._perception.frames and not node.sent.detections
    network.looking.clear()
    show(node, stamp)  # one that was taken before it and comes late
    until(lambda: dropped["before the pose reset"] == 2)
    # Nor does one mean anything that was taken as odometry jumped
    during = Time.from_msg(reset.header.stamp) + Duration(seconds=0.05)
    odometry(node, during)
    show(node, during)
    until(lambda: dropped["before the pose reset"] == 3)
    assert not network.looking.is_set()
    time.sleep(0.15)
    see(node)
    assert len(node._perception.frames) == 1


def test_failures_cost_a_frame_and_not_the_thread(make):
    node = make()
    ready(node)
    front, [network] = node._cameras["front"], node._networks
    network.fail = RuntimeError("CUDA error 999")
    stamp = now(node)
    odometry(node, stamp)
    show(node, stamp)
    until(lambda: front.dropped["failed"] == 1)
    assert not node._perception.frames  # nothing was looked for, so nothing was missed
    network.fail, node._perception.fail = None, ValueError("singular matrix")
    show(node, stamp)
    until(lambda: front.dropped["failed"] == 2)
    node._perception.fail = None
    see(node)
    with pytest.MonkeyPatch.context() as patch:  # nor does one while it waits for the next
        waits = threading.Event()
        patch.setattr(front, "next", lambda *_: waits.set() or [][0])
        assert waits.wait(5.0)
    see(node)


def test_a_frame_from_nowhere_is_dropped(make):
    node = make()
    ready(node)
    front = node._cameras["front"]
    for frame_id, stamp in (
        ("", now(node)),
        ("/sub/front_camera_optical", now(node)),
        ("x", Time()),
    ):
        message = image(stamp)
        message.header.frame_id = frame_id
        node._on_frame(front, message)
    until(lambda: front.dropped["no pose"] == 3)
    see(node)


def test_a_broken_jpeg_costs_a_frame(make):
    node = make(**{"front_camera.image_transport": "compressed"})
    ready(node)
    front, stamp = node._cameras["front"], now(node)
    odometry(node, stamp)
    broken = CompressedImage(format="jpeg", data=b"\xff\xd8 not really")
    broken.header.stamp, broken.header.frame_id = stamp.to_msg(), OPTICAL["front"]
    node._on_frame(front, broken)
    until(lambda: front.dropped["failed"] == 1)


@pytest.mark.parametrize("label, whole", [("opening", True), ("fire", False)])
def test_perception_gets_the_image_where_there_is_something_to_read(make, label, whole):
    """A JPEG is read at half its size only for what needs no more."""
    node = make(**{"front_camera.image_transport": "compressed"})
    ready(node)
    [network] = node._networks
    network.input_size = (32, 32)
    network.spec = Spec("both.onnx", ("front",), (Class(label, label, 0.5),))
    data = cv2.imencode(".jpg", np.full((SIZE[1], SIZE[0], 3), 80, np.uint8))[1].tobytes()
    front = node._cameras["front"]
    for i in range(2):  # the first tells the size
        stamp = now(node)
        odometry(node, stamp)
        message = CompressedImage(format="jpeg", data=data)
        message.header.stamp, message.header.frame_id = stamp.to_msg(), OPTICAL["front"]
        node._on_frame(front, message)
        until(lambda i=i: front.processed == i + 1)
    seen = node._perception.frames[-1]
    assert seen.view.size == SIZE
    assert (seen.image.shape == (48, 64, 3)) if whole else (seen.image is None)


def test_cameras_without_a_calibration(make, monkeypatch):
    """The front one has a nominal field of view, the down one has not."""
    monkeypatch.setattr("sub_vision.camera.MAX_INFO_WAIT", 0.0)
    node = make()
    see(node)
    [frame] = node._perception.frames
    assert frame.view.matrix[0, 0] == pytest.approx(32 / np.tan(np.radians(35.2)))
    status = report(node, "front_camera")
    assert status.level == DiagnosticStatus.WARN
    assert status.message == "no camera_info: on its nominal field of view"
    down, stamp = node._cameras["down"], now(node)
    odometry(node, stamp, "down")
    show(node, stamp, "down")
    until(lambda: down.dropped["no calibration"] == 1)
    down.appeared -= 10.0
    down.last_received = time.monotonic()
    status = report(node, "down_camera")
    assert status.level == DiagnosticStatus.ERROR and "no calibration" in status.message


def test_the_focus_reaches_the_schedule(make):
    node = make()
    node._on_focus(Focus(props=["bin_*", "pinger", "nonsense"]))
    assert node._schedule.needed("down") and not node._schedule.needed("front")


def test_the_map_is_saved_on_request_and_when_a_run_ends(make, tmp_path):
    node = make()
    saved = lambda: sorted((tmp_path / "maps").glob("*.yaml"))  # noqa: E731
    # Latched from a run before this node started
    node._on_mission_status(MissionStatus(state=MissionStatus.SUCCEEDED))
    assert not saved()
    node._on_mission_status(MissionStatus(state=MissionStatus.RUNNING))
    node._on_mission_status(MissionStatus(state=MissionStatus.RUNNING))
    # sub_mission_restart, about the release after this run
    node._on_mission_status(MissionStatus(state=MissionStatus.WAITING))
    assert not saved()
    node._on_mission_status(MissionStatus(state=MissionStatus.STOPPED))
    [path] = saved()
    assert yaml.safe_load(path.read_text()) == node._perception.course_map()
    path.unlink()
    node._on_mission_status(MissionStatus(state=MissionStatus.STOPPED))
    assert not saved()
    # A mission that died says nothing more: another one or the next release does
    for end in (
        lambda: node._on_mission_status(MissionStatus(state=MissionStatus.WAITING)),
        lambda: node._on_pose_reset(PoseReset(new_run=True)),
    ):
        node._on_mission_status(MissionStatus(state=MissionStatus.RUNNING))
        node._ran -= 10.0
        end()
        [path] = saved()
        path.unlink()
    node._on_pose_reset(PoseReset(new_run=True))
    assert not saved()
    response = node._save_map(None, Trigger.Response())
    assert response.success and str(saved()[0]) in response.message
    node._maps_dir = saved()[0]  # a file, not a folder
    response = node._save_map(None, Trigger.Response())
    assert not response.success and "no course map was saved" in response.message


def test_a_saved_map_is_on_the_disk(make, monkeypatch, tmp_path):
    synced = []
    monkeypatch.setattr(
        vision_node.os, "fsync", lambda fd: synced.append(Path(f"/proc/self/fd/{fd}").read_text())
    )
    assert make()._save_map(None, Trigger.Response()).success
    [path] = (tmp_path / "maps").glob("*.yaml")
    assert synced == [path.read_text()] != [""]


def test_a_drive_by_hand_is_saved_at_the_kill(make):
    node, saved = make(), []
    node._save_map = lambda _, response: saved.append(node._props) or response

    def switch(*killed):
        for state in killed:
            node._on_kill_switch(Bool(data=state))

    def found(*names):
        node._props = [SimpleNamespace(name=name, times_seen=9) for name in names]

    # The board says it ten times a second. On deck there was nothing to see
    switch(True, True, False, False, True)
    found("gate")
    switch(False, True)
    assert not saved
    found("gate", "slalom_1")
    switch(False)
    assert not saved
    switch(True, True)
    assert len(saved) == 1


@pytest.mark.parametrize("ends", [True, False], ids=["it ends", "it is killed"])
def test_a_missions_run_is_saved_once(make, ends):
    """And not again after the way to the dock."""
    node, saved = make(), []
    node._save_map = lambda _, response: saved.append(1) or response
    node._props = [SimpleNamespace(name=name, times_seen=9) for name in ("gate", "table")]

    def says(state):
        node._on_mission_status(MissionStatus(state=state))

    node._on_kill_switch(Bool(data=False))
    says(MissionStatus.RUNNING)
    if ends:
        says(MissionStatus.SUCCEEDED)
    node._on_kill_switch(Bool(data=True))
    # It may only hear of the kill now
    says(MissionStatus.RUNNING)
    says(MissionStatus.STOPPED)
    node._on_pose_reset(PoseReset(new_run=True))
    assert len(saved) == 1


def test_the_floor_comes_from_the_dvl(make):
    node = make()
    stamp = now(node)
    altitude = Range(min_range=0.05, max_range=50.0)
    altitude.header.frame_id = "sub/dvl_link"

    def measure(x, height):
        dvl = transform(stamp, x)
        dvl.child_frame_id = "sub/dvl_link"
        q = dvl.transform.rotation  # forward, right, down; pitched by 0.2 rad
        q.x, q.y, q.z, q.w = np.cos(0.1), 0.0, np.sin(0.1), 0.0
        node._tf.set_transform(dvl, "test")
        altitude.range = height / np.cos(0.2)
        altitude.header.stamp.sec += 1
        node._on_altitude(altitude)
        return node._perception.floor

    # Not from one place, where it may be over anything
    assert not any(measure(0.0, 1.15) for _ in range(50))
    for i in range(1, 40):
        assert (measure(0.12 * i, 1.15) is None) == (i < 21)
    # Minutes over a crate, a metre of it, with a few echoes from too deep
    for i in range(2000):
        measure(4.8 + 0.12 * min(i, 8), 0.4)
    for i, height in enumerate((9.0, 9.0, float("nan"), 0.0)):
        measure(6.0 + 0.12 * i, height)
    assert node._perception.floor == pytest.approx(-2.15, abs=1e-3)
    # An altitude says that it measures the way, too, but not the last two
    assert node._perception.dvl == altitude.header.stamp.sec - 2


def test_another_course_map_between_runs(make, tmp_path):
    node = make()
    path = tmp_path / "course.yaml"
    path.write_text("sigma: 0.3\nprops: {}\n")
    before = node._perception
    before.floor = -2.0

    def choose(name, value):
        return node.set_parameters([Parameter(name, value=value)])[0]

    result = choose("course_map", str(tmp_path / "none.yaml"))
    assert not result.successful and "none.yaml" in result.reason and node._perception is before
    assert choose("course_map", str(path)).successful
    assert node._perception is not before and node._perception.map.sigma == 0.3
    assert node._perception.floor == -2.0
    assert not choose("device", "cpu").successful  # needs a restart, and says so


def test_what_is_chosen_during_a_run_is_for_the_next(make, tmp_path):
    node = make(start_heading=1.57)
    path = tmp_path / "course.yaml"
    path.write_text("sigma: 0.3\nprops: {}\n")
    node._on_mission_status(MissionStatus(state=MissionStatus.RUNNING, start_heading=1.57))
    this = node._perception
    this.floor = -2.0
    chosen = [Parameter("start_heading", value=3.14), Parameter("course_map", value=str(path))]
    assert node.set_parameters_atomically(chosen).successful
    # The last choice that can be one counts
    refused = node.set_parameters([Parameter("course_map", value=str(tmp_path / "none.yaml"))])[0]
    assert not refused.successful and "none.yaml" in refused.reason
    path.unlink()
    assert node._perception is this and this.map is None
    assert this.heading == pytest.approx(1.57)
    node._on_pose_reset(PoseReset(new_run=False))
    assert node._perception is this
    node._on_pose_reset(PoseReset(new_run=True))
    begun = node._perception
    assert (begun.map.sigma, begun.heading, begun.floor) == (0.3, 3.14, -2.0)


def test_what_was_chosen_survives_a_crash(make, tmp_path):
    """Launch gives the next process its own arguments again. It has the same parent."""
    chosen, launched = tmp_path / "chosen.yaml", tmp_path / "launched.yaml"
    chosen.write_text("sigma: 0.3\nprops: {}\n")
    launched.write_text("sigma: 0.6\nprops: {}\n")
    arguments = {"course_map": str(launched), "start_heading": 0.0}
    names = list(arguments)

    def has(node):
        """What it goes by, and what run_config reads back."""
        by = node._perception.map.sigma, node._perception.heading
        return by, [parameter.value for parameter in node.get_parameters(names)]

    crashed = make(**arguments)
    assert has(crashed) == ((0.6, 0.0), [str(launched), 0.0])
    assert crashed.set_parameters([Parameter("course_map", value=str(chosen))])[0].successful
    assert crashed.set_parameters([Parameter("start_heading", value=1.57)])[0].successful
    again = make(**arguments)
    assert has(again) == ((0.3, 1.57), [str(chosen), 1.57])
    again._on_pose_reset(PoseReset(new_run=True))
    assert has(again) == ((0.3, 1.57), [str(chosen), 1.57])
    # A map that is gone is no reason not to start
    chosen.unlink()
    assert has(make(**arguments)) == ((0.6, 0.0), [str(launched), 0.0])
    # One that was told to end has no successor
    again.destroy_node()
    chosen.write_text("sigma: 0.3\nprops: {}\n")
    assert has(make(**arguments)) == ((0.6, 0.0), [str(launched), 0.0])


def test_which_gate_is_ours_is_told_by_parameters(make, tmp_path):
    node = make(gate_within=15.0, start_heading=1.57)
    assert node._perception.gate_within == 15.0 and node._perception.heading == 1.57
    # After the next coin flip; another map does not change it
    assert node.set_parameters([Parameter("start_heading", value=-1.57)])[0].successful
    assert node._perception.heading == -1.57
    path = tmp_path / "course.yaml"
    path.write_text("sigma: 0.3\nprops: {}\n")
    assert node.set_parameters([Parameter("course_map", value=str(path))])[0].successful
    assert node._perception.map and node._perception.heading == -1.57
    both = [Parameter("start_heading", value=3.14), Parameter("course_map", value="")]
    assert node.set_parameters_atomically(both).successful
    assert node._perception.map is None and node._perception.heading == 3.14


def test_the_mission_knows_better_where_the_gate_is(make):
    """It turns there: a gate elsewhere is not the one that it will go through."""
    node = make(start_heading=1.57)

    def said(state, heading):
        node._on_mission_status(MissionStatus(state=state, start_heading=heading))
        return node._perception.heading

    assert said(MissionStatus.WAITING, float("nan")) == 1.57
    assert said(MissionStatus.WAITING, 2.0) == 2.0
    assert said(MissionStatus.RUNNING, 3.0) == 3.0
    # sub_mission_restart, about the release after this run
    assert said(MissionStatus.WAITING, 0.0) == 3.0
    node._on_pose_reset(PoseReset(new_run=True))
    assert node._perception.heading == 1.57  # until the new mission speaks


def test_props_go_out_without_frames(make):
    node = make()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    end = time.monotonic() + 2.0
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    executor.remove_node(node)
    assert len(node.sent.props) >= 5


def test_diagnostics_name_what_is_wrong(make):
    node = make()
    ready(node)
    front, [network] = node._cameras["front"], node._networks

    def camera():
        return report(node, "front_camera")

    status = report(node, "networks")
    assert status.level == DiagnosticStatus.ERROR and "missing.onnx" in status.message
    assert camera().level == DiagnosticStatus.ERROR and camera().message == "no images"
    see(node)
    status = camera()
    assert status.level == DiagnosticStatus.OK
    values = {v.key: v.value for v in status.values}
    assert (values["received"], values["processed"]) == ("1", "1") and int(
        values["frame_age_p95_ms"]
    ) < 5000
    for _ in range(10):
        front.calibrate(front.info)
    assert camera().level == DiagnosticStatus.WARN and camera().level == DiagnosticStatus.OK
    front.clock.offset = 3600.0
    assert camera().level == DiagnosticStatus.ERROR and "-3600.0 s" in camera().message
    front.last_received -= 3.0
    assert camera().message == "silent for 3 s"

    def level():
        return report(node, "both").level

    assert level() == DiagnosticStatus.OK
    network.problem = "3 operators are left to the CPU"
    assert level() == DiagnosticStatus.WARN
    network.degraded = True
    assert level() == DiagnosticStatus.ERROR
    network.seconds = None  # a report that fails is one, too
    assert level() == DiagnosticStatus.ERROR and "no report" in report(node, "both").message
    assert "1 seen" in report(node, "props").message
    node._perception.map_doubt = "another course's"
    status = report(node, "props")
    assert status.level == DiagnosticStatus.WARN and status.message == "another course's"


def test_a_camera_that_is_not_needed_is_not_blind(make):
    node = make()
    ready(node)
    front, [network] = node._cameras["front"], node._networks
    node._on_focus(Focus(props=["bin_*"]))
    network.cost = 100.0  # there is never that much time to spare
    stamp = now(node)
    odometry(node, stamp)
    show(node, stamp)
    until(lambda: front.why == "not needed")
    front.appeared -= 60.0
    status = report(node, "front_camera")
    assert status.level == DiagnosticStatus.OK and status.message == "not needed"
    assert not network.looking.is_set()


@pytest.mark.parametrize(
    "name, value, says",
    [
        ("device", "tpu", "device 'tpu'"),
        ("down_camera.image_transport", "theora", "theora"),
        ("game", "robosub_1999", "robosub_1999"),
        ("course_map", "/nowhere.yaml", "nowhere"),
    ],
)
def test_a_wrong_parameter_stops_it(make, name, value, says):
    with pytest.raises((ValueError, OSError), match=says):
        make(**{name: value})


def test_the_shipped_parameters_are_the_nodes(make):
    path = Path(__file__).resolve().parents[3] / "sub_bringup" / "config" / "sub_vision.yaml"
    shipped = parameter_dict_from_yaml_file(str(path), use_wildcard=True)
    node = make(**{name: parameter_value_to_python(m.value) for name, m in shipped.items()})
    assert shipped and all(node.has_parameter(name) for name in shipped)


def test_it_stops_while_it_opens_the_networks(make, monkeypatch):
    context = rclpy.Context()
    rclpy.init(context=context)
    opened = []

    def interrupted(spec, *_):
        opened.append(spec.file)
        context.try_shutdown()

    monkeypatch.setattr(vision_node, "Network", interrupted)
    with pytest.raises(ExternalShutdownException):
        VisionNode(context=context, parameter_overrides=[Parameter("networks", value="")])
    assert opened == ["both.onnx"]


def test_it_stops_while_a_network_is_looking(make):
    node = make()
    ready(node)
    [network] = node._networks
    network.go.clear()
    stamp = now(node)
    odometry(node, stamp)
    show(node, stamp)
    assert network.looking.wait(5.0)
    threading.Timer(0.2, network.go.set).start()
    node.destroy_node()
    assert not node._worker.is_alive() and network.closed


def test_with_the_real_perception(make, monkeypatch, tmp_path):
    """The gate 4 m ahead of the release, seen on the way to it."""
    monkeypatch.setattr(vision_node, "Perception", Perception)
    node = make(start_heading=0.0)
    ready(node)
    [network] = node._networks
    network.spec = Spec("both.onnx", ("front",), (Class("gate", "gate", 0.5),), keypoints=True)
    gate = np.array(list(node._game.gate_keypoints.values())) + np.array([4.0, 0.3, -0.2])
    for i in range(30):
        time.sleep(0.05)
        stamp, x = now(node), 0.05 * i
        node._tf.set_transform(transform(stamp, x), "test")
        ahead = gate - (x, 0.5, -1.0)
        pixels = np.c_[32 - 60 * ahead[:, 1] / ahead[:, 0], 24 - 60 * ahead[:, 2] / ahead[:, 0]]
        box = np.r_[pixels.min(axis=0), pixels.max(axis=0)]
        found = Detection("gate", 0.9, box, np.c_[pixels, np.full(12, 0.9)])
        monkeypatch.setattr(network, "infer", lambda _, found=found: [found])
        monkeypatch.setattr(node._cameras["front"].info, "k", [60.0, 0, 32, 0, 60, 24, 0, 0, 1])
        show(node, stamp)
        until(lambda i=i: node._cameras["front"].processed == i + 1)

    [prop] = node.sent.props[-1].props
    at = prop.pose.pose.position
    assert prop.name == "gate" and prop.times_seen >= 20 and prop.id > 0
    assert (at.x, at.y, at.z) == pytest.approx((4.0, 0.3, -0.2), abs=0.1)
    assert node.sent.detections[-1].detections[0].pose_valid

    response = node._save_map(None, Trigger.Response())
    assert response.success, response.message
    [path] = (tmp_path / "maps").glob("*.yaml")
    # From the release, x straight towards it
    np.testing.assert_allclose(CourseMap.load(path).gate, [4.0, 0.0, -0.075], atol=0.1)

    reset = PoseReset(new_run=False, x=1.0, y=0.0, yaw=0.0)
    reset.header.stamp = now(node).to_msg()
    node._on_pose_reset(reset)
    assert node.sent.props[-1].props[0].pose.pose.position.x == pytest.approx(3.0, abs=0.1)
    reset.new_run = True
    node._on_pose_reset(reset)
    assert not node.sent.props[-1].props
    assert not node._save_map(None, Trigger.Response()).success


def test_an_error_inside_rclpy_does_not_end_it(monkeypatch):
    errors, said = [RuntimeError("publisher's context is invalid"), MemoryError()], []
    node = SimpleNamespace(
        context=SimpleNamespace(ok=lambda: bool(errors)),
        get_logger=lambda: SimpleNamespace(error=lambda text, **_: said.append(text)),
    )

    def spin(_node):
        raise errors.pop()

    monkeypatch.setattr(vision_node.rclpy, "spin", spin)
    vision_node.spin(node)
    assert not errors
    assert len(said) == 1 and "MemoryError" in said[0]  # the other is of the shutdown itself


def test_an_interrupt_ends_it_cleanly(tmp_path):
    """The whole program, without weights and in front of a camera."""
    code = "from sub_vision.vision_node import main; main()"
    arguments = ["--ros-args", "-r", "__ns:=/sub", "-p", f"model_dir:={tmp_path}"]
    program = subprocess.Popen(
        [sys.executable, "-c", code, *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    camera = Node("camera", namespace="sub")
    images = camera.create_publisher(Image, "front_camera/image_raw", 1)
    try:
        end = time.monotonic() + 30.0
        while not images.get_subscription_count():
            assert program.poll() is None and time.monotonic() < end
            time.sleep(0.1)
        for _ in range(50):
            images.publish(image(now(camera)))
        program.send_signal(signal.SIGINT)
        output, _ = program.communicate(timeout=15.0)
    finally:
        program.kill()
        camera.destroy_node()
    assert program.returncode == 0 and "Traceback" not in output
    assert "missing" in output.lower()


def test_the_topics(make):
    """Through DDS: what comes in on which name, and what goes out."""
    node = make(capture=False)
    topics = {name: pub.topic_name for name, pub in node._detections_pub.items()}
    assert topics == {"front": "/sub/vision/detections", "down": "/sub/vision/detections_down"}
    heard = {"props": [], "detections": []}
    sub = Node("vehicle", namespace="sub")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(sub)
    broadcaster = TransformBroadcaster(sub)
    images = sub.create_publisher(Image, "front_camera/image_raw", 1)
    infos = sub.create_publisher(CameraInfo, "front_camera/camera_info", 1)
    sub.create_publisher(Focus, "vision/focus", LATCHED).publish(Focus(props=["torpedo_board"]))
    sub.create_publisher(PoseReset, "control/pose_reset", LATCHED).publish(PoseReset(new_run=True))
    sub.create_subscription(PropArray, "vision/props", heard["props"].append, 10)
    sub.create_subscription(
        DetectionArray, "vision/detections", heard["detections"].append, qos_profile_sensor_data
    )
    k = [100.0, 0.0, 32.0, 0.0, 100.0, 24.0, 0.0, 0.0, 1.0]
    end = time.monotonic() + 15.0
    while not (heard["detections"] and any(p.props[0].times_seen for p in heard["props"])):
        assert time.monotonic() < end, "nothing came back"
        stamp = now(node)
        broadcaster.sendTransform(transform(stamp, 2.0))
        infos.publish(CameraInfo(width=SIZE[0], height=SIZE[1], distortion_model="plumb_bob", k=k))
        images.publish(image(stamp - Duration(seconds=0.02)))
        for _ in range(5):
            executor.spin_once(timeout_sec=0.01)
    assert node._schedule.needed("front") and node._valid_from > 0
    executor.remove_node(node)
    executor.remove_node(sub)
    sub.destroy_node()
