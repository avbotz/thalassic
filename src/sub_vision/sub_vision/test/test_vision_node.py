"""The node aboard: pictures, odometry, and what the crew and the mission say come in; props,
detections, course maps and diagnostics go out."""

import math
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import rclpy
from diagnostic_msgs.msg import DiagnosticStatus
from pool import DOWN, FRONT, PLACES, Course, Errors
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from swim import Odometry
from vehicle import NAMESPACE, Vehicle, matrix_of, stamp_of

from sub_description.domain import own_domain
from sub_mission_interfaces.msg import MissionStatus
from sub_vision import detector, vision_node
from sub_vision.course import CourseMap
from sub_vision.vision_node import VisionNode
from sub_vision_interfaces.msg import PropArray

FEW = {name: PLACES[name] for name in ("gate", "path_1", "slalom_1")}
QUIET = Errors(miss=0.0, false=0.0)


@pytest.fixture(scope="module", autouse=True)
def domain():
    with own_domain() as number, pytest.MonkeyPatch.context() as patch:
        patch.setenv("ROS_DOMAIN_ID", str(number))
        yield


@pytest.fixture
def aboard(tmp_path):
    """A function that starts the node on a vehicle at a course."""
    vehicles = []

    def start(course: Course, **options) -> Vehicle:
        vehicles.append(Vehicle(tmp_path, course, errors=QUIET, **options))
        return vehicles[-1]

    yield start
    for vehicle in vehicles:
        vehicle.close()


def to_the_gate(course: Course, seconds=3.0) -> list:
    """Slowly enough to be sure of it."""
    return [course.near("gate", -3.4, 0.2), (*course.near("gate", -2.6, 0.2), seconds)]


def test_what_the_cameras_see_becomes_props(aboard):
    """In a pool that is deeper than the game's, which only the DVL tells."""
    course = Course(FEW, floor=-2.9)
    vehicle = aboard(course, needs=FEW, start_heading=0.0)
    over = [course.near("path_1", 0.0, 0.0), course.near("slalom_1", -1.2, 0.7)]
    vehicle.swim(*course.way("gate"), *over, rate=3.0, speed=0.8)
    assert vehicle.seen() == vehicle.props.keys() == FEW.keys()
    for name in FEW:
        assert vehicle.off(name) < 0.12 and abs(vehicle.error(name)[2]) < 0.06, name
    assert vehicle.props["gate"].labels == {"left_panel": "SURVEY", "right_panel": "SEARCH"}

    # Where each detection is by its picture alone, seen from the camera
    [red] = [d for d in vehicle.detections["front"].detections if d.pose_valid]
    assert red.detection.results[0].hypothesis.class_id == "red_pole"
    pose, view = red.pose.pose, vehicle.views["front"]
    at = view.rotation @ (pose.position.x, pose.position.y, pose.position.z) + view.position
    np.testing.assert_allclose(at, course.poses["slalom_1"][:3], atol=0.3)
    upright = view.rotation @ matrix_of(pose.orientation) @ (0.0, 0.0, 1.0)
    np.testing.assert_allclose(upright, (0.0, 0.0, 1.0), atol=1e-6)
    vehicle.wait(4.0)
    for name in ("front_camera", "down_camera", "networks", "gate_pose", "props"):
        assert vehicle.diagnostics[name].level == DiagnosticStatus.OK, vehicle.diagnostics[name]


def test_a_picture_counts_where_odometry_has_it_and_not_without(aboard):
    course = Course(FEW)
    vehicle = aboard(course)
    base = np.array(course.near("gate", -2.6, 0.2))
    vehicle.look(base)
    before = vehicle.detections[FRONT].header.stamp
    vehicle.has_odometry = False
    late = []

    def show() -> None:
        vehicle.time += 0.1
        late.append(vehicle.show(FRONT, base))
        vehicle.listen(0.1)

    for _ in range(4):
        show()
    assert vehicle.detections[FRONT].header.stamp == before
    for view in late:
        vehicle.sense(view)
    vehicle.until(lambda: any(map(vehicle.is_answered, late)))
    # The newest was looked at, and one that odometry never comes to is let go
    vehicle.until(lambda: vehicle.dropped(FRONT, "no pose"), lambda: (show(), vehicle.wait(2.5)))
    assert vehicle.dropped(FRONT, "newer came")


def test_the_cameras_take_turns_when_there_is_too_much_to_look_at(aboard, monkeypatch):
    vehicle, order, done = aboard(Course(FEW)), [], threading.Semaphore(0)
    detect = vision_node.look.detect

    def slowly(view, *more):
        if order or view.camera == FRONT:  # one of the other's may still wait from the start
            order.append(view.camera)
            done.acquire()
        return detect(view, *more)

    monkeypatch.setattr(vision_node.look, "detect", slowly)

    def show(*cameras) -> None:
        for camera in cameras:
            vehicle.time += 0.05
            vehicle.show(camera, np.array([0.0, 0.0, -1.1, 0.0]))
            vehicle.listen(0.05)

    vehicle.until(lambda: order, lambda: show(FRONT))
    for _ in range(4):  # while that one is looked at
        show(FRONT, DOWN)
    for looked in (2, 3):
        done.release()
        vehicle.until(lambda looked=looked: len(order) == looked)
    done.release(9)
    assert order == [FRONT, DOWN, FRONT]


def test_what_fails_costs_a_picture_and_not_the_node(aboard, monkeypatch):
    course = Course(FEW)
    vehicle = aboard(course)
    base = np.array(course.near("gate", -2.6, 0.2))

    def show() -> None:
        vehicle.time += 0.2
        vehicle.show(FRONT, base)
        vehicle.wait(2.5)

    picture, _ = vehicle.pictures[FRONT]
    picture.encoding, encoding = "of no kind", picture.encoding
    vehicle.until(lambda: vehicle.dropped(FRONT, "failed"), show)
    picture.encoding, unread = encoding, vehicle.dropped(FRONT, "failed")

    def network_failed() -> bool:
        is_error = vehicle.diagnostics["gate_pose"].level == DiagnosticStatus.ERROR
        return is_error and vehicle.dropped(FRONT, "failed") > unread

    with monkeypatch.context() as gpu:
        gpu.setattr(detector.Runner, "run", lambda *_: 1 / 0)
        vehicle.until(network_failed, show)
    vehicle.look(base)
    assert vehicle.detections[FRONT].detections
    vehicle.wait(4.0)
    assert vehicle.diagnostics["gate_pose"].level == DiagnosticStatus.OK


def test_a_new_frame_moves_the_props_and_a_new_run_forgets_them(aboard):
    course = Course(FEW)
    vehicle = aboard(course)
    there = course.near("gate", -2.6, 0.2)
    first = vehicle.swim(*to_the_gate(course), rate=4.0, cameras=[FRONT])["gate"]
    vehicle.has_odometry = False
    late = vehicle.show(FRONT, np.array(there))
    vehicle.has_odometry = True
    vehicle.begin_at(1.0, -2.0, 0.7)
    vehicle.sense(late)  # taken before it, but placed after it: that would put the gate elsewhere
    moved = vehicle.swim(there, (*there, 1.0), rate=4.0, cameras=[FRONT])["gate"]
    assert moved.id == first.id and moved.times_seen > first.times_seen
    assert vehicle.off("gate") < 0.12
    vehicle.begin_at(0.0, 0.0, 0.0, new_run=True)
    vehicle.wait(1.0)
    assert not vehicle.told()


def test_what_the_mission_needs_is_looked_for_in_every_picture(aboard):
    course = Course(FEW)
    vehicle = aboard(course)
    there = np.array(course.near("gate", -2.6, 0.2))

    def finds_the_gate() -> float:
        """In what share of the pictures."""
        found = 0
        for _ in range(8):
            vehicle.look(there, cameras=[FRONT])
            vehicle.time += 0.2
            labels = [
                d.detection.results[0].hypothesis for d in vehicle.detections["front"].detections
            ]
            found += "gate" in [label.class_id for label in labels]
        return found / 8

    assert finds_the_gate() == 1.0
    vehicle.need("bin_*")
    vehicle.wait(0.5)
    assert finds_the_gate() < 0.5


def test_a_camera_that_nobody_calibrated_goes_by_its_field_of_view_and_says_so(aboard, monkeypatch):
    """If anybody knows that. The other one's pictures are no use."""
    monkeypatch.setattr("sub_vision.camera.MAX_INFO_WAIT", 0.0)  # [s] for the driver to say it
    monkeypatch.setattr("sub_vision.vision_node.BLIND_AFTER", 0.0)
    course, unknown = Course(FEW), {"down_camera.horizontal_fov": 0.0}
    vehicle = aboard(course, calibrated=False, answers=("front",), **unknown)
    vehicle.swim(*to_the_gate(course, 4.0), rate=4.0, cameras=[FRONT])
    assert vehicle.off("gate") < 0.12
    vehicle.until(
        lambda: vehicle.dropped(DOWN, "no calibration"),
        lambda: (vehicle.show(DOWN, np.zeros(4)), vehicle.wait(2.5)),
    )
    down = vehicle.diagnostics["down_camera"]
    assert down.level == DiagnosticStatus.ERROR and "no calibration" in down.message
    monkeypatch.setattr("sub_vision.vision_node.BLIND_AFTER", 60.0)
    vehicle.wait(4.0)
    front = vehicle.diagnostics["front_camera"]
    assert front.level == DiagnosticStatus.WARN and "no camera_info" in front.message


@pytest.mark.parametrize(
    ("off", "says"),
    [(-45.0, "clock is -4"), (-3.0, "clock is -"), (45.0, "clock is +4")],
)
def test_a_camera_whose_stamps_are_off_is_an_error_that_says_to_restart_its_driver(
    aboard, monkeypatch, off, says
):
    """Rather than that no frame is processed, which follows from it."""
    monkeypatch.setattr("sub_vision.vision_node.BLIND_AFTER", 0.0)
    vehicle = aboard(Course(FEW))
    picture, _ = vehicle.pictures[FRONT]

    def show() -> None:
        picture.header.stamp = stamp_of(vehicle.time + off)
        vehicle.images[FRONT].publish(picture)
        vehicle.wait(2.5)

    def report() -> DiagnosticStatus:
        return vehicle.diagnostics.get("front_camera", DiagnosticStatus())

    vehicle.until(lambda: says in report().message, show)
    assert report().level == DiagnosticStatus.ERROR and "restart its driver" in report().message
    # Nor is anything placed by the pose from another moment, of which there is one for 3 s ago

    def count(key: str) -> int:
        return next((int(value.value) for value in report().values if value.key == key), 0)

    processed, dropped = count("processed"), count("dropped: clock off")
    vehicle.until(lambda: count("dropped: clock off") >= dropped + 2, show)
    assert count("processed") == processed


# --- Course maps, and what the crew chooses


def test_a_missions_run_leaves_one_map_and_the_next_run_goes_by_it(aboard, tmp_path):
    course = Course(FEW, seed=2)
    vehicle = aboard(course, needs=FEW, start_heading=1.0)

    def says(state, start_heading=math.nan):
        vehicle.mission.publish(MissionStatus(state=state, start_heading=start_heading))
        vehicle.wait(0.5)

    # The mission knows better than the crew's 1.0
    says(MissionStatus.RUNNING, course.bearing)
    vehicle.swim(*course.way("gate"), course.near("slalom_1", -1.0, 0.7), rate=3.0, speed=0.8)
    assert vehicle.seen() >= {"gate", "slalom_1"}
    says(MissionStatus.RUNNING, course.bearing)  # as it does every second
    says(MissionStatus.WAITING)  # another one, for the release after this run
    assert not vehicle.maps()
    says(MissionStatus.SUCCEEDED)
    vehicle.until(vehicle.maps)
    [path] = vehicle.maps()
    path.rename(tmp_path / "course.yaml")
    vehicle.kill_switch.publish(Bool(data=True))
    says(MissionStatus.STOPPED)
    assert not vehicle.maps()
    # For the next run, which begins with the release
    path = str(tmp_path / "course.yaml")
    assert vehicle.set(course_map=path).successful
    vehicle.expect_run(course.bearing)
    vehicle.odometry = Odometry()
    vehicle.begin_at(0.0, 0.0, 0.0, new_run=True)
    vehicle.wait(1.0)
    vehicle.props = {p.name: p for p in vehicle.told()}
    assert {"gate", "slalom_1"} <= vehicle.props.keys() and not vehicle.seen()
    assert vehicle.off("gate") < 0.15 and vehicle.off("slalom_1") < 0.25


def test_what_the_crew_chooses_during_a_run_is_for_the_next(aboard, tmp_path):
    course = Course(FEW)
    vehicle = aboard(course)
    path = tmp_path / "course.yaml"
    path.write_text("{sigma: 0.3, gate: {x: 4.0, y: 0.0, yaw: 0.0}, props: {}}")
    vehicle.mission.publish(MissionStatus(state=MissionStatus.RUNNING, start_heading=math.nan))
    vehicle.wait(0.5)
    assert vehicle.set(course_map=str(path)).successful
    vehicle.expect_run(0.5)
    refused = vehicle.set(course_map="none.yaml")
    assert not refused.successful and "none.yaml" in refused.reason
    vehicle.wait(1.0)
    assert not vehicle.told()
    vehicle.begin_at(0.0, 0.0, 0.0, new_run=True)
    vehicle.wait(1.0)
    [gate] = vehicle.told()
    np.testing.assert_allclose(gate.pose[[0, 1, 3]], (4 * math.cos(0.5), 4 * math.sin(0.5), 0.5))
    assert gate.times_seen == 0


def test_a_drive_by_hand_is_saved_at_the_kill_and_whenever_somebody_asks(aboard):
    course = Course(FEW)
    vehicle = aboard(course)

    def kill(*switched):
        for killed in switched:
            vehicle.kill_switch.publish(Bool(data=killed))
            vehicle.wait(0.25)

    assert not vehicle.call(vehicle.save_map, Trigger.Request()).success  # there is no gate yet
    kill(True, False)
    vehicle.swim(*course.way("gate"), rate=3.0, speed=0.8, cameras=[FRONT])
    kill(True, True)  # it is said again and again
    vehicle.until(vehicle.maps)
    [path] = vehicle.maps()
    assert CourseMap.load(path).props.keys() <= FEW.keys()


# --- Its beginning and its end


@pytest.mark.parametrize(
    ("name", "value"),
    [("device", "tpu"), ("game", "robosub_1999"), ("course_map", "/nowhere.yaml")],
)
def test_a_wrong_parameter_stops_it_at_the_start(name, value):
    rclpy.init()
    try:
        with pytest.raises((ValueError, OSError), match=value.strip("/")):
            VisionNode(parameter_overrides=[rclpy.Parameter(name, value=value)])
    finally:
        rclpy.shutdown()


def test_a_network_that_keeps_failing_ends_the_node_which_says_why(aboard, monkeypatch, capfd):
    """Launch starts it again."""
    vehicle, run = aboard(Course(FEW)), detector.Runner.run

    def run_all_but_gate_pose(runner, blob):
        if "gate" in runner.metadata["names"]:
            raise RuntimeError("CUDA error 999")
        return run(runner, blob)

    def show() -> None:
        vehicle.time += 0.2
        vehicle.show(FRONT, np.array([0.0, 0.0, -1.1, 0.0]))

    monkeypatch.setattr(detector.Runner, "run", run_all_but_gate_pose)
    vehicle.until(lambda: not rclpy.ok(), show, every=0.2)
    [why] = [line for line in capfd.readouterr().err.splitlines() if "FATAL" in line]
    assert "gate_pose failed" in why and "CUDA error 999" in why


def test_without_its_networks_it_runs_and_says_so_until_it_is_interrupted(tmp_path):
    """The whole program, as launch starts it."""
    code = "from sub_vision.vision_node import main; main()"
    arguments = ["--ros-args", "-r", f"__ns:=/{NAMESPACE}", "-p", f"model_dir:={tmp_path}"]
    words = [sys.executable, "-c", code, *arguments]
    with subprocess.Popen(words, stderr=subprocess.PIPE, text=True) as program:
        try:
            rclpy.init()
            crew, props = rclpy.create_node("crew", namespace=NAMESPACE), []
            crew.create_subscription(PropArray, "vision/props", props.append, 10)
            deadline = time.monotonic() + 30.0
            while not props:
                assert program.poll() is None and time.monotonic() < deadline
                rclpy.spin_once(crew, timeout_sec=0.1)
            program.send_signal(signal.SIGINT)
            _, said = program.communicate(timeout=15.0)
        finally:
            program.kill()  # one that is left behind is heard by whoever comes to its domain
            rclpy.try_shutdown()
    assert program.returncode == 0 and "Traceback" not in said
    assert "gate_pose.onnx" in said and "fetch-weights" in said
