"""What sub_vision does about its own faults and its surroundings', instead of leaving them to
whoever starts it again."""

import math
import threading

import networks
import numpy as np
import pytest
from networks import CUDA, Gpu
from pool import FRONT, PLACES, Course, Errors
from sensor_msgs.msg import CameraInfo, Image
from vehicle import Vehicle, stamp_of

from sub_description.domain import own_domain
from sub_vision import models, vision_node
from sub_vision.camera import Camera
from sub_vision.detector import CPU_PROVIDER, Class, Picture
from sub_vision.models import Network, Spec


@pytest.fixture
def aboard(tmp_path, monkeypatch):
    monkeypatch.setattr(vision_node.tempfile, "tempdir", str(tmp_path))
    with own_domain() as number:
        monkeypatch.setenv("ROS_DOMAIN_ID", str(number))
        vehicle = Vehicle(tmp_path, Course({"gate": PLACES["gate"]}), errors=Errors(false=0.0))
        yield vehicle
        vehicle.close()


def test_what_was_chosen_survives_a_crash_and_not_an_ordinary_end(aboard, tmp_path):
    """Launch gives the next process its own arguments again."""
    course = tmp_path / "course.yaml"
    course.write_text("{sigma: 0.3, gate: {x: 4.0, y: 0.0, yaw: 0.0}, props: {}}")
    assert aboard.set(course_map=str(course), start_heading=0.5).successful
    [kept] = tmp_path.glob("sub_vision_*.json")
    choice = kept.read_text()
    aboard.stop()
    assert not kept.exists()
    kept.write_text(choice)  # as a process leaves it that cannot tidy up
    aboard.start()
    aboard.wait(1.0)
    [gate] = aboard.told()
    assert gate.pose[3] == pytest.approx(0.5)


def test_a_picture_that_never_ends_ends_the_node(aboard, monkeypatch):
    """Launch starts it anew: blind for a minute, and not for the rest of the run."""
    ended, stuck = [], threading.Event()
    monkeypatch.setattr(vision_node.os, "_exit", ended.append)
    monkeypatch.setattr(vision_node, "STUCK_AFTER", 0.3)
    aboard.swim((0.0, 0.0, -1.1, 0.0), (0.5, 0.0, -1.1, 0.0), rate=4.0)
    monkeypatch.setattr(vision_node.look, "detect", lambda *_: stuck.wait(10.0) and ([], set(), []))
    aboard.until(lambda: ended, lambda: (aboard.show(FRONT, np.zeros(4)), aboard.wait(0.5)))
    stuck.set()
    assert set(ended) == {1}


@pytest.mark.parametrize("off", [0.0, -3600.0])
def test_stamps_of_a_clock_that_stepped_are_corrected(off):
    """usb_cam takes the offset of its clock once, before a network appears and the system's
    steps."""
    camera, errors = Camera("front", math.radians(70.0)), []
    camera.info = CameraInfo()
    for i in range(48):
        now = 100.0 + i / 24
        taken = now - 0.06 - 0.03 * (i % 3)
        message = Image()
        message.header.stamp = stamp_of(taken + off + 7200.0)
        camera.receive(message, round((now + 7200.0) * 1e9), now)
        frame = camera.next(lambda _: True, 0)
        errors.append(frame.time * 1e-9 - 7200.0 - taken)
    assert np.abs(errors[8:]).max() < 0.02
    assert camera.clock.offset == pytest.approx(-off, abs=0.02)


def test_a_network_that_keeps_failing_is_opened_again_and_then_on_the_cpu(monkeypatch, tmp_path):
    gpu, spec = Gpu(monkeypatch), Spec("fire.onnx", ("down",), (Class("fire", "fire", 0.5),))
    monkeypatch.setattr(models, "WARM_UP_RUNS", 1)
    networks.save(tmp_path / spec.file, spec)
    network = Network(spec, tmp_path, "auto", {}, lambda _: None)
    picture = Picture(np.zeros((48, 64, 3), np.uint8))

    def fail(times: int) -> None:
        for _ in range(times):
            with pytest.raises(RuntimeError, match="999"):
                network.infer(picture)

    gpu.works = False
    fail(models.REOPEN_AFTER - 1)
    assert gpu.opened == [CUDA] and network.error
    gpu.works = True  # one good picture, and it starts counting again
    assert network.infer(picture) == [] and not network.error
    gpu.works = False
    fail(models.REOPEN_AFTER)
    assert gpu.opened == [CUDA, CUDA, CPU_PROVIDER]
    assert network.infer(picture) == [] and network.degraded and "999" in network.problem
