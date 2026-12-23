import os
from types import SimpleNamespace

import numpy as np
import pytest
import rosbag2_py
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import serialize_message
from tf2_msgs.msg import TFMessage

from sub_acoustics import calibrate, ros
from sub_acoustics.array import Array
from sub_acoustics.calibration import (
    compare,
    fit,
    load_offsets,
    read_offsets,
    write_offsets,
)
from sub_acoustics.detector import Detector
from sub_acoustics.simulate import SQUARE, Hydrophones, Pinger

FREQUENCY = 35000.0
OFFSETS = np.array([0.0, 0.31, -0.22, 0.14])
PINGER = 0.7  # [rad] its azimuth in odom


def turn(pings: int = 12, noise: float = 0.03, positions=SQUARE, offsets=OFFSETS, seed: int = 0):
    """Phases against channel 0 and headings over a turn on the spot."""
    rng = np.random.default_rng(seed)
    headings = np.linspace(0.0, 2.0 * np.pi, pings, endpoint=False) + rng.normal(0.0, 0.05, pings)
    around = PINGER - headings
    directions = np.stack([np.cos(around), np.sin(around), np.zeros(pings)], axis=1)
    phases = Array(positions).phases(0.99 * directions, FREQUENCY) + offsets
    phases += noise * rng.standard_normal(phases.shape)
    return np.angle(np.exp(1j * (phases - phases[:, :1]))), headings


def test_a_turn_gives_each_channels_own_phase():
    calibration = fit(*turn())
    assert calibration.offsets == pytest.approx(OFFSETS, abs=0.05)
    assert calibration.residual < 0.08 and calibration.used.all()
    azimuth, errors = compare(calibration, np.array(SQUARE))
    assert azimuth == pytest.approx(PINGER, abs=0.02)
    assert errors.max() < 1e-3


def test_echoes_in_between_are_left_out():
    phases, headings = turn(16)
    phases[[3, 11], 1:] += [[1.0, -2.0, 0.7], [-1.5, 1.0, 2.0]]
    calibration = fit(phases, headings)
    assert np.flatnonzero(~calibration.used).tolist() == [3, 11]
    assert calibration.offsets == pytest.approx(OFFSETS, abs=0.05)


@pytest.mark.parametrize(
    ("phases", "headings", "reason"),
    [
        (*(part[:7] for part in turn()), "7 pings heard by every hydrophone: 8 are needed"),
        (*(part[:9] for part in turn(16)), "no pings over 18. degrees"),
        (
            np.random.default_rng(0).uniform(-3.0, 3.0, (20, 4)),
            np.linspace(0.0, 6.0, 20),
            "do not follow the heading",
        ),
    ],
    ids=["few", "half a turn", "nonsense"],
)
def test_a_turn_that_settles_nothing_is_refused(phases, headings, reason):
    with pytest.raises(ValueError, match=reason):
        fit(phases, headings)


@pytest.mark.parametrize("order", [[1, 0, 2, 3], [2, 1, 0, 3], [0, 3, 2, 1]])
def test_swapped_channels_show_even_if_they_only_mirror_the_array(order):
    calibration = fit(*turn(positions=np.array(SQUARE)[order]))
    lines = calibrate.describe(calibration, SQUARE, bearing=30.0)
    assert any("swapped?" in line for line in lines)
    assert not any("mount" in line for line in lines)  # which it says nothing about


def test_inverted_channels_and_a_turned_mount_show():
    calibration = fit(*turn(offsets=OFFSETS + np.pi * np.array([0, 0, 1, 0])))
    lines = calibrate.describe(calibration, SQUARE, bearing=30.0)
    assert [("inverted?" in line, "swapped?" in line) for line in lines[1:5]] == [
        (channel == 2, False) for channel in range(4)
    ]
    # The array says 40 degrees, so its mount is turned
    assert lines[-1].startswith("add -10.")
    with pytest.raises(ValueError, match="4 channels but 3 hydrophones"):
        compare(calibration, np.array(SQUARE[:3]))


def test_the_file_keeps_every_frequency(tmp_path, monkeypatch):
    path = tmp_path / "calibration" / "hydrophones.yaml"
    write_offsets(path, {35000.0: OFFSETS, 25000.0: -OFFSETS})
    assert path.read_text().splitlines()[2:] == [
        "25000: [-0.000, -0.310, 0.220, -0.140]",
        "35000: [0.000, 0.310, -0.220, 0.140]",
    ]
    assert set(read_offsets(path)) == {25000.0, 35000.0}
    monkeypatch.setenv("PIXI_PROJECT_ROOT", str(tmp_path))
    assert load_offsets("calibration/hydrophones.yaml", 34500.0, 4) == pytest.approx(OFFSETS)
    assert load_offsets(str(path), 30000.0, 4) is None
    with pytest.raises(ValueError, match="4 channels, not 3"):
        load_offsets(str(path), 25000.0, 3)


@pytest.mark.parametrize(
    "text", ["[1, 2]", "25000: 3", "25000: [a]", "25000: [.nan]", "x: [0]", "{"]
)
def test_a_spoilt_file_is_named(tmp_path, text):
    path = tmp_path / "hydrophones.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=f"calibration {path}"):
        read_offsets(path)


def record_a_turn(bag, hydrophones: Hydrophones, detector: Detector, pings: int) -> None:
    """A bag of a vehicle that turns once on the spot, 1 m deep, over ``pings`` a second apart."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    types = {
        "/auv/acoustics/ping": "sub_acoustics_interfaces/msg/Ping",
        "/tf": "tf2_msgs/msg/TFMessage",
        "/tf_static": "tf2_msgs/msg/TFMessage",
    }
    for k, (topic, type_) in enumerate(types.items()):
        writer.create_topic(rosbag2_py.TopicMetadata(k, topic, type_, "cdr"))

    def transform(parent: str, child: str, stamp: float, yaw: float) -> TFMessage:
        message = TransformStamped()
        message.header.stamp = ros.time_message(stamp)
        message.header.frame_id, message.child_frame_id = parent, child
        rotation = message.transform.rotation
        rotation.z, rotation.w = np.sin(yaw / 2.0), np.cos(yaw / 2.0)
        return TFMessage(transforms=[message])

    def write(topic: str, stamp: float, message) -> None:
        writer.write(topic, serialize_message(message), round(stamp * 1e9))

    write("/tf_static", 0.0, transform("auv/base_link", "auv/hydrophones_link", 0.0, 0.0))
    odom = np.diag([1.0, -1.0, -1.0])
    for k in range(20 * pings):
        now = 0.05 * k
        yaw = 2.0 * np.pi * now / pings
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = odom @ [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        write("/tf", now, transform("auv/odom", "auv/base_link", now, yaw))
        block = hydrophones.record(now, [0.0, 0.0, 1.0], rotation)
        for ping in detector.push(block) if block is not None else ():
            write("/auv/acoustics/ping", now, ros.ping_message(ping, "auv/hydrophones_link"))
    writer.close()


def test_calibrating_from_a_bag_takes_the_error_out(tmp_path, monkeypatch, capsys):
    place = np.array([5.0, -3.0, 1.9])  # in the pool: 31 degrees to the left
    pinger = Pinger(tuple(place), FREQUENCY, offset=0.5, period=1.0)
    hydrophones = Hydrophones(SQUARE, [pinger], phase_error=0.2, seed=3)
    record_a_turn(tmp_path / "bag", hydrophones, Detector(Array(SQUARE), FREQUENCY, 1.0), pings=10)

    array = SimpleNamespace(positions=SQUARE)
    vehicle = SimpleNamespace(devices={"hydrophones": array})
    monkeypatch.setattr(calibrate, "load_vehicle", lambda name: vehicle)
    out = tmp_path / "hydrophones.yaml"
    write_offsets(out, {25000.0: OFFSETS})
    arguments = [str(tmp_path / "bag"), "--robot", "auv", "--out", str(out), "--bearing", "31"]
    calibrate.main(arguments)
    said = capsys.readouterr().out
    assert "35.0 kHz\n" in said and "swapped" not in said and "inverted" not in said
    turned = float(said.split("add ")[1].split()[0])
    assert abs(turned) < 2.0

    offsets = read_offsets(out)
    assert set(offsets) == {25000.0, 35000.0}
    own = hydrophones.phase_errors - hydrophones.phase_errors[0]
    assert offsets[35000.0] == pytest.approx(own, abs=0.08)
    # What it is for
    off = {}
    for name, array in (
        ("before", Array(SQUARE)),
        ("after", Array(SQUARE, offsets[35000.0])),
    ):
        wave = np.exp(1j * (Array(SQUARE).phases(np.array([0.6, 0.8, 0.0]), FREQUENCY) + own))
        found, _ = array.direction(np.outer(wave, wave.conj()), FREQUENCY)
        off[name] = abs(np.degrees(np.arctan2(found[1], found[0]) - np.arctan2(0.8, 0.6)))
    assert off["before"] > 2.0 and off["after"] < 1.0


def test_an_array_that_gives_no_bearing_can_be_calibrated(tmp_path, monkeypatch, capsys):
    pinger = Pinger((5.0, -3.0, 1.9), FREQUENCY, offset=0.5, period=1.0)
    hydrophones = Hydrophones(SQUARE, [pinger], seed=3)
    own = hydrophones.phase_errors = np.array([0.0, 0.2, np.pi - 0.3, 0.1])
    detector = Detector(Array(SQUARE), FREQUENCY, 1.0)
    record_a_turn(tmp_path / "bag", hydrophones, detector, pings=10)
    assert detector.rejected.total() >= 9
    vehicle = SimpleNamespace(devices={"hydrophones": SimpleNamespace(positions=SQUARE)})
    monkeypatch.setattr(calibrate, "load_vehicle", lambda name: vehicle)
    out = tmp_path / "hydrophones.yaml"
    calibrate.main([str(tmp_path / "bag"), "--robot", "auv", "--out", str(out)])
    said = capsys.readouterr().out.splitlines()
    assert ["inverted?" in line for line in said if "channel" in line] == [
        False,
        False,
        True,
        False,
    ]
    off = np.angle(np.exp(1j * (read_offsets(out)[FREQUENCY] - own)))
    assert off == pytest.approx(np.zeros(4), abs=0.08)


def test_a_bag_without_pings_says_so(tmp_path, monkeypatch):
    hydrophones = Hydrophones(SQUARE, [])
    record_a_turn(tmp_path / "bag", hydrophones, Detector(Array(SQUARE), FREQUENCY), pings=1)
    monkeypatch.setattr(calibrate, "load_vehicle", lambda name: SimpleNamespace(devices={}))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="0 pings on /auv/acoustics/ping"):
        calibrate.main([str(tmp_path / "bag"), "--robot", "auv"])
    assert not os.path.exists("hydrophones.yaml")
