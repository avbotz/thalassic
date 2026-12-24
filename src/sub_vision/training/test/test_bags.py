# ruff: noqa: E402
"""Pictures out of bags: a simulator's get the labels of the course that it was made with, those
that the simulator's own stand-in for the networks gives; the vehicle's come with where the camera
was."""

import math
from copy import deepcopy

import cv2
import dataset
import numpy as np
import pytest

rosbag2_py = pytest.importorskip("rosbag2_py")
pytest.importorskip("jinja2")

import from_bag
import from_sim
import pool
import synth
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Pose, Quaternion
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Range

from sub_control_interfaces.msg import PoseReset
from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.simulated_detector import QUALITIES, Camera, SimulatedDetector, finds_everything
from sub_sim.truth import FLIP, at

ARGUMENTS = {
    "seed": "7", "course": "D1", "conditions": "ideal", "appearance": "0.5",
    "DX": "0.25", "DY": "0.25", "DZ": "0.1", "DYAW": "0.2",
    "coin_flip": "none", "pinger": "off", "robot_name": "marlin_v3", "game": "robosub_2026",
}  # fmt: skip
VEHICLE = load_vehicle("marlin_v3")


def stamped(message, stamp: float):
    message = deepcopy(message)
    message.header.stamp = Time(sec=int(stamp), nanosec=round(stamp % 1.0 * 1e9))
    return message


def odometry(pose: Transform) -> Odometry:
    r, xyz = pose.M[:3, :3], (float(v) for v in pose.M[:3, 3])
    trace = [np.trace(r), *np.diag(r)]
    # Whichever is largest gives the others
    i = int(np.argmax(trace))
    if i == 0:
        q = [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], 1.0 + trace[0]]
    else:
        a, b, c = i - 1, i % 3, (i + 1) % 3
        q = [0.0] * 4
        q[a] = 1.0 + r[a, a] - r[b, b] - r[c, c]
        q[b], q[c], q[3] = r[a, b] + r[b, a], r[a, c] + r[c, a], r[c, b] - r[b, c]
    x, y, z, w = (float(v) for v in np.array(q) / np.linalg.norm(q))
    message = Odometry()
    message.pose.pose = Pose(
        position=Point(**dict(zip("xyz", xyz, strict=True))),
        orientation=Quaternion(x=x, y=y, z=z, w=w),
    )
    return message


def picture(image: np.ndarray) -> CompressedImage:
    data = cv2.imencode(".jpg", image)[1].tobytes()
    return CompressedImage(format="rgb8; jpeg compressed bgr8", data=data)


def record(bag, messages: list[tuple[float, str, object]], custom_data=None) -> None:
    """Messages by when they came and on which of the vehicle's topics."""
    writer = rosbag2_py.SequentialWriter()
    options = rosbag2_py.StorageOptions(
        uri=str(bag), storage_id="mcap", custom_data=custom_data or {}
    )
    writer.open(options, rosbag2_py.ConverterOptions("cdr", "cdr"))
    known = {}
    for time, topic, message in messages:
        if topic not in known:
            package = type(message).__module__.split(".")[0]
            known[topic] = f"{package}/msg/{type(message).__name__}"
            writer.create_topic(
                rosbag2_py.TopicMetadata(
                    id=len(known),
                    name=f"/marlin_v3/{topic}",
                    type=known[topic],
                    serialization_format="cdr",
                )
            )
        writer.write(f"/marlin_v3/{topic}", serialize_message(message), round(time * 1e9))


def test_the_labels_are_the_simulators(tmp_path):
    truth = from_sim.regenerated(ARGUMENTS)
    game, course = load_game(truth.game), from_sim.placed(truth, {})
    size, sun = (50.0, 23.0, 2.146), np.array([0.2, 0.1])
    made = pool.World(size, course, from_sim.ANY, sun, 0.4, 0.3).build(np.random.default_rng(0))
    named = truth.named(game)
    # In front of the gate, of the torpedo board and over the bins, moving a little
    places = [
        ("front", named["gate"] @ at(-3.5, 0.3, -0.7, 0.1)),
        ("front", named["torpedo_board"] @ at(-1.9, 0.2, 0.05, -0.1)),
        ("down", named["bin_SURVEY_1"] @ at(0.2, 0.1, 0.75, 0.6)),
    ]
    messages, taken = [], {}
    to_ned = np.linalg.inv(VEHICLE.pose("base_link", "base_link_ned").M)
    for n, (camera, base) in enumerate(places):
        stamp = 10.0 + n
        optical = base @ VEHICLE.pose(f"{camera}_camera_optical")
        view = synth.view_from(camera, np.array(optical.xyz) + from_sim.CORNER, 0.0)
        view = synth.replace(view, rotation=optical.M[:3, :3])
        image = synth.Camera(np.ones(3), noise=0.0).develop(made.see(view).light)
        shown = picture(cv2.resize(image, synth.SIZES[camera][:2]))
        # Half way between two poses
        for before, turn in ((0.0, -0.02), (0.1, 0.02)):
            pose = Transform(FLIP @ (base @ at(0.3 * turn, 0.0, 0.0, turn)).M @ to_ned)
            when = stamp + before
            messages.append((when, "sim/odometry", stamped(odometry(pose), when)))
        messages.append(
            (stamp + 0.06, f"{camera}_camera/image_raw/compressed", stamped(shown, stamp + 0.05))
        )
        taken[stamp + 0.05] = camera, base
    record(tmp_path / "bag", sorted(messages, key=lambda m: m[0]), ARGUMENTS)

    assert from_sim.main([str(tmp_path / "bag"), str(tmp_path / "set"), "--every", "0"]) == 0
    frames, sessions = dataset.read(tmp_path / "set")
    assert [f.camera for f in frames] == ["front", "front", "down"]
    assert sessions["bag"].facts["torpedo_board"]["layout"] == truth.layout

    everything = finds_everything(keypoints=True)
    detector = SimulatedDetector(truth, game, QUALITIES["perfect"], finds=everything)
    compared = set()
    for frame in frames:
        camera, base = taken[round(frame.stamp, 3)]
        sim_camera = Camera.of(VEHICLE, camera)
        wanted = detector.detect(sim_camera, base, frame.stamp)
        scale = frame.size[0] / sim_camera.width
        for label in frame.labels:
            same = [d for d in wanted if d.label == label.label]
            if not same or label.range > 6.0:  # it only looks so far
                continue
            off = [np.abs(d.box * scale - label.box).max() for d in same]
            there = same[int(np.argmin(off))]
            # A picture that lies turned has a shape of its own, which the simulator only comes near
            turned = label.on in ("bins", "table") and label.label in game.role_of
            size = np.ptp(np.reshape(label.box, (2, 2)), axis=0).max()
            assert min(off) < (0.1 * size if turned else 3.0), label
            compared.add(label.label)
            if label.keypoints is None or there.keypoints is None:
                continue
            if label.label in ("crate", "path"):  # which corner is the first is a matter of taste
                continue
            seen = (label.keypoints[:, 2] > 0) & (there.keypoints[:, 2] > 0.5)
            off = np.abs(label.keypoints[seen, :2] - there.keypoints[seen, :2] * scale)
            assert off.max(initial=0.0) < 2.0, label
    assert {"gate", "compass", "sos", "torpedo_board", "opening"} <= compared
    assert {"fire", "fire_truck", "crate"} <= compared


def test_a_run_whose_cameras_were_off_is_refused(tmp_path):
    """Its labels would lie beside the things: the vehicle has the cameras elsewhere."""
    in_a_pool = ARGUMENTS | {"conditions": "pool"}
    truth = from_sim.regenerated(in_a_pool)
    assert truth.errors.octagon_x != 0.0 and truth.errors.front_focal != 0.0
    record(tmp_path / "bag", [(1.0, "sim/odometry", odometry(at(0.0, 0.0, -1.0)))], in_a_pool)
    with pytest.raises(SystemExit, match="conditions:=ideal"):
        from_sim.main([str(tmp_path / "bag"), str(tmp_path / "set")])
    del in_a_pool["seed"]
    with pytest.raises(SystemExit, match="with which seed"):
        from_sim.regenerated(in_a_pool)


def test_the_vehicles_pictures_wait_for_labels(tmp_path):
    """Two runs, in the second of which odom starts somewhere else."""

    def base(t: float) -> Transform:
        return at(1.0 + 4.0 * (t - 1.0), -2.0, -0.8, 0.5) if t < 2.0 else at(0.0, 0.0, -0.3, 0.0)

    height = 3.0 + (base(1.0) @ VEHICLE.pose("dvl_link")).xyz[2]  # above the floor
    below_it = Range(min_range=0.05, max_range=50.0, range=height)
    info = CameraInfo(
        width=960, height=540, distortion_model="plumb_bob", d=[0.1, 0.0, 0.0, 0.0, 0.0]
    )
    info.k = [680.0, 0.0, 485.0, 0.0, 681.0, 265.0, 0.0, 0.0, 1.0]
    shown = picture(np.zeros((1080, 1920, 3), np.uint8))
    # The down camera's come raw: rows of red and green, and of green and blue
    raw = np.empty((1024, 1280), np.uint8)
    raw[::2, ::2], raw[::2, 1::2], raw[1::2, ::2], raw[1::2, 1::2] = 200, 100, 100, 50
    below = Image(height=1024, width=1280, encoding="bayer_rggb8", step=1280, data=raw.tobytes())
    # The recorder missed the first calibration
    messages = [(1.2, "front_camera/camera_info", stamped(info, 1.2))]
    messages.append((1.995, "control/pose_reset", PoseReset(count=2, new_run=True)))
    for t in 1.0 + 0.05 * np.arange(40):
        messages.append((t, "odometry/filtered", stamped(odometry(base(t)), t)))
        messages.append((t + 0.01, "altitude", stamped(below_it, t)))
        messages.append((t + 0.03, "front_camera/image_raw/compressed", stamped(shown, t + 0.02)))
    messages.append((1.13, "down_camera/image_raw", stamped(below, 1.13)))
    record(tmp_path / "dive", sorted(messages, key=lambda m: m[0]))

    root = tmp_path / "set"
    assert from_bag.main([str(tmp_path / "dive"), str(root), "--every", "0.4"]) == 0
    images = sorted((root / "images").rglob("front-*.jpg"))
    assert {p.parent.name for p in images} == {"dive-0", "dive-1"}
    assert 4 <= len(images) <= 6
    assert 4 <= len(list((root / "between").rglob("front-*.jpg"))) <= 6
    [down] = (root / "images").rglob("down-*.jpg")
    assert np.abs(cv2.imread(str(down))[500, 600].astype(int) - (50, 100, 200)).max() < 8
    with pytest.raises(FileNotFoundError):
        dataset.read(root)
    dataset.check_names(root)  # which it has for the tool that people label with
    assert (root / "data.yaml").is_file()

    labelled = root / dataset.label_file(images[0].relative_to(root).as_posix())
    labelled.parent.mkdir(parents=True)
    labelled.write_text("0 0.5 0.5 0.25 0.5\n")
    [frame], sessions = dataset.read(root)
    assert sessions["dive-0"].floor == pytest.approx(-3.0, abs=1e-3)
    assert sessions["dive-1"].floor is None  # it did not move
    every, _ = dataset.read(root, unlabelled=True)
    assert len(every) > 9 and sum(f.labels is None for f in every) == len(every) - 1
    assert frame.labels[0].label == "gate"
    np.testing.assert_allclose(frame.labels[0].box, [720.0, 270.0, 1200.0, 810.0])
    optical = base(1.02) @ VEHICLE.pose("front_camera_optical")
    np.testing.assert_allclose(frame.view.position, optical.xyz, atol=1e-3)
    np.testing.assert_allclose(frame.view.rotation, optical.M[:3, :3], atol=1e-5)
    # The calibration was made at half the size
    assert frame.view.matrix[0, 0] == pytest.approx(1360.0)
    assert frame.view.distortion[0] == pytest.approx(0.1)


def test_a_recording_that_was_cut_off_says_how_to_mend_it(tmp_path):
    record(tmp_path / "dive", [(1.0, "altitude", Range())])
    (tmp_path / "dive/metadata.yaml").unlink()
    for main in (from_bag.main, from_sim.main):
        with pytest.raises(SystemExit, match="ros2 bag reindex"):
            main([str(tmp_path / "dive"), str(tmp_path / "set")])
        with pytest.raises(SystemExit, match="no recording"):
            main([str(tmp_path / "other"), str(tmp_path / "set")])


def test_between_two_poses():
    poses = [(1.0, at(0.0, 0.0, 0.0, 0.0).M), (1.1, at(1.0, 0.0, 0.0, 0.2).M)]
    assert from_bag.between(poses, 1.025).xyz == pytest.approx((0.25, 0.0, 0.0))
    assert from_bag.between(poses, 1.05).rpy[2] == pytest.approx(0.1, abs=1e-3)
    assert math.isclose(np.linalg.det(from_bag.between(poses, 1.05).M[:3, :3]), 1.0)
    assert from_bag.between(poses, 0.9) is None
    assert from_bag.between(poses, 1.2) is None
