# ruff: noqa: E402
"""Pictures out of the vehicle's bags, which come with where the camera was."""

import math
from copy import deepcopy

import cv2
import dataset
import numpy as np
import pytest

rosbag2_py = pytest.importorskip("rosbag2_py")

import from_bag
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Pose, Quaternion
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Range

from sub_control_interfaces.msg import PoseReset
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.truth import at

VEHICLE = load_vehicle("marlin_v3")


def stamped(message, stamp: float):
    message = deepcopy(message)
    message.header.stamp = Time(sec=int(stamp), nanosec=round(stamp % 1.0 * 1e9))
    return message


def odometry(pose: Transform) -> Odometry:
    """Of a level vehicle."""
    (x, y, z), half = map(float, pose.xyz), pose.rpy[2] / 2.0
    message = Odometry()
    message.pose.pose = Pose(
        position=Point(x=x, y=y, z=z),
        orientation=Quaternion(z=math.sin(half), w=math.cos(half)),
    )
    return message


def picture(image: np.ndarray) -> CompressedImage:
    data = cv2.imencode(".jpg", image)[1].tobytes()
    return CompressedImage(format="rgb8; jpeg compressed bgr8", data=data)


def record(bag, messages: list[tuple[float, str, object]]) -> None:
    """Messages by when they came and on which of the vehicle's topics."""
    writer = rosbag2_py.SequentialWriter()
    options = rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap")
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
    with pytest.raises(SystemExit, match="ros2 bag reindex"):
        from_bag.main([str(tmp_path / "dive"), str(tmp_path / "set")])
    with pytest.raises(SystemExit, match="no recording"):
        from_bag.main([str(tmp_path / "other"), str(tmp_path / "set")])


def test_between_two_poses():
    poses = [(1.0, at(0.0, 0.0, 0.0, 0.0).M), (1.1, at(1.0, 0.0, 0.0, 0.2).M)]
    assert from_bag.between(poses, 1.025).xyz == pytest.approx((0.25, 0.0, 0.0))
    assert from_bag.between(poses, 1.05).rpy[2] == pytest.approx(0.1, abs=1e-3)
    assert math.isclose(np.linalg.det(from_bag.between(poses, 1.05).M[:3, :3]), 1.0)
    assert from_bag.between(poses, 0.9) is None
    assert from_bag.between(poses, 1.2) is None
