"""Takes the cameras' pictures out of a run that was recorded on the vehicle, for people to label:

    python from_bag.py bags/2027-03-14_10-20-11 sets/march

Those to label are in sets/march/images; one belongs to the set once there is a file of labels for
it, if only an empty one: see dataset.py. The classes and corners to label, in their order, are in
sets/march/data.yaml. Each picture comes with where the camera was and its calibration
(frames.jsonl). So evaluate.py can follow the whole way to a prop, with the help of the pictures in
sets/march/between, which nobody has to look at. In the pixi environment, after a build.
"""

from __future__ import annotations

import argparse
import math
import sys
from bisect import bisect
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import dataset
import numpy as np
import rosbag2_py
import sources  # noqa: F401
import synth
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from sub_description.vehicle import Transform, Vehicle, load_vehicle
from sub_sim.ros import seconds, transform
from sub_vision.camera import intrinsics
from sub_vision.detection import View

APART = 0.2  # [s] poses farther apart than this say nothing of the time in between
# As sub_vision's node does it, the floor is what most of the DVL's altitudes say, counting from the
# deep end, one for every step of so many metres
FLOOR_STEP, FLOOR_PERCENTILE, FLOOR_SAMPLES = 0.1, 20, 10


@dataclass(frozen=True)
class Shot:
    """A picture, and where the camera's optical frame was."""

    camera: str
    stamp: float  # [s]
    jpeg: bytes
    pose: Transform
    info: CameraInfo | None
    run: int  # how often odom had been re-zeroed
    floor: float | None  # the pool's z, as far as the DVL has seen it


def shots(
    bag: Path,
    vehicle: Vehicle,
    every: float,
    odometry: str,
    base_link: Callable[[Transform], Transform] = lambda pose: pose,
    others: Mapping[str, Callable] | None = None,
) -> Iterator[Shot]:
    """One of each camera's every so many seconds. ``base_link`` makes that frame's pose of those in
    ``odometry``. ``others`` take topic and message of the topics that start as they are called."""
    types = {t.name: t.type for t in _open(bag).get_all_topics_and_types()}
    start, others = f"/{vehicle.name}/", dict(others or {})
    # As JPEGs, or raw as the vehicle records the down camera's
    images = {}
    for camera in synth.SIZES:
        raw = f"{start}{camera}_camera/image_raw"
        if name := next((name for name in (f"{raw}/compressed", raw) if name in types), None):
            images[name] = camera
    odometry, altitude, reset = (start + n for n in (odometry, "altitude", "control/pose_reset"))
    wanted = {*images, odometry, altitude, reset}
    topics = [name for name in types if name in wanted or name.startswith(tuple(others))]
    if odometry not in topics or not images:
        raise SystemExit(f"{bag} has no {odometry} or no pictures")
    kinds = {name: get_message(types[name]) for name in topics}
    # A calibration does not change, but the first one may come after the first pictures
    infos = {c: _first(bag, f"{start}{c}_camera/camera_info", types) for c in images.values()}
    reader = _open(bag, topics)

    dvl = vehicle.pose(vehicle.devices["dvl"].frame.removeprefix(start[1:]))
    poses: list[tuple[float, np.ndarray]] = []
    floors: list[np.ndarray] = []
    waiting: list[tuple[str, float, bytes]] = []
    last, run = dict.fromkeys(synth.SIZES, -math.inf), 0
    while reader.has_next():
        topic, data, _ = reader.read_next()
        message = deserialize_message(data, kinds[topic])
        if topic == odometry:
            stamp = seconds(message.header.stamp)
            poses.append((stamp, base_link(transform(message.pose.pose)).M))
            while waiting and waiting[0][1] <= stamp:
                camera, taken, jpeg = waiting.pop(0)
                if (pose := between(poses, taken)) is not None:
                    pose = pose @ vehicle.pose(f"{camera}_camera_optical")
                    floor = None
                    if len(floors) >= FLOOR_SAMPLES:
                        floor = float(np.percentile([z for *_, z in floors], FLOOR_PERCENTILE))
                    yield Shot(camera, taken, jpeg, pose, infos[camera], run, floor)
            del poses[:-50]
        elif topic in images:
            camera, stamp = images[topic], seconds(message.header.stamp)
            if stamp - last[camera] >= every:
                last[camera] = stamp
                waiting.append((camera, stamp, _jpeg(message)))
        elif topic == altitude:
            if poses and message.min_range <= message.range <= message.max_range:
                there = (Transform(poses[-1][1]) @ dvl).M
                at = there[:3, 3] - (0.0, 0.0, abs(there[2, 2]) * message.range)
                if not floors or math.dist(at[:2], floors[-1][:2]) >= FLOOR_STEP:
                    floors.append(at)
        elif topic == reset:
            for some in (poses, waiting, floors):
                some.clear()
            run += 1
        else:
            for name, take in others.items():
                if topic.startswith(name):
                    take(topic, message)


def finished(bag: Path) -> Path:
    """Or says what to do: the index is written last, so a recording that was cut off has none."""
    if not bag.is_dir():
        raise SystemExit(f"there is no recording {bag}")
    if not (bag / "metadata.yaml").is_file():
        raise SystemExit(f"{bag} was cut off. This mends it: ros2 bag reindex {bag}")
    return bag


def _open(bag: Path, topics: list[str] | None = None) -> rosbag2_py.SequentialReader:
    """At its start; with ``topics``, for those only."""
    reader = rosbag2_py.SequentialReader()
    formats = rosbag2_py.ConverterOptions("cdr", "cdr")
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=""), formats)
    if topics:
        reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    return reader


def _first(bag: Path, topic: str, types: Mapping[str, str]) -> CameraInfo | None:
    if topic not in types or not (reader := _open(bag, [topic])).has_next():
        return None
    return deserialize_message(reader.read_next()[1], get_message(types[topic]))


def _jpeg(message: Image | CompressedImage) -> bytes:
    if isinstance(message, CompressedImage):
        return bytes(message.data)
    image = CvBridge().imgmsg_to_cv2(message, "bgr8")
    return cv2.imencode(".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, 95))[1].tobytes()


def between(poses: list[tuple[float, np.ndarray]], stamp: float) -> Transform | None:
    """The pose at a time, if there is one not long before and one after."""
    i = bisect(poses, stamp, key=lambda p: p[0])
    if not 0 < i < len(poses) or poses[i][0] - poses[i - 1][0] > APART:
        return None
    (before, a), (after, b) = poses[i - 1], poses[i]
    mixed = a + (stamp - before) / (after - before) * (b - a)
    left, _, right = np.linalg.svd(mixed[:3, :3])
    mixed[:3, :3] = left @ right
    return Transform(mixed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("bag", type=Path)
    add("out", type=Path)
    add("--every", type=float, default=1.0, help="seconds between a camera's pictures to label")
    add("--rate", type=float, default=5.0, help="of its pictures a second, with those in between")
    add("--robot", default="marlin_v3")
    args = parser.parse_args(argv)

    vehicle, lines, count, views, floors = load_vehicle(args.robot), [], Counter(), {}, {}
    last = dict.fromkeys(synth.SIZES, -math.inf)
    for shot in shots(finished(args.bag), vehicle, 0.99 / args.rate, "odometry/filtered"):
        if shot.camera not in views:
            height, width = cv2.imdecode(np.frombuffer(shot.jpeg, np.uint8), 1).shape[:2]
            fov = math.radians(synth.SIZES[shot.camera][2])
            *lens, problem = intrinsics(shot.info, (width, height), fov)
            if problem:
                print(f"{shot.camera}: {problem}", file=sys.stderr)
            views[shot.camera] = *lens, (width, height)
        pose = shot.pose.M[:3, :3], np.array(shot.pose.xyz)
        view = View(shot.camera, shot.stamp, *pose, *views[shot.camera])
        # What was measured in another odom is of no use to it
        session = f"{args.bag.resolve().name}-{shot.run}"
        floors[session] = shot.floor
        folder = "between"
        if shot.stamp - last[shot.camera] >= 0.99 * args.every:
            folder, last[shot.camera] = "images", shot.stamp
            count[session] += 1
        name = f"{folder}/{session}/{shot.camera}-{len(lines):05d}.jpg"
        frame = dataset.Frame(name, session, shot.camera, view.size, None, view, shot.stamp)
        lines.append(dataset.write(args.out, frame, shot.jpeg))
    if not lines:
        raise SystemExit("no picture has the vehicle's pose at its time")
    sessions = {name: dataset.Session(floor=floor) for name, floor in floors.items()}
    dataset.save(args.out, lines, sessions)
    images = (args.out / "images").resolve()
    dataset.describe(args.out / "data.yaml", images, images)
    print(f"{count.total()} pictures to label in {args.out}/images: {', '.join(count)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
