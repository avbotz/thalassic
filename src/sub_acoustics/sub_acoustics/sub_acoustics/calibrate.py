"""Measure the hydrophone channels' own phases from a recorded turn on the spot, for ping_detector.

    ros2 run sub_acoustics calibrate <bag> [--out hydrophones.yaml] [--bearing 0]

Uncalibrated, bearings are 4 degrees off or more, however well they repeat. With a pinger sounding a
few metres away, record a slow turn all the way around on the spot, over 8 pings or more:

    ros2 bag record /marlin_v3/acoustics/ping /tf /tf_static

The phases go into the file by frequency, next to those already there: turn once for each frequency
the pinger may have. The launch files use calibration/hydrophones.yaml beside the vehicle's
description, src/sub_description/vehicles/marlin_v3, as it was at the last build.
"""

import argparse
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer

from sub_acoustics.calibration import (
    Calibration,
    compare,
    fit,
    read_offsets,
    write_offsets,
)
from sub_acoustics.locator import wrap
from sub_acoustics_interfaces.msg import Ping
from sub_description.vehicle import load_vehicle

FREQUENCY_STEP = 500.0  # [Hz] a pinger's can be set in
SWAPPED = 0.005  # [m] off is another hydrophone's signal, not a crooked mount
INVERTED = 2.0  # [rad]


def read_bag(bag: Path, robot: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each ping's frequency [Hz], phases, and the array's heading [rad] in odom when it came."""
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=""),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    ping_topic, odom = f"/{robot}/acoustics/ping", f"{robot}/odom"
    reader.set_filter(rosbag2_py.StorageFilter(topics=[ping_topic, "/tf", "/tf_static"]))
    transforms = Buffer(cache_time=Duration(seconds=1e6))
    pings: list[Ping] = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == ping_topic:
            pings.append(deserialize_message(data, Ping))
            continue
        store = transforms.set_transform if topic == "/tf" else transforms.set_transform_static
        for transform in deserialize_message(data, TFMessage).transforms:
            store(transform, "bag")

    frequencies, phases, headings = [], [], []
    for ping in pings:
        stamp, frame = Time.from_msg(ping.header.stamp), ping.header.frame_id
        if np.isfinite(ping.phases).all() and transforms.can_transform(odom, frame, stamp):
            q = transforms.lookup_transform(odom, frame, stamp).transform.rotation
            frequencies.append(ping.frequency)
            phases.append(ping.phases)
            headings.append(
                np.arctan2(2.0 * (q.x * q.y + q.z * q.w), 1.0 - 2.0 * (q.y**2 + q.z**2))
            )
    if not headings:
        raise SystemExit(
            f"{bag}: {len(pings)} pings on {ping_topic}, none of them heard by every hydrophone and "
            f"with a pose in {odom}"
        )
    return np.array(frequencies), np.array(phases), np.array(headings)


def describe(calibration: Calibration, positions, bearing: float | None) -> list[str]:
    """For the operator. ``positions`` are the hydrophones' in the vehicle's description, and
    ``bearing`` [deg] the pinger's true one in odom, where these are known."""
    lines = [
        f"{calibration.used.sum()} of {len(calibration.used)} pings agree, "
        f"to {calibration.residual:.2f} rad"
    ]
    notes = [
        f"channel {channel}: {offset:+.2f} rad" + (", inverted?" if abs(offset) > INVERTED else "")
        for channel, offset in enumerate(calibration.offsets)
    ]
    if positions is None:
        return lines + notes
    azimuth, errors = compare(calibration, np.asarray(positions, dtype=float))
    lines += [
        f"{note}, {error * 1e3:.1f} mm from its place" + (", swapped?" if error > SWAPPED else "")
        for note, error in zip(notes, errors, strict=True)
    ]
    lines.append(f"pinger at {np.degrees(azimuth):.1f} degrees in odom")
    if bearing is not None and errors.max() <= SWAPPED:
        turned = np.degrees(wrap(np.radians(bearing) - azimuth))
        lines.append(f"add {turned:+.1f} degrees to the mount's yaw, counterclockwise from above")
    return lines


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bag", type=Path, help="the recorded turn (a rosbag2 directory)")
    parser.add_argument("--robot", default="marlin_v3")
    parser.add_argument(
        "--out", type=Path, default=Path("hydrophones.yaml"), help="the file to add the phases to"
    )
    parser.add_argument(
        "--bearing",
        type=float,
        help="the pinger's true bearing in odom [deg], which checks the array's mount: 0 if the "
        "vehicle pointed at it at the kill-switch release",
    )
    args = parser.parse_args(argv)

    try:
        array = load_vehicle(args.robot).devices.get("hydrophones")
        offsets = read_offsets(args.out) if args.out.exists() else {}
    except ValueError as e:
        raise SystemExit(str(e)) from e
    frequencies, phases, headings = read_bag(args.bag, args.robot)
    nominal = np.round(frequencies / FREQUENCY_STEP) * FREQUENCY_STEP
    done = 0
    for frequency in np.unique(nominal):
        print(f"{frequency / 1e3:.1f} kHz")
        heard = nominal == frequency
        try:
            calibration = fit(phases[heard], headings[heard])
            lines = describe(calibration, array and array.positions, args.bearing)
        except ValueError as e:
            print(f"  not calibrated: {e}")
            continue
        print("".join(f"  {line}\n" for line in lines), end="")
        offsets[float(frequency)] = calibration.offsets
        done += 1
    if not done:
        raise SystemExit("nothing calibrated")
    write_offsets(args.out, offsets)
    print(f"phases: {args.out}")


if __name__ == "__main__":
    main()
