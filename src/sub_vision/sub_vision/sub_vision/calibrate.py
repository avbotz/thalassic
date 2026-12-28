"""Calibrates a camera from a bag in which somebody showed it a chessboard.

    pixi run calibrate front_camera bags/2027-07-20_10-00-00 --board 9x6

Under water: the window and the water are part of the lens. For a minute or two, hold a stiff and
matt board so that it fills a third of the picture, tilt it every way by some 30 degrees, and take
it into every corner. --board is how many corners there are inside it, one less than squares each
way.

It writes calibration/<camera>.yaml beside the vehicle's description, which the next deploy takes.
"""

import argparse
import math
import os
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
import yaml
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image

from sub_description.vehicle import DEFAULT_VEHICLE, load_vehicle

CALIBRATIONS = Path(
    os.environ["PIXI_PROJECT_ROOT"],
    f"src/sub_description/vehicles/{DEFAULT_VEHICLE}/calibration",
)
IMAGE_INTERVAL = 500_000_000  # [ns]
MIN_MOVEMENT = 0.04
MIN_VIEWS = 3
MAX_FOCAL_DEVIATION = 0.01  # of the focal length: more if the board was hardly tilted
# Focal length by the lens's in air, 1.33 under water: far more if the board was never tilted
MIN_FOCAL_RATIO = 0.75
MAX_FOCAL_RATIO = 1.6


def read_images(bag: Path, camera: str) -> Iterator[np.ndarray]:
    topic = f"/{DEFAULT_VEHICLE}/{camera}/image_raw"
    types = {topic: Image, f"{topic}/compressed": CompressedImage}
    reader = rosbag2_py.SequentialReader()
    reader.open_uri(str(bag))
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(types)))
    bridge, due = CvBridge(), 0
    while reader.has_next():
        name, data, stamp, _ = reader.read_next_ext()
        if stamp < due:
            continue
        due = stamp + IMAGE_INTERVAL
        message = deserialize_message(data, types[name])
        if isinstance(message, CompressedImage):
            yield bridge.compressed_imgmsg_to_cv2(message, "mono8")
        else:
            yield bridge.imgmsg_to_cv2(message, "mono8")


def find_views(images: Iterable[np.ndarray], board: tuple[int, int]) -> list[np.ndarray]:
    views = []
    for image in images:
        found, corners = cv2.findChessboardCornersSB(
            image, board, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        min_movement = MIN_MOVEMENT * image.shape[1]
        if found and (not views or np.abs(corners - views[-1]).max() > min_movement):
            views.append(corners)
    return views


def camera_info(camera: str, size: tuple[int, int], matrix, distortion) -> dict:
    """As camera_info_manager reads it."""

    def as_yaml(array: np.ndarray) -> dict:
        return {"rows": array.shape[0], "cols": array.shape[1], "data": array.ravel().tolist()}

    return {
        "image_width": size[0],
        "image_height": size[1],
        "camera_name": camera,
        "camera_matrix": as_yaml(matrix),
        "distortion_model": "plumb_bob",
        "distortion_coefficients": as_yaml(distortion.reshape(1, 5)),
        "rectification_matrix": as_yaml(np.eye(3)),
        "projection_matrix": as_yaml(np.hstack([matrix, np.zeros((3, 1))])),
    }


def calibrate(
    views: list[np.ndarray], board: tuple[int, int], size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, float]:
    columns, rows = board
    corners = np.zeros((columns * rows, 3), np.float32)
    corners[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2)
    # Without k3, which runs wild where the board was not
    error, matrix, distortion, _, _, deviations, *_ = cv2.calibrateCameraExtended(
        [corners] * len(views), views, size, None, None, flags=cv2.CALIB_FIX_K3
    )
    focal_deviation = deviations[0, 0]
    print(
        f"{len(views)} views, focal length {matrix[0, 0]:.0f} +-{focal_deviation:.1f} px, "
        f"corners off by {error:.2f} px"
    )
    return matrix, distortion, focal_deviation


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("camera", choices=["front_camera", "down_camera"])
    parser.add_argument("bag", type=Path)
    parser.add_argument("--board", required=True, metavar="9x6", help="its inner corners")
    args = parser.parse_args()
    columns, rows = map(int, args.board.split("x"))

    described = load_vehicle().devices[args.camera].camera
    size = (described.width, described.height)
    views = find_views(read_images(args.bag, args.camera), (columns, rows))
    if len(views) < MIN_VIEWS:
        sys.exit(f"The whole board was found in only {len(views)} places")
    matrix, distortion, focal_deviation = calibrate(views, (columns, rows), size)
    focal_length = matrix[0, 0]
    in_air = described.width / 2 / math.tan(math.radians(described.horizontal_fov) / 2)
    is_plausible = MIN_FOCAL_RATIO < focal_length / in_air < MAX_FOCAL_RATIO
    if not is_plausible or focal_deviation > MAX_FOCAL_DEVIATION * focal_length:
        sys.exit("Not to be trusted: tilt the board more, and take it into every corner")

    file = CALIBRATIONS / f"{args.camera}.yaml"
    file.parent.mkdir(exist_ok=True)
    file.write_text(yaml.safe_dump(camera_info(args.camera, size, matrix, distortion)))
    print(f"Written to {file}. Commit it, and deploy")


if __name__ == "__main__":
    main()
