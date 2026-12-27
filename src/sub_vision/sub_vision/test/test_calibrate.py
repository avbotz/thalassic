"""The camera calibration, on pictures of a chessboard made with a lens that is known."""

import cv2
import numpy as np
import pytest
import rosbag2_py
import yaml
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, Image

from sub_vision import calibrate

BOARD = (8, 5)  # inner corners
FOCAL_LENGTH = 1120.0  # [px]
SQUARE = 60  # [px] in the flat picture of the board
# Turned about x and y [deg], and where its middle is from the picture's, in parts of its size
WELL_SHOWN = [
    *((25 * i, 25 * j, 0.1 * i, 0.1 * j) for i in (-1, 0, 1) for j in (-1, 0, 1)),
    *((20 * i, -20 * j, 0.24 * i, 0.24 * j) for i in (-1, 1) for j in (-1, 1)),
]
NOT_TILTED = [(0, 0, 0.1 * i, 0.1 * j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
HARDLY_TILTED = [
    (3 * (-1) ** i, 3 * (-1) ** (i // 2), *place) for i, (_, _, *place) in enumerate(NOT_TILTED)
]


def flat() -> np.ndarray:
    """The board with a white edge."""
    rows, columns = np.indices((BOARD[1] + 1, BOARD[0] + 1))
    squares = np.where((rows + columns) % 2, 255, 0).astype(np.uint8)
    board = cv2.resize(squares, None, fx=SQUARE, fy=SQUARE, interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(board, *[SQUARE] * 4, cv2.BORDER_CONSTANT, value=255)


def picture(size, about_x: float, about_y: float, right: float, down: float) -> np.ndarray:
    """What the lens sees of it, 14 squares away."""
    width, height = size
    K = np.array([[FOCAL_LENGTH, 0, width / 2], [0, FOCAL_LENGTH, height / 2], [0, 0, 1]])
    turned = cv2.Rodrigues(np.radians([about_x, 0.0, 0.0]))[0]
    turned = cv2.Rodrigues(np.radians([0.0, about_y, 0.0]))[0] @ turned
    middle = 14.0 * np.linalg.inv(K) @ [(0.5 + right) * width, (0.5 + down) * height, 1.0]
    # From the flat picture's pixels to squares about its middle
    half = np.array([BOARD[0] + 3, BOARD[1] + 3]) / 2
    squares = np.array([[1 / SQUARE, 0, -half[0]], [0, 1 / SQUARE, -half[1]], [0, 0, 1]])
    to_picture = K @ np.column_stack([turned[:, 0], turned[:, 1], middle]) @ squares
    seen = cv2.warpPerspective(flat(), to_picture, size, flags=cv2.INTER_AREA, borderValue=110)
    noise = np.random.default_rng(1).normal(0.0, 3.0, seen.shape)
    return np.clip(cv2.GaussianBlur(seen, (3, 3), 0) + noise, 0, 255).astype(np.uint8)


def jpeg(gray: np.ndarray) -> CompressedImage:
    colour = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    data = cv2.imencode(".jpg", colour)[1].tobytes()
    return CompressedImage(format="rgb8; jpeg compressed bgr8", data=data)


def bayer(gray: np.ndarray) -> Image:
    height, width = gray.shape
    data = gray.tobytes()
    return Image(height=height, width=width, step=width, encoding="bayer_rggb8", data=data)


# As the vehicle's bags have them
CAMERAS = {
    "front_camera": ((1920, 1080), "image_raw/compressed", CompressedImage, jpeg),
    "down_camera": ((1280, 1024), "image_raw", Image, bayer),
}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Calibrates a camera that was shown the board in these poses, a second each."""

    def run(camera: str, poses) -> dict:
        size, topic, kind, convert = CAMERAS[camera]
        writer = rosbag2_py.SequentialWriter()
        writer.open(
            rosbag2_py.StorageOptions(uri=str(tmp_path / "bag"), storage_id="mcap"),
            rosbag2_py.ConverterOptions("cdr", "cdr"),
        )
        topic = f"/marlin_v3/{camera}/{topic}"
        type_name = f"sensor_msgs/msg/{kind.__name__}"
        writer.create_topic(rosbag2_py.TopicMetadata(0, topic, type_name, "cdr"))
        for i, pose in enumerate(poses):
            message = convert(picture(size, *pose))
            writer.write(topic, serialize_message(message), int((i + 1) * 1e9))
        writer.close()

        monkeypatch.setattr(calibrate, "CALIBRATIONS", tmp_path / "calibration")
        monkeypatch.setattr(
            "sys.argv", ["calibrate", camera, str(tmp_path / "bag"), "--board", "8x5"]
        )
        calibrate.main()
        return yaml.safe_load((tmp_path / "calibration" / f"{camera}.yaml").read_text())

    return run


@pytest.mark.parametrize("camera", CAMERAS)
def test_the_lens_is_found_again(run, camera):
    written = run(camera, WELL_SHOWN)
    width, height = CAMERAS[camera][0]
    assert (written["image_width"], written["image_height"]) == (width, height)
    fx, _, cx, _, fy, cy, *_ = written["camera_matrix"]["data"]
    assert (fx, fy) == pytest.approx((FOCAL_LENGTH, FOCAL_LENGTH), rel=0.02)
    assert (cx, cy) == pytest.approx((width / 2, height / 2), abs=0.02 * width)
    assert np.abs(written["distortion_coefficients"]["data"]).max() < 0.1
    assert written["projection_matrix"]["cols"] == 4


@pytest.mark.parametrize(
    "poses, complaint",
    [
        (NOT_TILTED, "tilt the board more"),
        (HARDLY_TILTED, "tilt the board more"),
        ([], "in only 0 places"),
    ],
)
def test_a_board_that_was_shown_badly_writes_nothing(run, tmp_path, poses, complaint):
    with pytest.raises(SystemExit, match=complaint):
        run("down_camera", poses)
    assert not (tmp_path / "calibration").exists()
