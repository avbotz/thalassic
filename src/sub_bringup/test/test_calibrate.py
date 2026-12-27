"""The camera calibration, on pictures of a chessboard made with a lens that is known."""

import math

import cv2
import numpy as np
import pytest
import rosbag2_py
import yaml
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, Image

from sub_bringup import calibrate

BOARD = (8, 5)  # inner corners
SIZE = (640, 480)
K = np.array([[560.0, 0.0, 325.0], [0.0, 562.0, 236.0], [0.0, 0.0, 1.0]])
SQUARE = 60  # [px] in the flat picture of the board
# Turned about x and y [deg], and where its middle is in the picture, for each view
POSES = [
    *((25 * i, 25 * j, 320 + 60 * i, 240 + 40 * j) for i in (-1, 0, 1) for j in (-1, 0, 1)),
    *((20 * i, -20 * j, 320 + 150 * i, 240 + 110 * j) for i in (-1, 1) for j in (-1, 1)),
]


def flat() -> np.ndarray:
    """The board with a white edge."""
    rows, columns = np.indices((BOARD[1] + 1, BOARD[0] + 1))
    squares = np.where((rows + columns) % 2, 255, 0).astype(np.uint8)
    board = cv2.resize(squares, None, fx=SQUARE, fy=SQUARE, interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(board, *[SQUARE] * 4, cv2.BORDER_CONSTANT, value=255)


def picture(about_x: float, about_y: float, u: float, v: float, distance=14.0) -> np.ndarray:
    """What the lens sees of it, `distance` squares away."""
    turned = cv2.Rodrigues(np.radians([about_x, 0.0, 0.0]))[0]
    turned = cv2.Rodrigues(np.radians([0.0, about_y, 0.0]))[0] @ turned
    middle = distance * np.linalg.inv(K) @ [u, v, 1.0]
    # From the flat picture's pixels to squares about its middle
    half = np.array([BOARD[0] + 3, BOARD[1] + 3]) / 2
    squares = np.array([[1 / SQUARE, 0, -half[0]], [0, 1 / SQUARE, -half[1]], [0, 0, 1]])
    to_picture = K @ np.column_stack([turned[:, 0], turned[:, 1], middle]) @ squares
    seen = cv2.warpPerspective(flat(), to_picture, SIZE, flags=cv2.INTER_AREA, borderValue=110)
    noise = np.random.default_rng(1).normal(0.0, 3.0, seen.shape)
    return np.clip(cv2.GaussianBlur(seen, (3, 3), 0) + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def shown() -> list[np.ndarray]:
    return [picture(*pose) for pose in POSES]


def test_the_lens_is_found_again(shown):
    seen = calibrate.views([np.full(SIZE[::-1], 90, np.uint8), *shown], BOARD)
    assert len(seen) >= calibrate.ENOUGH
    assert len(calibrate.views([shown[0], shown[1], shown[0]], BOARD)) == 2  # nothing new
    found = calibrate.fit(seen, BOARD, SIZE)
    assert found.matrix[:2] == pytest.approx(K[:2], rel=0.02, abs=6.0)
    assert found.rms < 0.3 and np.abs(found.distortion).max() < 0.1
    fov = math.degrees(2 * math.atan(320 / 560))
    assert found.doubts(fov) == []
    # Twice the size: another lens
    assert "focal length" in found.doubts(2 * math.degrees(math.atan(640 / 560)))[0]


def test_a_board_that_was_hardly_moved_is_not_enough(shown):
    square_on = [picture(0, 0, 320 + 40 * i, 240, distance=28.0) for i in (-1, 0, 1)]
    doubts = "\n".join(calibrate.fit(calibrate.views(square_on, BOARD), BOARD, SIZE).doubts(60.0))
    assert "only 3 different views" in doubts and "tilted in only 0" in doubts
    assert "upper left" in doubts
    with pytest.raises(ValueError, match="found in 1 different places"):
        calibrate.fit(calibrate.views(shown[:1], BOARD), BOARD, SIZE)


def record(folder, topic, kind, messages) -> None:
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(folder), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    writer.create_topic(rosbag2_py.TopicMetadata(0, topic, kind, "cdr"))
    for i, message in enumerate(messages):
        writer.write(topic, serialize_message(message), int(i * 1e9))
    writer.close()


def jpeg(gray: np.ndarray) -> CompressedImage:
    return CompressedImage(format="jpeg", data=cv2.imencode(".jpg", gray)[1].tobytes())


def bayer(gray: np.ndarray) -> Image:
    height, width = gray.shape
    data = gray.tobytes()
    return Image(height=height, width=width, step=width, encoding="bayer_rggb8", data=data)


@pytest.mark.parametrize(
    "camera, topic, kind, convert",
    [
        # As the vehicle's bags have them
        ("front_camera", "image_raw/compressed", "sensor_msgs/msg/CompressedImage", jpeg),
        ("down_camera", "image_raw", "sensor_msgs/msg/Image", bayer),
    ],
)
def test_from_a_bag_to_the_file(tmp_path, capsys, shown, camera, topic, kind, convert):
    messages = [convert(gray) for gray in shown]
    record(tmp_path / "bag", f"/marlin_v3/{camera}/{topic}", kind, messages)
    out = tmp_path / "calibration" / f"{camera}.yaml"
    words = [camera, str(tmp_path / "bag"), "--board", "8x5", "--out", str(out)]
    assert calibrate.main(words) == 0, capsys.readouterr().out
    written = yaml.safe_load(out.read_text())
    assert (written["image_width"], written["image_height"]) == SIZE
    assert written["camera_matrix"]["data"][0] == pytest.approx(560.0, rel=0.02)
    assert written["distortion_coefficients"]["cols"] == 5
    assert written["projection_matrix"]["cols"] == 4

    out.unlink()
    assert calibrate.main([*words, "--to", "2"]) == 1 and not out.exists()
    said = capsys.readouterr().out
    assert "NOT TO BE TRUSTED" in said and "Nothing was written" in said


def test_the_bag_that_is_being_recorded(tmp_path, capsys):
    """The vehicle's goes on for as long as the stack runs, and has no metadata until then."""
    record(tmp_path / "bag", "/other", "sensor_msgs/msg/CompressedImage", [])
    (tmp_path / "bag" / "metadata.yaml").unlink()
    assert calibrate.main(["front_camera", str(tmp_path / "bag"), "--board", "9x6"]) == 1
    said = capsys.readouterr().err
    assert "recorder record false" in said and f"reindex {tmp_path / 'bag'}" in said
    assert calibrate.main(["front_camera", str(tmp_path / "bga"), "--board", "9x6"]) == 1
    assert "there is no bag" in capsys.readouterr().err


def test_a_bag_without_the_camera(tmp_path, capsys):
    record(tmp_path / "bag", "/other", "sensor_msgs/msg/CompressedImage", [])
    assert calibrate.main(["front_camera", str(tmp_path / "bag"), "--board", "9x6"]) == 1
    assert "has no /marlin_v3/front_camera/image_raw" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        calibrate.main(["front_camera", str(tmp_path), "--board", "9"])
