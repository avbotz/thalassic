import math

import cv2
import numpy as np
import pytest
from builtin_interfaces.msg import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Header

from sub_vision.camera import WAITING, Camera, Clock, intrinsics

S = 1_000_000_000
SIZE = (320, 240)
FOV = math.radians(70.4)


def header(time: int) -> Header:
    return Header(stamp=Time(sec=time // S, nanosec=time % S))


def raw(time=0, encoding="rgb8", pixels=None) -> Image:
    pixels = np.zeros((SIZE[1], SIZE[0], 3), np.uint8) if pixels is None else pixels
    height, width = pixels.shape[:2]
    data = pixels.tobytes()
    return Image(
        header=header(time),
        height=height,
        width=width,
        encoding=encoding,
        step=len(data) // height,
        data=data,
    )


def jpeg(time=0, size=SIZE) -> CompressedImage:
    image = np.full((size[1], size[0], 3), (20, 120, 220), np.uint8)
    return CompressedImage(
        header=header(time), format="jpeg", data=cv2.imencode(".jpg", image)[1].tobytes()
    )


def calibration(width=1920, height=1080, focal=1361.0, model="plumb_bob") -> CameraInfo:
    k = [focal, 0.0, width / 2, 0.0, focal, height / 2, 0.0, 0.0, 1.0]
    return CameraInfo(
        width=width, height=height, distortion_model=model, d=[0.1, 0.0, 0.0, 0.0, 0.0], k=k
    )


def test_a_calibration_is_used_as_it_is():
    matrix, distortion, problem = intrinsics(calibration(), (1920, 1080), FOV)
    assert matrix[0, 0] == 1361.0 and distortion[0] == 0.1 and not problem


def test_a_calibration_at_another_size_of_the_same_shape_is_scaled():
    matrix, distortion, problem = intrinsics(calibration(1280, 720, 900.0), (1920, 1080), FOV)
    np.testing.assert_allclose(matrix, [[1350, 0, 960], [0, 1350, 540], [0, 0, 1]])
    assert distortion[0] == 0.1 and not problem


@pytest.mark.parametrize(
    "info, says",
    [
        (None, "no camera_info"),
        (calibration(focal=0.0), "not calibrated"),
        (calibration(focal=math.nan), "not calibrated"),
        (calibration(640, 480), "calibrated at 640x480, not 1920x1080"),
        (calibration(model="equidistant"), "equidistant"),
    ],
)
def test_without_a_calibration_that_fits_it_is_nominal_and_says_so(info, says):
    matrix, distortion, problem = intrinsics(info, (1920, 1080), FOV)
    assert says in problem and not distortion.any()
    np.testing.assert_allclose(matrix, [[1360.9, 0, 960], [0, 1360.9, 540], [0, 0, 1]], atol=0.1)
    matrix, _, problem = intrinsics(info, (1920, 1080), 0.0)
    assert matrix is None and "field of view" in problem


def stamps(clock: Clock, off: float, count: int, late=0.06, start=100.0) -> list[float]:
    """How far from the truth [s] the corrected stamps of a camera are whose clock is ``off``."""
    errors = []
    for i in range(count):
        now = start + i / 24
        taken = now - late - 0.03 * (i % 3)
        corrected = clock.correct(int((taken + off) * S), int(now * S), now)
        errors.append(corrected / S - taken)
    return errors


@pytest.mark.parametrize("off", [-3600.0, -1.5, 5.0, 3600.0])
def test_a_clock_that_is_off_is_corrected(off):
    clock = Clock()
    errors = stamps(clock, off, 24)
    assert errors[0] == pytest.approx(off)  # one frame does not prove it
    assert np.abs(errors[5:]).max() < 0.02
    assert clock.offset == pytest.approx(-off, abs=0.02)


def test_a_clock_that_is_right_is_left_alone():
    for late in (0.0, 0.06, 0.6):
        clock = Clock()
        assert np.abs(stamps(clock, 0.0, 48, late)).max() < 1e-6 and clock.offset == 0.0


def test_a_restarted_driver_ends_the_correction_and_a_step_starts_it():
    clock = Clock()
    stamps(clock, -3600.0, 24, start=100.0)
    assert np.abs(stamps(clock, 0.0, 1, start=101.0)).max() < 1e-6 and clock.offset == 0.0
    errors = stamps(clock, -3600.0, 72, start=102.0)
    assert abs(errors[-1]) < 0.02


def camera(info=True) -> Camera:
    c = Camera("front", FOV)
    c.info = calibration(*SIZE) if info else None
    return c


def times(c: Camera) -> list[int]:
    return [frame.time for frame in c._waiting]


def test_the_newest_frame_with_a_pose_goes_first():
    c = camera()
    for i in range(3):
        c.receive(raw(i * S // 24), i * S // 24, i / 24)
    odometry = S // 24  # has reached the second frame
    frame = c.next(lambda f: f.time <= odometry, S // 12)
    assert frame.time == S // 24 and times(c) == [2 * S // 24]
    assert c.dropped == {"newer came": 1} and not c.why
    assert c.next(lambda f: f.time <= odometry, S // 12) is None and c.waiting


def test_frames_without_a_pose_do_not_pile_up():
    c = camera()
    for i in range(WAITING + 6):
        c.receive(raw(i * S // 24), i * S // 24, i / 24)
    assert len(times(c)) == WAITING and c.received == WAITING + 6
    assert c.next(lambda _: False, 2 * S) is None
    assert not c.waiting and c.dropped == {"newer came": 6, "no pose": WAITING}


@pytest.mark.parametrize("rate", [5, 24, 30])
def test_frames_that_nobody_could_place_were_not_just_overtaken(rate):
    c = camera()
    for i in range(2 * rate):
        now = i * S // rate
        c.receive(raw(now), now, i / rate)
        for later in (0, S // 100, S // 50):  # as often as the worker looks
            assert c.next(lambda _: False, now + later) is None
    assert set(c.dropped) == {"no pose"} and c.why == "no pose"
    assert c.next(lambda _: True, 2 * S) is not None


@pytest.mark.parametrize("lag", [0.0, 0.1, 0.2, 0.3, 0.45])
def test_odometry_may_be_almost_half_a_second_behind(lag):
    """At 24 Hz: every frame is placed as soon as odometry has reached it."""
    c, ages = camera(), []
    for i in range(48):
        now = i / 24
        c.receive(raw(int(now * S)), int(now * S), now)
        if frame := c.next(lambda f, now=now: f.time <= (now - lag) * S, int(now * S)):
            ages.append(now - frame.time / S)
    assert len(ages) >= 47 - lag * 24 and max(ages) < lag + 0.05
    assert not c.dropped


def test_a_new_camera_gets_a_moment_to_say_its_calibration():
    c = camera(info=False)
    c.receive(raw(0), 0, 10.0)
    assert c.next(lambda _: True, 0) is None
    c.info = calibration(*SIZE)
    assert c.next(lambda _: True, 0) is not None
    c = camera(info=False)
    for i in range(3):
        c.receive(raw(i * S), i * S, 10.0 + i)
    assert c.next(lambda _: True, 2 * S) is not None  # with nominal ones, then


def test_the_share_of_images_that_arrive():
    c = camera(info=False)
    assert c.arriving() == 1.0
    for i in range(20):
        c.calibrate(calibration(*SIZE))
        if i % 2:
            c.receive(raw(i), i, i / 24)
    assert c.arriving() == 0.5
    c.calibrate(calibration(*SIZE))
    assert c.arriving() == 1.0  # one says nothing


def test_every_encoding_reads_as_bgr():
    c = camera()
    red = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    red[..., 0] = 200
    mosaic = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    mosaic[::2, ::2] = 200  # rggb
    for message in (
        raw(0, "rgb8", red),
        raw(0, "bgr8", red[..., ::-1]),
        raw(0, "bayer_rggb8", mosaic),
    ):
        c.receive(message, 0, 0.0)
        frame = c.next(lambda _: True, 0)
        assert c.size(frame) == SIZE
        image, scale = c.read(frame, 8.0)
        assert scale == 1 and image.shape == (SIZE[1], SIZE[0], 3)
        assert image[120, 160, 2] > 150 and image[120, 160, 0] < 20
    c.receive(raw(0, "mono8", mosaic), 0, 0.0)
    assert c.read(c.next(lambda _: True, 0), 1.0)[0].shape == (SIZE[1], SIZE[0], 3)
    padded = raw(0, "rgb8", np.pad(red, ((0, 0), (0, 4), (0, 0))))  # rows longer than the image
    padded.width = SIZE[0]
    c.receive(padded, 0, 0.0)
    image, _ = c.read(c.next(lambda _: True, 0), 1.0)
    assert image.shape == (SIZE[1], SIZE[0], 3) and (image[..., 2] == 200).all()


def test_a_jpeg_is_read_no_larger_than_needed():
    c = camera()
    shapes = []
    for shrink in (4.5, 3.0, 1.9):
        c.receive(jpeg(size=(321, 241)), 0, 0.0)
        frame = c.next(lambda _: True, 0)
        assert c.size(frame) == (321, 241)
        image, scale = c.read(frame, shrink)
        assert abs(int(image[60, 40, 2]) - 220) < 5  # still BGR
        shapes.append((scale, image.shape[:2]))
    assert shapes == [(4, (61, 81)), (2, (121, 161)), (1, (241, 321))]


def test_a_jpeg_of_another_size_is_read_whole():
    c = camera()
    for size in (SIZE, (640, 480)):
        c.receive(jpeg(size=size), 0, 0.0)
        frame = c.next(lambda _: True, 0)
        before = c.size(frame)
        image, scale = c.read(frame, 2.0)
    assert before == SIZE and scale == 1 and image.shape[:2] == (480, 640)
    assert c.size(frame) == (640, 480)


def test_a_broken_jpeg_is_an_error():
    c = camera()
    c.receive(CompressedImage(header=header(0), format="jpeg", data=b"\xff\xd8 not really"), 0, 0.0)
    with pytest.raises(ValueError, match="jpeg"):
        c.size(c.next(lambda _: True, 0))
