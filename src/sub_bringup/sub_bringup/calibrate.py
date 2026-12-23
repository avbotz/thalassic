"""Works out a camera's calibration from a bag in which somebody showed it a chessboard.

    calibrate front_camera bags/2027-07-20_10-00-00_marlin_v3 --board 9x6
    calibrate down_camera BAG --board 9x6 --from 90 --to 180     only these seconds of it

Under water: the window and the water are part of the lens. Record a minute or two in which a diver
holds the board, stiff and matt, so that it fills a third of the picture or more, tilts it every way
by some 30 degrees, and takes it into every corner. The size of its squares does not matter, but
--board does: how many corners there are inside it, one less than squares each way.

It writes calibration/<camera>.yaml beside the vehicle's description, which the stack takes from the
next build on: commit it. If it is not to be trusted it says why and writes nothing.
"""

import argparse
import math
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
import yaml
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image

from sub_bringup import workspace
from sub_bringup.checks import FOCAL
from sub_description.vehicle import load_vehicle

# How far, of the picture's width, a board must have moved to count as another view
MOVED = 0.04
VIEWS, ENOUGH = 60, 12  # used at most, and needed
RMS = 0.6  # [px] at 1000 px of width: how well the corners must fit
TILTED = 15.0  # [deg]: only a board that is not seen square on tells the focal length
THIRDS = (
    ("upper left", "top", "upper right"),
    ("left", "middle", "right"),
    ("lower left", "bottom", "lower right"),
)


@dataclass(frozen=True)
class Calibration:
    size: tuple[int, int]  # width, height
    matrix: np.ndarray  # 3x3
    distortion: np.ndarray  # plumb_bob: k1, k2, p1, p2, k3
    rms: float  # [px]
    views: int
    tilted: int  # views in which the board was
    unseen: tuple[str, ...]  # where in the picture it never was

    def doubts(self, horizontal_fov: float) -> list[str]:
        """`horizontal_fov`: the lens's in air [deg]."""
        doubts = []
        if self.views < ENOUGH:
            doubts.append(
                f"only {self.views} different views, it takes {ENOUGH}: move it about more"
            )
        if self.tilted < ENOUGH // 3:
            doubts.append(f"tilted in only {self.tilted} of them: the focal length is a guess")
        if self.unseen:
            doubts.append(f"never in the picture's {', '.join(self.unseen)}: there it is a guess")
        if (rms := self.rms * 1000 / self.size[0]) > RMS:
            doubts.append(f"the corners are off by {rms:.1f} px in 1000: blurred, or a bent board")
        nominal = self.size[0] / 2 / math.tan(math.radians(horizontal_fov) / 2)
        if not FOCAL[0] <= self.matrix[0, 0] / nominal <= FOCAL[1]:
            doubts.append(
                f"a focal length of {self.matrix[0, 0]:.0f} px, and the lens's is {nominal:.0f}"
            )
        return doubts


def corners(gray: np.ndarray, board: tuple[int, int]) -> np.ndarray | None:
    """(N, 2) in pixels, or None if the whole board is not to be seen."""
    found, points = cv2.findChessboardCornersSB(gray, board, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return points.reshape(-1, 2) if found else None


def views(pictures: Iterable[np.ndarray], board: tuple[int, int]) -> list[np.ndarray]:
    """The corners in those that show the board somewhere new."""
    seen = []
    for gray in pictures:
        points = corners(gray, board)
        if points is None:
            continue
        # It may be found from its other end.
        moved = (min(np.abs(points - p).max(), np.abs(points[::-1] - p).max()) for p in seen)
        if min(moved, default=math.inf) > MOVED * gray.shape[1]:
            seen.append(points)
            if len(seen) == VIEWS:
                break
    return seen


def fit(seen: Sequence[np.ndarray], board: tuple[int, int], size: tuple[int, int]) -> Calibration:
    """Raises ValueError with too few."""
    if len(seen) < 3:
        raise ValueError(
            f"the whole board was found in {len(seen)} different places, it takes {ENOUGH}"
        )
    plane = np.zeros((board[0] * board[1], 3), np.float32)
    plane[:, :2] = np.mgrid[: board[0], : board[1]].T.reshape(-1, 2)  # in squares

    def solve(seen):
        # Without k3: it runs wild where the board was not.
        return cv2.calibrateCameraExtended(
            [plane] * len(seen), seen, size, None, None, flags=cv2.CALIB_FIX_K3
        )

    errors = solve(seen)[7].ravel()
    seen = [
        points for points, error in zip(seen, errors, strict=True) if error < 3 * np.median(errors)
    ]
    rms, matrix, distortion, turned, *_ = solve(seen)
    # Between the board's normal and the line of sight, which for this purpose is the camera's axis
    tilts = [math.degrees(math.acos(min(1.0, abs(cv2.Rodrigues(r)[0][2, 2])))) for r in turned]
    where = np.minimum(np.concatenate(seen) * 3 // np.array(size), 2).astype(int)
    seen_at = {(row, column) for column, row in where}
    unseen = (THIRDS[r][c] for r in range(3) for c in range(3) if (r, c) not in seen_at)
    return Calibration(
        size,
        matrix,
        distortion.ravel()[:5],
        rms,
        len(seen),
        sum(t > TILTED for t in tilts),
        tuple(unseen),
    )


def write(path: Path, camera: str, found: Calibration) -> None:
    """As camera_info_manager reads it."""

    def matrix(rows: int, values) -> dict:
        data = [float(value) for value in np.asarray(values).ravel()]
        return {"rows": rows, "cols": len(data) // rows, "data": data}

    path.parent.mkdir(parents=True, exist_ok=True)
    text = {
        "image_width": found.size[0],
        "image_height": found.size[1],
        "camera_name": camera,
        "camera_matrix": matrix(3, found.matrix),
        "distortion_model": "plumb_bob",
        "distortion_coefficients": matrix(1, found.distortion),
        "rectification_matrix": matrix(3, np.eye(3)),
        "projection_matrix": matrix(3, np.hstack([found.matrix, np.zeros((3, 1))])),
    }
    path.write_text(yaml.safe_dump(text, sort_keys=False))


def pictures(
    bag: Path, topic: str, every: float, since: float, until: float
) -> Iterator[np.ndarray]:
    """One every so many seconds, grey, from `topic` or its compressed copy. Raises ValueError if the
    bag has neither."""
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=""),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    there = {t.name for t in reader.get_all_topics_and_types()} & {topic, f"{topic}/compressed"}
    if not there:
        raise ValueError(f"{bag} has no {topic}, nor its compressed copy")
    topic = min(there)  # the raw one if there is a choice
    kind = CompressedImage if topic.endswith("/compressed") else Image
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    bridge, began, due = CvBridge(), None, since
    while reader.has_next():
        _, data, stamp = reader.read_next()
        began = stamp if began is None else began
        now = (stamp - began) * 1e-9
        if now > until:
            return
        if now < due:
            continue
        due = now + every
        message = deserialize_message(data, kind)
        if kind is CompressedImage:
            image = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_GRAYSCALE)
        else:
            image = cv2.cvtColor(bridge.imgmsg_to_cv2(message, "bgr8"), cv2.COLOR_BGR2GRAY)
        if image is not None:
            yield image


def _board(text: str) -> tuple[int, int]:
    columns, _, rows = text.partition("x")
    if not (columns.isdigit() and rows.isdigit() and min(int(columns), int(rows)) > 2):
        raise argparse.ArgumentTypeError(f"{text} is not like 9x6: the corners inside it")
    return int(columns), int(rows)


def main(argv=None) -> int:
    doc = (__doc__ or "").partition("\n\n")
    parser = argparse.ArgumentParser(
        prog="calibrate",
        description=doc[0],
        epilog=doc[2],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("camera", choices=["front_camera", "down_camera"])
    parser.add_argument("bag", type=Path)
    parser.add_argument(
        "--board", type=_board, required=True, metavar="9x6", help="its inner corners"
    )
    parser.add_argument("--from", dest="since", type=float, default=0.0, metavar="S", help="[s]")
    parser.add_argument("--to", dest="until", type=float, default=math.inf, metavar="S", help="[s]")
    parser.add_argument("--every", type=float, default=0.5, help="seconds between pictures")
    parser.add_argument("--robot", default="marlin_v3", help="whose camera")
    parser.add_argument("--out", type=Path, help="instead of the vehicle description's file")
    parser.add_argument("--anyway", action="store_true", help="write it, trusted or not")
    args = parser.parse_args(argv)

    folder = workspace.root() / "src" / "sub_description" / "vehicles" / args.robot / "calibration"
    path = args.out or folder / f"{args.camera}.yaml"
    size, looked = (0, 0), 0

    def counted() -> Iterator[np.ndarray]:
        nonlocal size, looked
        topic = f"/{args.robot}/{args.camera}/image_raw"
        for gray in pictures(args.bag, topic, args.every, args.since, args.until):
            size, looked = (gray.shape[1], gray.shape[0]), looked + 1
            yield gray

    print(f"Looking for the board every {args.every:g} s: a long bag takes minutes", flush=True)
    try:
        seen = views(counted(), args.board)
        print(f"{looked} pictures, and the board in {len(seen)} different places")
        found = fit(seen, args.board, size)
    except (RuntimeError, ValueError) as error:  # rosbag2's are the former
        print(f"calibrate: {error}", file=sys.stderr)
        return 1
    fx, fy, cx, cy = found.matrix[[0, 1, 0, 1], [0, 1, 2, 2]]
    print(
        f"focal length {fx:.0f}, {fy:.0f} px, centre {cx:.0f}, {cy:.0f}, corners fit to {found.rms:.2f} px"
    )
    described = load_vehicle(args.robot).devices[args.camera].camera
    if doubts := found.doubts(described.horizontal_fov):
        print("NOT TO BE TRUSTED:", *doubts, sep="\n  ")
        if not args.anyway:
            print("Nothing was written: record it again, or add --anyway.")
            return 1
    write(path, args.camera, found)
    print(f"Written to {path}. Commit it, and build or deploy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
