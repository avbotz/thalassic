from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from sub_description.game import Game
from sub_vision.course import UNKNOWN_YAW_SIGMA
from sub_vision.estimate import LastingErrors
from sub_vision.frame import Features, Found, Frame, Thing, codes, disc
from sub_vision.lying import Lying
from sub_vision.our_course import NamedProp, by_picture
from sub_vision.pose import rot_z, wrap
from sub_vision.track import VOTE_EVERY, Track
from sub_vision.tracker import Measurement

MAX_USABLE_YAW_SIGMA = 0.5  # [rad]
TURNED_BY_BASKETS = 0.3  # [rad]
MAX_BASKET_OFFSET = 0.15  # [m]
RIGHT_WAY_ROUND = "right way round"
MOST_SAVED = 8.0
WAY_ROUND_VOTES = 6.0
MARGIN = 0.03  # [m]


class Tables(Lying):
    spacing = 2.0
    height_limits = (0.15, 1.55)
    reach = 2.0
    same_label_spacing = 0.6
    errors = LastingErrors(own=12)
    most = 4

    def __init__(self, game: Game, numbers: Iterator[int]):
        super().__init__(numbers)
        spec = game.props["table"]
        self.above_feet = spec["height"]
        baskets = spec["baskets"]
        bottom = baskets["rim"] - baskets["depth"]
        self.labels = frozenset(("table", *spec["basket_order"]))
        self.baskets = {
            art: np.array([sign * baskets["x"], 0.0, bottom])
            for sign, art in zip((1, -1), spec["basket_order"], strict=True)
        }
        # Turned, a square's box is up to 1.41 times as wide
        things = [Thing("table", disc((0.0, 0.0, 0.0), 1.2 * spec["size"]), middle=np.zeros(3))]
        size = 0.65 * min(baskets["size"])
        things += [Thing(art, disc(at, size), middle=at) for art, at in self.baskets.items()]
        self._features = Features(things, [0, 4, 8])

    def process(self, frame: Frame) -> list[Measurement]:
        if frame.view.camera == "front":
            # From the side the box is around the legs too
            frame.sigma[frame.codes == codes(("table",)), 3] = np.inf
        for track in self.tracks:
            if yaws := self._yaws(frame, track.mean):
                self._turn(track, yaws, frame.period)
        return super().process(frame)

    def _yaws(self, frame: Frame, at: np.ndarray) -> list[float]:
        yaws = []
        for d in frame.untaken(self.baskets):
            basket = self.baskets[frame.detections[d].label]
            middle = (frame.edges[d][:2] + frame.edges[d][2:]) / 2.0
            found = self.meets(frame, middle, at[2] + basket[2])
            if found is None:
                continue
            x, y = found[:2] - at[:2]
            if abs(math.hypot(x, y) - abs(basket[0])) < MAX_BASKET_OFFSET:
                yaws.append(math.atan2(y, x) if basket[0] > 0.0 else math.atan2(-y, -x))
        return yaws

    @staticmethod
    def _turn(track: Track, yaws: list[float], period: float) -> None:
        best, votes = track.estimates[0], track.votes
        if best.covariance[3, 3] >= MAX_USABLE_YAW_SIGMA**2:
            best.mean[3] = yaws[0]
            best.covariance[3], best.covariance[:, 3], best.along[3] = 0.0, 0.0, 0.0
            best.covariance[3, 3] = TURNED_BY_BASKETS**2
            votes.clear()
        agreed = float(np.mean(np.cos(np.array(yaws) - best.mean[3])))
        saved = votes.counts[RIGHT_WAY_ROUND] + agreed * min(1.0, period / VOTE_EVERY)
        votes.counts[RIGHT_WAY_ROUND] = min(MOST_SAVED, saved)
        if votes.counts[RIGHT_WAY_ROUND] < 0.0:
            best.mean[3] = wrap(best.mean[3] + math.pi)
            votes.counts[RIGHT_WAY_ROUND] *= -1.0

    def is_way_round_known(self, track: Track) -> bool:
        is_turned = track.covariance()[3, 3] < TURNED_BY_BASKETS**2
        return is_turned and track.votes.counts[RIGHT_WAY_ROUND] >= WAY_ROUND_VOTES

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        for d in frame.untaken(("table",)):
            if (state := self.guess(frame, d, self._features.outline[0])) is not None:
                yield state, [(d, self._features, 0)]


class Objects(Lying):
    spacing = 0.08
    height_limits = (0.15, 1.55)
    reach = 1.2
    turns = False
    votes_by_label = True

    def __init__(self, game: Game, tables: Tables, numbers: Iterator[int]):
        super().__init__(numbers)
        self._tables = tables
        table = game.props["table"]
        shapes = [table["objects"][shape] for shape in table["object_shapes"].values()]
        self.labels = frozenset(table["object_shapes"])
        heights = [shape["height"] for shape in shapes]
        self.above_feet = table["height"] + float(np.mean(heights))
        self.above_feet_sigma = math.hypot(0.03, float(np.std(heights)))
        self._half = table["size"] / 2.0 + MARGIN
        size = np.mean([shape.get("diameter", shape.get("side")) for shape in shapes])
        outline = disc((0.0, 0.0, 0.0), 0.8 * size)
        self._features = Features([Thing(min(self.labels), outline, middle=np.zeros(3))], [0])

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        for state, found in super().find(frame):
            if any(self._is_on(table, state) for table in self._tables.tracks):
                yield state, found

    def _is_on(self, table: Track, state: np.ndarray) -> bool:
        x, y = np.abs(rot_z(-table.mean[3])[:2, :2] @ (state - table.mean)[:2])
        # While its yaw is unknown only its middle is sure to be table
        is_turned = table.estimates[0].covariance[3, 3] < MAX_USABLE_YAW_SIGMA**2
        return max(x, y) < self._half if is_turned else math.hypot(x, y) < self._half


def name_table(table: Track, tables: Tables, objects: Objects, game: Game) -> dict[str, NamedProp]:
    named = {"table": NamedProp(table, table.fix())}
    if tables.is_way_round_known(table):
        rim = game.props["table"]["baskets"]["rim"]
        for art, (x, y, _) in tables.baskets.items():
            named[f"basket_{game.role_of[art]}"] = NamedProp(table, table.fix_of((x, y, rim)))
    for art, track in by_picture(objects.tracks).items():
        fix = track.fix()
        fix.pose[3], fix.covariance[3, 3] = table.mean[3], UNKNOWN_YAW_SIGMA**2
        role = game.role_of[art]
        number = game.roles[role].objects.index(art) + 1
        named[f"object_{role}_{number}"] = NamedProp(track, fix)
    return named
