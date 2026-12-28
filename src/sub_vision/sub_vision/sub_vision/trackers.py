from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping

from sub_description.game import Game
from sub_vision.bins import Crates
from sub_vision.board import Boards
from sub_vision.course import Pose, kind_of
from sub_vision.drift import Release
from sub_vision.frame import Frame
from sub_vision.gate import Gates
from sub_vision.octagon import Hangings
from sub_vision.paths import Paths
from sub_vision.pose import apart, spread
from sub_vision.slalom import Poles
from sub_vision.table import Objects, Tables
from sub_vision.track import CONFIRM_SIGHTINGS, Track
from sub_vision.tracker import Measurement, PropTracker

MAPPED_WITHIN = 1.0  # [m]
ONE_OF_SEVERAL_WITHIN = 1.5  # [m]
ONE_OF_A_KIND = 3.0
MIN_SEARCH_RADIUS = 0.5  # [m]
OF_SEVERAL = frozenset(("path", "slalom", "bin"))


class Trackers:
    def __init__(self, game: Game, release: Release):
        self.numbers = itertools.count(1)
        self.gates = Gates(game, release, self.numbers)
        self.boards = Boards(game, self.numbers)
        self.poles = Poles(game, self.gates, self.numbers)
        self.hangings = Hangings(game, self.gates, self.numbers)
        self.paths = Paths(game, self.numbers)
        self.crates = Crates(game, self.numbers)
        self.tables = Tables(game, self.numbers)
        self.objects = Objects(game, self.tables, self.numbers)
        # They pick in this order: what is the gate's is neither a pole nor the octagon's
        self._by_camera: dict[str, tuple[PropTracker, ...]] = {
            # From ahead a crate's walls hide its picture
            "front": (
                self.gates,
                self.boards,
                self.poles,
                self.hangings,
                self.paths,
                self.tables,
            ),
            "down": (self.crates, self.paths, self.tables, self.objects),
        }
        self._of_kind: dict[str, PropTracker] = {
            "gate": self.gates,
            "path": self.paths,
            "slalom": self.poles,
            "bin": self.crates,
            "torpedo": self.boards,
            "table": self.tables,
        }
        baskets = game.props["table"]["baskets"]
        # [m] from its middle
        self._around: dict[str, tuple[PropTracker, float]] = {
            "slalom": (self.poles, game.props["slalom"]["spacing"]),
            "octagon": (self.hangings, game.props["octagon"]["radius"]),
            "table": (self.objects, baskets["x"] + baskets["size"][0] / 2.0),
        }

    def process(self, frame: Frame) -> list[Measurement]:
        trackers = self._by_camera[frame.view.camera]
        return [measurement for tracker in trackers for measurement in tracker.process(frame)]

    def tracks(self) -> Iterator[Track]:
        trackers = dict.fromkeys(itertools.chain(*self._by_camera.values()))
        return itertools.chain(*(tracker.tracks for tracker in trackers))

    def rebase(self, origin: tuple[float, float, float]) -> None:
        for track in self.tracks():
            track.rebase(origin)

    def expect(self, places: Mapping[str, Pose]) -> None:
        for track in self.tracks():
            track.expected = False
        board = places.get("torpedo_board")
        self.boards.mapped_height = None if board is None else float(board[0][2])
        for name, (pose, covariance) in places.items():
            kind, sigma = kind_of(name), spread(covariance)
            most = ONE_OF_SEVERAL_WITHIN if kind in OF_SEVERAL else ONE_OF_A_KIND
            about = min(most, max(MIN_SEARCH_RADIUS, 2.0 * sigma))
            if (tracker := self._of_kind.get(kind)) is not None:
                for track in tracker.tracks:
                    is_there = apart(track.mean, pose) < min(MAPPED_WITHIN, 2.0 * sigma)
                    if track.times_seen >= CONFIRM_SIGHTINGS and is_there:
                        track.confirmed = True
                    track.expected |= apart(track.mean, pose) < about
            if kind in self._around:
                tracker, around = self._around[kind]
                for track in tracker.tracks:
                    track.expected |= apart(track.mean, pose) < around + about
