"""The torpedo board: its openings are found best, and its pictures tell the layout."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from sub_description.game import Game, Picture, hanging
from sub_vision import prints
from sub_vision.detection import CORNERS
from sub_vision.estimate import LastingErrors
from sub_vision.frame import Features, Found, Frame, Sighting, Thing, diamond
from sub_vision.kind import Faces
from sub_vision.matching import assemble
from sub_vision.our_course import NamedProp, OurCourse
from sub_vision.pose import project, rot_z
from sub_vision.track import Track
from sub_vision.tracker import PropTracker

LAYOUT_VOTES = 3.0
MAPPED_HEIGHT_TOLERANCE = 0.2  # [m]
FACING_TURNS = (0.0, 0.8)  # [rad]
SAME_PLACE = 0.03  # [m]
SHEET_PX = 64
SEARCH_PX = 3
MIN_LIKENESS = 0.4  # 2026 finals: the right print got 0.55, bare pool walls 0.34
MIN_LEAD = 0.12  # over the other layout: the right print had 0.2, pool walls 0.14
MIN_FACING = 0.5


class Boards(PropTracker):
    spacing = 2.0
    height = (0.9, 0.3)
    height_limits = (0.15, 1.75)
    stands_on_floor = True
    reach = 3.5
    faces = Faces.FRONT
    same_label_spacing = 0.2
    things_to_confirm = 3  # networks take other flat things for the sheet, and lamps for openings
    most = 4

    def __init__(self, game: Game, numbers: Iterator[int]):
        super().__init__(numbers)
        self.mapped_height: float | None = None  # [m]
        self._game = game
        self.size = game.props["torpedo_board"]["size"]
        self._sheet = hanging((0.0, 0.0, 0.0), self.size, self.size)
        arts = sorted({art for layout in game.layouts for art in game.pictures(layout)})
        self.labels = frozenset(("torpedo_board", "opening", *arts))
        self._places = _places_of_openings(game)
        # Offsets: the sheet's corners', then each picture's box's, then each opening's
        first = 2 * len(CORNERS)
        self._offset_of = {art: first + 4 * i for i, art in enumerate(arts)}
        self._first_opening = first + 4 * len(arts)
        self.errors = LastingErrors(own=self._first_opening + 4 * len(self._places))
        self._features = {layout: self._features_of((layout,)) for layout in game.layouts}
        self._features[None] = self._features_of(game.layouts)
        self._prints = {layout: self._pieces(layout) for layout in game.layouts}

    def _features_of(self, layouts: tuple[str, ...]) -> Features:
        things, offsets = [Thing("torpedo_board", self._sheet, self._sheet)], [0]
        for i, place in enumerate(self._places):
            if known := [place[layout] for layout in layouts if layout in place]:
                at = np.mean([opening.at for opening in known], axis=0)
                ring = np.mean([opening.ring for opening in known])
                things.append(Thing("opening", diamond((0.0, *at), ring, ring)))
                offsets.append(self._first_opening + 4 * i)
        for layout in self._game.layouts:
            real = layout if len(layouts) > 1 else layouts[0]
            for art, picture in self._game.pictures(layout).items():
                there = self._picture_at(picture, real)
                outline = diamond((0.0, *there.at), *there.size)
                things.append(Thing(art, outline, votes=layout))
                offsets.append(self._offset_of[art])
        return Features(things, offsets)

    def _picture_at(self, picture: Picture, real: str) -> Picture:
        pictures = self._game.pictures(real).values()
        there = min(pictures, key=lambda other: math.dist(other.at, picture.at))
        return picture if math.dist(there.at, picture.at) > SAME_PLACE else there

    def _pieces(self, layout: str) -> list[tuple[tuple[slice, slice], np.ndarray]]:
        printed = prints.load(f"torpedo_board_{layout}", SHEET_PX)
        scale, pieces = SHEET_PX / self.size, []
        for picture in self._game.pictures(layout).values():
            row_column = SHEET_PX / 2.0 - scale * np.array(picture.at[::-1])
            half = scale / 2.0 * np.array(picture.size[::-1])
            ends = np.round([row_column - half, row_column + half])
            ends = np.clip(ends, 0, SHEET_PX).astype(int)
            here = tuple(slice(low, high) for low, high in ends.T)
            around = tuple(slice(low, high + 2 * SEARCH_PX) for low, high in ends.T)
            pieces.append((around, printed[here]))
        return pieces

    def layout(self, track: Track) -> str | None:
        return track.votes.reading(LAYOUT_VOTES)

    def features(self, track: Track | None, frame: Frame) -> Features:
        return self._features[None if track is None else self.layout(track)]

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        among, features = frame.untaken(self.labels), self._features[None]
        while len(among) and (made := assemble(self, frame, among, features, 0.06, FACING_TURNS)):
            state, found = made
            if self._is_board(state, found, frame):
                yield state, found
            among = among[~np.isin(among, [d for d, *_ in found])]

    def _is_board(self, state: np.ndarray, found: Found, frame: Frame) -> bool:
        """One opening may be any of four, one picture either of two."""
        if len(found) > 2:
            return True
        height, sigma = self.rests(frame)
        is_level = abs(state[2] - height) < sigma or (
            self.mapped_height is not None
            and abs(state[2] - self.mapped_height) < MAPPED_HEIGHT_TOLERANCE
        )
        is_sheet = found[0][2] == 0
        return is_level and (len(found) == 2 or is_sheet)

    def sightings(
        self, track: Track, found: Found, frame: Frame, states: list[np.ndarray]
    ) -> list[Sighting]:
        seen = super().sightings(track, found, frame, states)
        if frame.image is not None and track.votes.reading(2.0 * LAYOUT_VOTES) is None:
            if (layout := self._read(frame, states[0], seen[0])) is not None:
                for way in seen:
                    way.votes[layout] += 1.0
        return seen

    def _read(self, frame: Frame, state: np.ndarray, seen: Sighting) -> str | None:
        corners = self._corners_in_the_image(frame, state, seen)
        if corners is None:
            return None
        sheet = prints.flatten(frame.image, corners, SHEET_PX + 2 * SEARCH_PX)
        likeness = {}
        for layout, pieces in self._prints.items():
            shifted = [prints.likeness(sheet[at], picture) for at, picture in pieces]
            likeness[layout] = float(np.mean(shifted, axis=0).max())
        first, second, *_ = sorted([*likeness.values(), 0.0], reverse=True)
        is_clear = first > MIN_LIKENESS and first - second > MIN_LEAD
        return max(likeness, key=likeness.get) if is_clear else None

    def _corners_in_the_image(
        self, frame: Frame, state: np.ndarray, seen: Sighting
    ) -> np.ndarray | None:
        camera, view = frame.camera, frame.view
        around = self._sheet * (1.0 + 2.0 * SEARCH_PX / SHEET_PX)
        corners = (around @ rot_z(state[3]).T + state[:3] - camera.position) @ camera.rotation
        if self.view(state, camera.position)[1] < MIN_FACING or corners[:, 2].min() < 0.1:
            return None
        expected = project(state, seen.points, camera.rotation.T[seen.axis], camera)[0]
        count = np.maximum(1, np.bincount(seen.axis, minlength=2))
        off = np.bincount(seen.axis, seen.rays - expected, 2) / count
        pixels = view.pixels(corners / corners[:, 2:] + (*off, 0.0))
        is_in_the_image = (pixels >= 0.0).all() and (pixels <= view.size).all()
        return pixels if is_in_the_image and np.ptp(pixels[:, 0]) >= SHEET_PX else None


def _places_of_openings(game: Game) -> list[dict]:
    places: list[dict] = []
    for layout in game.layouts:
        for opening in game.openings(layout):
            for place in places:
                if all(math.dist(opening.at, o.at) < SAME_PLACE for o in place.values()):
                    break
            else:
                places.append(place := {})
            place[layout] = opening
    return places


def name_board(boards: Boards, game: Game, course: OurCourse) -> dict[str, NamedProp]:
    board = course.ours("torpedo_board", boards.tracks)
    if board is None:
        return {}
    layout = boards.layout(board)
    if layout is None:
        return {"torpedo_board": NamedProp(board, board.fix())}
    named = {"torpedo_board": NamedProp(board, board.fix(), {"layout": layout})}
    for opening in game.openings(layout):
        fix = board.fix_of((0.0, *opening.at))
        named[f"opening_{opening.role}_{opening.size}"] = NamedProp(board, fix)
    return named
