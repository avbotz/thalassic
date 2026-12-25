"""The torpedo board: a sheet, four openings and the pictures beside them, which tell its layouts
apart. The openings are what networks find best; then the pictures are read where they must be."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from sub_description.game import Game
from sub_vision import prints
from sub_vision.frame import Features, Frame, Sighting, Thing, diamond, rectangle
from sub_vision.pose import project, rot_z
from sub_vision.tracker import Found, PropTracker, Track

# Votes by which one layout must lead to be named
LAYOUT_EVIDENCE = 3.0
# It hangs as high as the course map has it, but for this [m]. With more, two lamps make a board more
# often
AS_MAPPED = 0.2
# The sheet in the image is compared with the printed ones at this size, up to so far off its place,
# in pixels
SHEET_PX, SEARCH_PX = 64, 3
# The right print is at least so much like it, and by this much more than any other. The right one
# got 0.55 and more in frames of the 2026 finals, and 0.2 more than the other; bare pool walls 0.34
# and 0.14
MIN_LIKENESS, CLEARLY = 0.4, 0.12
# Cosine of the most oblique view that is read
MIN_FACING = 0.5
# Openings or pictures this near each other [m] in two layouts are at one place
SAME_PLACE = 0.03


class Boards(PropTracker):
    name = "torpedo_board"
    spacing = 2.0
    height = (0.9, 0.3)
    limits = (0.15, 1.75)
    stands = True
    reach = 3.5
    sides = 1
    closest = 0.2
    # Networks take other flat things for the sheet and lamps for openings, but not where they belong
    needs = 3
    most = 4
    mapped: float | None = None  # [m] the height that the course map has it at

    def __init__(self, game: Game, templates: Path, numbers=None):
        super().__init__(numbers)
        spec = game.props["torpedo_board"]
        arts = sorted({art for layout in game.layouts for art in game.pictures(layout)})
        self.labels, self.size = frozenset(("torpedo_board", "opening", *arts)), spec["size"]
        sheet = rectangle((0.0, 0.0, 0.0), spec["size"], spec["size"])
        whole = Thing("torpedo_board", sheet, sheet)
        # Offsets: the sheet's corners', then four for each picture's box and each opening's
        of_art = {art: 8 + 4 * i for i, art in enumerate(arts)}
        first = 8 + 4 * len(arts)

        # An opening looks the same in every layout that has one at about the same place
        places: list[dict[str, tuple]] = []

        def at_one(at: tuple[float, float]) -> dict[str, tuple]:
            for place in places:
                if all(math.dist(at, other) < SAME_PLACE for other, _ in place.values()):
                    return place
            places.append({})
            return places[-1]

        for layout in game.layouts:
            for opening in game.openings(layout):
                at_one(opening.at)[layout] = opening.at, opening.ring
        self.offsets = first + 4 * len(places)

        def pictures(layout: str, real: str) -> Iterator[Thing]:
            """Those of ``layout``, on a board that is of the ``real`` one: a picture that is taken
            for another is still where it is, and as large."""
            for art, picture in game.pictures(layout).items():
                there = min(game.pictures(real).values(), key=lambda p: math.dist(p.at, picture.at))
                if math.dist(there.at, picture.at) > SAME_PLACE:
                    there = picture
                yield Thing(art, diamond((0.0, *there.at), *there.size), votes=layout)

        def features(layouts: tuple[str, ...]) -> Features:
            things, offsets = [whole], [0]
            for i, place in enumerate(places):
                if known := [place[layout] for layout in layouts if layout in place]:
                    at = np.mean([at for at, _ in known], axis=0)
                    ring = np.mean([ring for _, ring in known])
                    things.append(Thing("opening", diamond((0.0, *at), ring, ring)))
                    offsets.append(first + 4 * i)
            for layout in game.layouts:  # a wrong layout can still be found out
                things += pictures(layout, layout if len(layouts) > 1 else layouts[0])
            return Features(things, offsets + [of_art[t.label] for t in things[len(offsets) :]])

        self._features = {layout: features((layout,)) for layout in game.layouts}
        self._features[None] = features(game.layouts)

        # The pictures of every layout's print, and where in the flattened sheet each is looked for
        scale = SHEET_PX / spec["size"]
        self._around = sheet * (1.0 + 2.0 * SEARCH_PX / SHEET_PX)

        def pieces(layout: str) -> list[tuple[tuple[slice, slice], np.ndarray]]:
            printed = prints.load(templates / f"torpedo_board_{layout}.png")
            printed = cv2.resize(printed, (SHEET_PX, SHEET_PX), interpolation=cv2.INTER_AREA)
            found = []
            for picture in game.pictures(layout).values():
                middle = SHEET_PX / 2.0 - scale * np.array(picture.at[::-1])  # row, column
                half = scale / 2.0 * np.array(picture.size[::-1])
                ends = np.clip(np.round([middle - half, middle + half]), 0, SHEET_PX).astype(int)
                here = tuple(slice(low, high) for low, high in ends.T)
                around = tuple(slice(low, high + 2 * SEARCH_PX) for low, high in ends.T)
                found.append((around, printed[here]))
            return found

        self._prints = {layout: pieces(layout) for layout in game.layouts}

    def layout(self, track: Track) -> str | None:
        """The board's layout, once it was read."""
        return track.reading(LAYOUT_EVIDENCE)

    def features(self, track: Track | None, frame: Frame) -> Features:
        return self._features[None if track is None else self.layout(track)]

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        among = frame.left(self.labels)
        while len(among):
            made = self.assemble(frame, among, self._features[None], 0.06, (0.0, 0.8))
            if made is None:
                return
            state, found = made
            # One opening may be any of four, and one picture either of two. Two things fit where the
            # board is not more easily than three
            height, sigma = self.rests(frame)
            level = abs(state[2] - height) < sigma or (
                self.mapped is not None and abs(state[2] - self.mapped) < AS_MAPPED
            )
            if len(found) > 2 or (level and (len(found) == 2 or found[0][2] == 0)):
                yield state, found
            among = among[~np.isin(among, [d for d, *_ in found])]

    def sightings(self, track, found, frame, ways, boxes=None) -> list[Sighting]:
        seen = super().sightings(track, found, frame, ways, boxes)
        if frame.image is not None and track.reading(2.0 * LAYOUT_EVIDENCE) is None:
            if (layout := self._read(frame, ways[0], seen[0])) is not None:
                for way in seen:
                    way.votes[layout] += 1.0
        return seen

    def _read(self, frame: Frame, state: np.ndarray, seen: Sighting) -> str | None:
        """Which layout's print the sheet in the image is like, if that is clear."""
        camera, view = frame.camera, frame.view
        corners = (self._around @ rot_z(state[3]).T + state[:3] - camera.position) @ camera.rotation
        if self.view(state, camera.position)[1] < MIN_FACING or corners[:, 2].min() < 0.1:
            return None
        # It is as far off in this frame as what was found of it is
        expected = project(state, seen.points, camera.rotation.T[seen.axis], camera)[0]
        count = np.maximum(1, np.bincount(seen.axis, minlength=2))
        off = np.bincount(seen.axis, seen.rays - expected, 2) / count
        rays, still = corners / corners[:, 2:] + (*off, 0.0), np.zeros(3)
        pixels = cv2.projectPoints(rays, still, still, view.matrix, view.distortion)[0][:, 0]
        if np.ptp(pixels[:, 0]) < SHEET_PX or (pixels < 0.0).any() or (pixels > view.size).any():
            return None
        sheet = prints.flatten(frame.image, pixels, SHEET_PX + 2 * SEARCH_PX)
        likeness = {}
        for layout, pieces in self._prints.items():
            # By how far the sheet is off its place, which is the same for all of its pictures
            shifted = [
                cv2.matchTemplate(sheet[at], picture, cv2.TM_CCOEFF_NORMED)
                for at, picture in pieces
            ]
            likeness[layout] = float(np.mean(shifted, axis=0).max())
        first, second, *_ = sorted([*likeness.values(), 0.0], reverse=True)
        clear = first > MIN_LIKENESS and first - second > CLEARLY
        return max(likeness, key=likeness.get) if clear else None
