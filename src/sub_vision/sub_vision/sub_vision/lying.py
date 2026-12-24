"""What lies flat and is mostly seen from above: the pictures in the bins' crates, the path markers,
and the table with its baskets and objects."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace

import numpy as np

from sub_description.game import Game
from sub_vision.frame import Features, Frame, Sighting, Thing, codes, disc, lying
from sub_vision.pose import apart, rot_z, wrap
from sub_vision.tracker import VOTE_EVERY, Found, PropTracker, Track, expect

# The props' feet are up to a pipe's thickness above the floor [m]
FEET = (0.03, 0.04)
# Above this sigma [rad] a table may be turned any way
UNTURNED = 0.5
# A marker's corner this near the image's border [px] is where that cuts it. That tells where the
# marker is across if it runs along the image's rows or columns, but for this slope
CUT_PX, ASKEW = 40.0, 0.35
# What looks so many times larger or smaller than a thing would from there is something else
OUT_OF_SIZE = 3.0
# The baskets' pictures vote for the way round that a table is taken to be, and may save up so many
RIGHT, SAVED = "right way round", 8.0


class Lying(PropTracker):
    """Its height is known better than its size in the image: it is where the ray through it meets
    that height."""

    stands = True
    above, unsure = 0.0, 0.0  # [m] how high its origin is above its feet, and the sigma of that

    def rests(self, frame: Frame) -> tuple[float, float]:
        return frame.floor + FEET[0] + self.above, math.hypot(FEET[1], self.unsure)

    def guess(self, frame, d, outline, yaw=None):
        yaw = frame.heading if yaw is None else yaw
        middle = rot_z(yaw) @ ((outline.max(axis=0) + outline.min(axis=0)) / 2.0)
        whole, edges = np.isfinite(frame.sigma[d]), frame.edges[d]
        # Of a box from the side only the upper edge may tell
        rays = np.where(whole[:2] & ~whole[2:], edges[:2], (edges[:2] + edges[2:]) / 2.0)
        at = self.meets(frame, rays, self.rests(frame)[0] + middle[2])
        if at is None:
            return None
        state = np.array([*(at - middle), yaw])
        expected, *_ = expect(state[None], np.zeros((1, 4, 4)), outline[None], frame.camera)
        return state if self.as_large(expected, frame, np.array([d])).all() else None

    def as_large(self, edges, frame, among):
        """How far away it is its height tells, whatever its size is in the image."""
        found, whole = frame.edges[among], np.isfinite(frame.sigma[among]).all(axis=1)
        # The diagonals: nobody knows yet how what is long is turned
        size, expected = (np.hypot(*(e[:, 2:] - e[:, :2]).T) for e in (found, edges))
        # Of what the image cuts off there is more
        small = whole[:, None] & (size[:, None] * OUT_OF_SIZE < expected)
        return ~small & (size[:, None] < OUT_OF_SIZE * expected)

    @staticmethod
    def meets(frame: Frame, rays: np.ndarray, z: float) -> np.ndarray | None:
        """Where a ray of the image is at height ``z``; None if it does not go down there."""
        direction = frame.camera.rotation @ (*rays, 1.0)
        down = z - frame.camera.position[2]
        if down > -0.1 or direction[2] > -0.05:
            return None
        return frame.camera.position + direction * down / direction[2]


class Crates(Lying):
    """The pictures in the crates' bottoms. The origin is the picture's middle."""

    name = "crate"
    spacing = 0.3
    limits = (-0.15, 1.35)
    reach = 1.5
    turns = False
    votes_by_label = True
    most = 16

    def __init__(self, game: Game, numbers=None):
        super().__init__(numbers)
        heights = [c.picture for c in game.crates]
        self.above, self.unsure = float(np.mean(heights)), float(np.std(heights))
        self.labels = frozenset(role.bin for role in game.roles.values())
        bins = game.props["bins"]
        size = np.mean([(w + h) / 2.0 for *_, w, h in game.art["bins"].values()]) * bins["image"]
        self._half, self._opening = float(size) / 2.0, bins["opening"] / 2.0
        self._wall = float(np.mean([c.rim - c.picture for c in game.crates]))
        outline = disc((0.0, 0.0, 0.0), size)
        self._features = Features([Thing(min(self.labels), outline, middle=np.zeros(3))], [0])

    def sighting(self, frame, state, found: Found, boxes=None) -> Sighting:
        """A crate's wall hides the near side of its picture from a camera that is not above it. The
        middle of what is left moves against the camera, as if it were nearer."""
        seen = super().sighting(frame, state, found, boxes)
        x, y, z = (state[:3] - frame.camera.position).tolist()
        aside, above = math.hypot(x, y), -z - self._wall
        if above < 0.05:
            return seen
        hidden = self._half - self._opening * -z / above + aside * self._wall / above
        if hidden <= 0.0:
            return seen
        hidden = min(hidden, self._half)
        away = rot_z(-state[3]) @ (x / aside, y / aside, 0.0)
        # The picture is not a disc, and which way up it is nobody knows
        unsure = hidden / 3.0 * frame.camera.focal / -z
        return replace(
            seen,
            points=seen.points + hidden / 2.0 * away,
            sigma=np.hypot(seen.sigma, unsure),
        )


class Paths(Lying):
    """The markers. Their ends look the same: a yaw is one of two."""

    name = "path"
    labels = frozenset(("path",))
    spacing = 1.5
    limits = (-0.15, 0.95)
    reach = 1.5
    unsure = 0.03
    stretch = (0.02, 0.02)
    offsets = 8

    def __init__(self, game: Game, numbers=None):
        super().__init__(numbers)
        path = game.props["path"]
        self.size, self.above = path["length"], path["height"]
        corners = lying((0.0, 0.0, 0.0), path["length"], path["width"])
        # As its corners are given, and the other way round
        self._ways = [
            Features([Thing("path", corners, np.roll(corners, i, axis=0), middle=np.zeros(3))], [0])
            for i in (0, 2)
        ]

    def features(self, track, frame):
        return self._ways[0]

    def find(self, frame):
        for d in frame.left(self.labels):
            if (keypoints := frame.keypoints[d]) is None:
                state = self.guess(frame, d, self._ways[0].outline[0])
            else:
                rays, visible = keypoints
                z = self.rests(frame)[0]
                found = [self.meets(frame, ray, z) for ray in rays[visible]]
                if len(found) < 2 or any(at is None for at in found):
                    continue
                corners = self._ways[0].things[0].keypoints[visible]
                state = self._from_corners(np.array(found), corners, z)
            if state is not None:
                if any(self._reversed(track, state) for track in self.tracks):
                    state[3] = wrap(state[3] + math.pi)
                yield state, [(d, self._ways[0], 0)]

    def _reversed(self, track: Track, state: np.ndarray) -> bool:
        """Whether ``state`` is the same marker, taken the other way round."""
        return apart(track.mean, state) < self.spacing and math.cos(track.mean[3] - state[3]) < 0.0

    @staticmethod
    def _from_corners(found: np.ndarray, corners: np.ndarray, z: float) -> np.ndarray:
        """The turn and shift that put ``corners`` on those ``found``."""
        a, b = corners - corners.mean(axis=0), found - found.mean(axis=0)
        yaw = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a[:, :2] * b[:, :2]).sum())
        return np.array([*(found - corners @ rot_z(yaw).T).mean(axis=0)[:2], z, yaw])

    def sighting(self, frame, state, found: Found, boxes=None) -> Sighting:
        """With the corners the way round that ``state`` is."""
        [(d, *_)] = found
        if frame.keypoints[d] is None:
            return super().sighting(frame, state, found, boxes)
        corners = self._ways[0].things[0].outline @ rot_z(state[3]).T + state[:3]
        seen = (corners - frame.camera.position) @ frame.camera.rotation
        expected, rays = seen[:, :2] / seen[:, 2:], frame.keypoints[d][0]
        off = [np.abs(expected - np.roll(rays, i, axis=0)).sum() for i in (0, 2)]
        k = int(np.argmin(off))
        whole = super().sighting(frame, state, [(d, self._ways[k], 0)], boxes)
        sides = self._sides(frame, state, d, self._ways[k], np.roll(expected, 2 * k, axis=0))
        rows = (whole.points, whole.axis, whole.rays, whole.sigma, whole.offsets, whole.parts)
        joined = (np.concatenate(pair) for pair in zip(rows, sides, strict=True))
        return Sighting(*joined, whole.things, whole.votes)

    def _sides(self, frame: Frame, state: np.ndarray, d: int, way: Features, expected: np.ndarray):
        """Where the image cuts both ends of the marker its long sides end, which from close above
        is all there is of it: rows of a :class:`Sighting` that say where it is across but not along.
        ``expected`` is where the corners are."""
        rays, visible = frame.keypoints[d]
        along = expected[0] - expected[3]
        # Not in the image's corners: they may be of anything beyond
        pixels = np.tile(frame.detections[d].keypoints[:, :2], 2)
        borders = np.abs(pixels - (0.0, 0.0, *frame.view.size)) < CUT_PX
        axis = int(abs(along[0]) > abs(along[1]))
        points, cut = [], []
        if not visible.any() and abs(along[axis]) < ASKEW * abs(along[1 - axis]):
            for i in np.flatnonzero(borders.sum(axis=1) == 1):
                if (at := self.meets(frame, rays[i], state[2])) is not None:
                    u = (rot_z(-state[3]) @ (at - state[:3]))[0]
                    u = min(self.size / 2.0, max(-self.size / 2.0, u))
                    points.append((u, way.things[0].keypoints[i, 1], 0.0))
                    cut.append(i)
        cut, focal = np.array(cut, dtype=int), frame.camera.focal
        distance = float(np.linalg.norm(state[:3] - frame.camera.position))
        # A network may put the corner itself at the border instead, which is as far aside from there
        # as the marker is askew
        beyond = (expected[cut, 1 - axis] - rays[cut, 1 - axis]) * focal
        sigma = np.hypot(self.keypoint_px(distance, focal), beyond * along[axis] / along[1 - axis])
        return (
            np.reshape(points, (-1, 3)),
            np.full(len(cut), axis),
            rays[cut, axis],
            sigma,
            2 * cut + axis,
            np.full(len(cut), -1),
        )


class Tables(Lying):
    """The table's top and the pictures in the two baskets, which tell how it is turned."""

    name = "table"
    spacing = 2.0
    limits = (0.15, 1.55)
    reach = 2.0
    closest = 0.6
    offsets = 12
    most = 4

    def __init__(self, game: Game, numbers=None):
        super().__init__(numbers)
        spec = game.props["table"]
        self.above = spec["height"]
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

    def process(self, frame):
        if frame.view.camera == "front":
            # From the side the box is around the legs too
            frame.sigma[frame.codes == codes(("table",)), 3] = np.inf
        for track in self.tracks:
            best, votes = track.estimates[0], track.votes
            if not (yaws := self._yaws(frame, best.mean)):
                continue
            if best.covariance[3, 3] >= UNTURNED**2:
                best.mean[3] = yaws[0]
                best.covariance[3], best.covariance[:, 3], best.along[3] = 0.0, 0.0, 0.0
                best.covariance[3, 3] = 0.3**2
                votes.clear()
            # A model may take one basket's picture for the other's for a while
            agreed = float(np.mean(np.cos(np.array(yaws) - best.mean[3])))
            votes[RIGHT] = min(SAVED, votes[RIGHT] + agreed * min(1.0, frame.period / VOTE_EVERY))
            if votes[RIGHT] < 0.0:
                best.mean[3], votes[RIGHT] = wrap(best.mean[3] + math.pi), -votes[RIGHT]
        return super().process(frame)

    def _yaws(self, frame: Frame, at: np.ndarray) -> list[float]:
        """How a table at ``at`` is turned by each of the baskets in view."""
        yaws = []
        for d in frame.left(self.baskets):
            basket = self.baskets[frame.detections[d].label]
            middle = (frame.edges[d][:2] + frame.edges[d][2:]) / 2.0
            found = self.meets(frame, middle, at[2] + basket[2])
            if found is None:
                continue
            x, y = found[:2] - at[:2]
            if abs(math.hypot(x, y) - abs(basket[0])) < 0.15:
                yaws.append(math.atan2(y, x) if basket[0] > 0.0 else math.atan2(-y, -x))
        return yaws

    def way_round(self, track: Track, votes: float) -> bool:
        """Whether it is known which basket is at which end, by so many votes."""
        return track.covariance()[3, 3] < 0.3**2 and track.votes[RIGHT] >= votes

    def find(self, frame) -> Iterator[tuple[np.ndarray, Found]]:
        for d in frame.left(("table",)):
            if (state := self.guess(frame, d, self._features.outline[0])) is not None:
                yield state, [(d, self._features, 0)]


class Objects(Lying):
    """The objects on the table, by the pictures on them. One in the gripper or in a basket is not on
    the table any more."""

    name = "object"
    spacing = 0.08
    limits = (0.15, 1.55)
    reach = 1.2
    turns = False
    votes_by_label = True
    one_of_each = True

    def __init__(self, game: Game, tables: Tables, numbers=None):
        super().__init__(numbers)
        table = game.props["table"]
        shapes = [table["objects"][shape] for shape in table["object_shapes"].values()]
        self.labels = frozenset(table["object_shapes"])
        heights = [shape["height"] for shape in shapes]
        self.above = table["height"] + float(np.mean(heights))
        self.unsure = math.hypot(0.03, float(np.std(heights)))
        self._half, self._tables = table["size"] / 2.0 + 0.03, tables
        size = np.mean([shape.get("diameter", shape.get("side")) for shape in shapes])
        outline = disc((0.0, 0.0, 0.0), 0.8 * size)
        self._features = Features([Thing(min(self.labels), outline, middle=np.zeros(3))], [0])

    def find(self, frame):
        for state, found in super().find(frame):
            if self._on_the_table(state):
                yield state, found

    def _on_the_table(self, state: np.ndarray) -> bool:
        for table in self._tables.tracks:
            x, y = np.abs(rot_z(-table.mean[3])[:2, :2] @ (state - table.mean)[:2])
            # While nobody knows how the table is turned only its middle is sure to be on it
            known = table.estimates[0].covariance[3, 3] < UNTURNED**2
            if max(x, y) < self._half if known else math.hypot(x, y) < self._half:
                return True
        return False
