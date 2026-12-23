"""The gate, from gate_pose's keypoints or the four pictures on its panels, and which role's are on
each side. From behind the panels are blank, and a start across the pool only sees it from there."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from sub_description.game import Game
from sub_vision import prints
from sub_vision.detection import CORNERS, KEYPOINTS
from sub_vision.frame import Features, Frame, Sighting, Thing, diamond
from sub_vision.pose import apart, fit, project, rot_z, wrap
from sub_vision.tracker import FOLLOWED, Found, PropTracker, Track

SIDES = ("left", "right")
# A fit is good with an RMS error under this share of the gate's width in the image, or this [px],
# but for how the panels hang, and if it says how the gate is turned [rad]: a leg alone does not, in
# however many frames. The released gate_pose's fits were worse than that from 11 m on, where they
# were metres off
GOOD_FIT, GOOD_FIT_PX, GOOD_FIT_YAW = 0.017, 6.0, 0.6
# Keypoints are off by this much on the gate [m], but at least this in the image [px], and by more
# from beyond this distance [m], to this power of it: the released gate_pose has a gate 2 % too near
# from 9 m and 8 % from 11 m
KEYPOINT_M, KEYPOINT_PX, KEYPOINT_FAR, KEYPOINT_POWER = 0.025, 4.0, 8.0, 6
# How much worse than that they are in this water, up to so many times, is learned from every look at
# so many of them while no gate is known, good enough for one or not: by this share of it
WORST, LEARN_FROM, LEARNED = 4.0, 8, 0.1
# This near the start [m] there is no octagon: pictures are a gate's, one on each panel is enough
NEAR_THE_START = 9.0
# How a gate may be turned from facing the camera [rad], if there is only its box
BOX_TURNS = (-0.9, -0.45, 0.0, 0.45, 0.9)
# The panels hang where the crew hung them, so far across from the drawing [m]
PANELS = 0.07
# The four pictures are in the four corners of a panel, so far apart across and up [m]. Until the
# roles are read one alone may be any of them, whatever its label
PICTURES_APART = 0.13
# Votes by which one role must lead to be named
ROLE_EVIDENCE = 3.0
# What is in line with a gate's leg or divider, but for so many metres and radians, and with so much
# of its length between that one's ends, is a part of it
BESIDE, BESIDE_RAD, MOSTLY = 0.15, 0.01, 0.7
# A panel this wide [px] is compared with the roles' pictures; blank ones look a little like either
MIN_PANEL_PX = 16
MIN_LIKENESS = 0.3
_TEMPLATE_PX = 32


def _normalized(image: np.ndarray) -> np.ndarray:
    image = cv2.resize(image, (_TEMPLATE_PX, _TEMPLATE_PX), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) - image.mean(axis=(0, 1))
    return image / (image.std() + 1e-6)


def _mirrored(name: str) -> str:
    return "_".join({"left": "right", "right": "left"}.get(word, word) for word in name.split("_"))


class Gates(PropTracker):
    name = "gate"
    spacing = 2.0
    height = (-0.3, 0.4)
    limits = (-1.2, 0.1)
    reach = 7.0
    sides = 2
    last_stays = True
    parts, loose = len(SIDES), PANELS

    def __init__(self, game: Game, templates: Path, numbers=None):
        super().__init__(numbers)
        self.start = np.zeros(4)  # the vehicle's pose at the release
        self.near_the_start = NEAR_THE_START
        points = game.gate_keypoints
        self.roles = tuple(game.roles)
        images = [art for role in game.roles.values() for art in role.images]
        self.labels, self._pictures = frozenset(("gate", *images)), frozenset(images)
        self.keypoints = np.array([points[k] for k in KEYPOINTS["gate"]])
        self._width = float(np.ptp(self.keypoints[:, 1]))
        # The ends of the divider and the legs
        top = points["upper_left"][2]
        self._posts = np.array(
            [[(0.0, 0.0, top), (0.0, 0.0, -game.props["gate"]["divider"])]]
            + [[(0.0, points[f"lower_{side}"][1], top), points[f"lower_{side}"]] for side in SIDES]
        )
        # Seen from behind left is right, and a model may put the panels where the front has them
        behind = np.array([points[_mirrored(k)] for k in KEYPOINTS["gate"]])
        behind[len(CORNERS) :] = np.nan
        self.panels = {
            side: np.array([points[f"{side}_panel_{c}"] for c in CORNERS]) for side in SIDES
        }
        self._worse = 1.0  # by how much the keypoints' errors squared are larger than assumed
        # A lone picture may be on either panel until it is known where the gate is
        self.closest = math.dist(*(panel.mean(axis=0) for panel in self.panels.values()))
        # The gate has its keypoints' offsets, each picture its corners'
        first = 2 * len(self.keypoints)
        offsets = {art: first + 2 * len(CORNERS) * i for i, art in enumerate(images)}
        self.offsets = first + 2 * len(CORNERS) * len(images)

        def pictures(left: str, real: str) -> Iterator[tuple[Thing, int]]:
            """Those of a gate with ``left`` on the left, on one that has ``real`` there, and their
            offsets: a picture that is taken for another is still where it is."""
            there = self._sides(real)
            for part, (side, role) in enumerate(self._sides(left).items()):
                panel = self.panels[side]
                middle, size = panel.mean(axis=0), np.ptp(panel[:, 1])
                for art in game.roles[role].images:
                    for place in (art,) if left == real else game.roles[there[side]].images:
                        right, up, width, height = game.art["gate"][place]
                        at = middle + np.array([0.0, -right * size, up * size])
                        outline = diamond(at, width * size, height * size)
                        yield Thing(art, outline, panel, votes=left, part=part), offsets[place]

        outline = self.keypoints[: len(CORNERS)]
        self._part = np.repeat([-1, *range(len(SIDES))], len(CORNERS))  # of each keypoint
        whole = Thing("gate", outline, self.keypoints, part=self._part), 0

        def front(real: str | None) -> Features:
            found = [whole, *(p for left in self.roles for p in pictures(left, real or left))]
            return Features([thing for thing, _ in found], [offset for _, offset in found])

        # By which role is on the left, if that was read
        self._front = {real: front(real) for real in (None, *self.roles)}
        self._behind = Features([Thing("gate", outline, behind)], [0])
        self._templates = {
            role: _normalized(prints.load(templates / f"gate_{role.lower()}.png"))
            for role in self.roles
        }

    def roles_on(self, track: Track) -> dict[str, str]:
        """The role on each panel, once it was read."""
        left = track.reading(ROLE_EVIDENCE)
        return {} if left is None else self._sides(left)

    def _sides(self, left: str) -> dict[str, str]:
        """The role on each panel, with that of ``left`` on the left."""
        return dict(zip(SIDES, sorted(self.roles, key=lambda role: role != left), strict=True))

    def posts_among(self, seen_from: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Which of ``N`` things are a gate's divider or legs, or parts of them, if their upper and
        lower ends were seen in the directions ``ends`` ``(N, 2, 3)`` from ``seen_from`` ``(N, 3)``.
        What stands behind those does not stay in line with them."""
        posts = np.concatenate([self._posts @ rot_z(t.mean[3]).T + t.mean[:3] for t in self.tracks])
        x, y, z = np.moveaxis(posts - seen_from[:, None, None], 3, 0)
        away = np.hypot(x, y)[..., 0]
        bearing = np.arctan2(ends[:, 0, 1], ends[:, 0, 0])[:, None]
        beside = np.abs(wrap(np.arctan2(y[..., 0], x[..., 0]) - bearing)) * away
        # Slopes of the lines of sight to the ends
        upper, lower = np.moveaxis(z, 2, 0) / away
        high, low = (ends[..., 2] / np.hypot(ends[..., 0], ends[..., 1])).T[..., None]
        within = np.minimum(high, upper) - np.maximum(low, lower)
        in_line = beside < BESIDE + BESIDE_RAD * away
        return (in_line & (within > MOSTLY * (high - low))).any(axis=1)

    def keypoint_px(self, distance: float, focal: float) -> float:
        return self._assumed_px(distance, focal) * math.sqrt(max(1.0, self._worse))

    @staticmethod
    def _assumed_px(distance: float, focal: float) -> float:
        near = max(KEYPOINT_PX, KEYPOINT_M * focal / distance)
        return near * max(1.0, distance / KEYPOINT_FAR) ** KEYPOINT_POWER

    def worst(self, distance: float, focal: float) -> float:
        return max(GOOD_FIT_PX, GOOD_FIT * self._width * focal / distance)

    def features(self, track: Track | None, frame: Frame) -> Features:
        if track is None:
            return self._front[None]
        in_front = self.view(track.mean, frame.camera.position)[1] > 0.0
        return self._front[track.reading(ROLE_EVIDENCE)] if in_front else self._behind

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        features = self._front[None]
        for d in frame.left(("gate",)):
            if frame.keypoints[d] is None:
                made = self.assemble(frame, np.array([d]), features, 0.3, BOX_TURNS)
                state = None if made is None else made[0]
            else:
                state = self._fitted(frame, d)
            if state is not None:
                yield from self._turned(state, [(d, features, 0)], frame)
        pictures = frame.left(self._pictures)
        while len(pictures) >= 2:
            made = self.assemble(frame, pictures, features, 0.2)
            if made is None:
                return
            state, found = made
            enough = 2 if apart(state, self.start) < self.near_the_start else 3
            # One panel alone may be either
            panels = {features.things[k].part for *_, k in found}
            if len(found) < enough or len(panels) < 2:
                return
            yield from self._turned(state, found, frame)
            pictures = np.setdiff1d(pictures, [d for d, *_ in found])

    def _fitted(self, frame: Frame, d: int) -> np.ndarray | None:
        """The gate that a detection's keypoints make, if they make a good one: as good as is asked
        of a new one, or, where one is confirmed, of what is taken for that or speaks against its
        being there."""
        rays, visible = frame.keypoints[d]
        points, rays, part = self.keypoints[visible], rays[visible], self._part[visible]
        if len(points) < 2:
            return None
        focal = frame.camera.focal
        distance = self._width / float(np.ptp(frame.edges[d][::2]))  # about
        sigma = np.full(rays.shape, KEYPOINT_PX)
        sigma[part >= 0, 0] = math.hypot(KEYPOINT_PX, PANELS * focal / distance)
        fitted = fit(points, rays, frame.camera, sigma)
        if fitted is None or fitted.covariance[3, 3] > GOOD_FIT_YAW**2:
            return None
        # A panel may hang aside, but its corners by the same
        axes = np.repeat(frame.camera.rotation.T[None, :2], len(points), axis=0)
        off = rays - np.column_stack(
            [project(fitted.state, points, axes[:, i], frame.camera)[0] for i in (0, 1)]
        )
        panels = np.unique(part[part >= 0])
        for i in panels:
            off[part == i, 0] -= off[part == i, 0].mean()
        squares = focal**2 * float((off**2).sum())
        rms = math.sqrt(squares / len(points))
        distance = self.view(fitted.state, frame.camera.position)[0]
        known = any(t.confirmed and apart(t.mean, fitted.state) < self.spacing for t in self.tracks)
        if len(points) >= LEARN_FROM and not known:  # else only those come by that did not fit
            free = 2 * len(points) - 4 - len(panels)
            worse = squares / free / self._assumed_px(distance, focal) ** 2
            self._worse += LEARNED * (min(worse, WORST**2) - self._worse)
        worst = self.worst(distance, focal) * (FOLLOWED if known else 1.0)
        return fitted.state if rms <= worst else None

    def _behind_of(self, state: np.ndarray, frame: Frame) -> bool:
        """Whether it is a gate from behind, though it looks like one from the front: it is where
        another one is known, but the other way round, or between here and the start, from where the
        way through leads away."""
        for track in self.tracks:
            if apart(track.mean, state) < self.spacing:
                return math.cos(track.mean[3] - state[3]) < 0.0
        way = state[:2] - self.start[:2]
        return np.hypot(*way) > 1.0 and way @ (state[:2] - frame.camera.position[:2]) < 0.0

    def _turned(self, state, found: Found, frame) -> Iterator[tuple[np.ndarray, Found]]:
        """What was ``found`` of a gate, as of one from behind if it is that. Then its panels alone
        tell nothing."""
        if self._behind_of(state, frame):
            state = np.array([*state[:3], wrap(state[3] + np.pi)])
            gates = [(d, frame.keypoints[d]) for d, _, k in found if k == 0]
            found = [
                (d, self._behind, 0) for d, p in gates if p is None or p[1][: len(CORNERS)].any()
            ]
        if found:
            yield state, found

    def sighting(self, frame, state, found, boxes=None) -> Sighting:
        seen = super().sighting(frame, state, found, boxes)
        [(_, features, k), *others] = found
        if k > 0 and not others and features is self._front[None]:
            distance = self.view(state, frame.camera.position)[0]
            seen.sigma[:] = np.hypot(seen.sigma, PICTURES_APART * frame.camera.focal / distance)
        if frame.image is not None:
            for d, features, k in found:
                if k == 0 and features is not self._behind and frame.keypoints[d] is not None:
                    self._read(d, frame, seen.votes)
        return seen

    def _read(self, d: int, frame: Frame, votes) -> None:
        """Compares the panels in the image with the roles' pictures."""
        visible, keypoints = frame.keypoints[d][1], frame.detections[d].keypoints
        likeness = 0.0
        for i, sign in ((1, 1.0), (2, -1.0)):
            panel = slice(i * len(CORNERS), (i + 1) * len(CORNERS))
            corners = keypoints[panel, :2]
            if not visible[panel].all() or np.ptp(corners[:, 0]) < MIN_PANEL_PX:
                continue
            panel_image = _normalized(prints.flatten(frame.image, corners, _TEMPLATE_PX))
            first, second = (float((panel_image * self._templates[r]).mean()) for r in self.roles)
            likeness += sign * (first - second)
        if abs(likeness) > MIN_LIKENESS:
            votes[self.roles[likeness < 0.0]] += abs(likeness)
