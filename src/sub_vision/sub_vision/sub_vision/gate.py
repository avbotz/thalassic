"""The gate, by its keypoints or its pictures. From behind it is blank."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator

import numpy as np

from sub_description.game import Game
from sub_vision import prints
from sub_vision.detection import CORNERS, KEYPOINTS
from sub_vision.drift import Release
from sub_vision.estimate import LastingErrors
from sub_vision.frame import Features, Found, Frame, Sighting, Thing, diamond
from sub_vision.kind import Faces
from sub_vision.matching import assemble
from sub_vision.pose import apart, fit, project, rot_z, wrap
from sub_vision.track import Track
from sub_vision.tracker import CONFIRMED_FIT_FACTOR, PropTracker

SIDES = ("left", "right")
GOOD_FIT_SHARE = 0.017
MIN_GOOD_FIT_PX = 6.0
WORST_YAW = 0.6  # [rad], sigma: a leg alone does not say how the gate is turned
KEYPOINT_SIGMA = 0.025  # [m]
MIN_KEYPOINT_SIGMA_PX = 4.0
KEYPOINT_SIGMA_GROWS_FROM = 8.0  # [m]
KEYPOINT_SIGMA_POWER = 6
BOX_TURNS = (-0.9, -0.45, 0.0, 0.45, 0.9)  # [rad]
PANEL_SIGMA = 0.07  # [m]
ROLE_VOTES = 3.0
# A pole so nearly in line with a leg or the divider is a part of it
BESIDE = 0.15  # [m]
BESIDE_TURNED = 0.01  # [rad]
MIN_OVERLAP = 0.7
MIN_PANEL_PX = 16
MIN_LIKENESS = 0.3
PANEL_PX = 32


def _mirrored(name: str) -> str:
    return "_".join({"left": "right", "right": "left"}.get(word, word) for word in name.split("_"))


class Gates(PropTracker):
    spacing = 2.0
    height = (-0.3, 0.4)
    height_limits = (-1.2, 0.1)
    reach = 7.0
    faces = Faces.FRONT_AND_BACK
    last_stays = True

    def __init__(self, game: Game, release: Release, numbers: Iterator[int]):
        super().__init__(numbers)
        self._game, self.release = game, release
        points = game.gate_keypoints
        self.roles = tuple(game.roles)
        images = [art for role in game.roles.values() for art in role.images]
        self.labels, self._pictures = frozenset(("gate", *images)), frozenset(images)
        self.keypoints = np.array([points[name] for name in KEYPOINTS["gate"]])
        self._width = float(np.ptp(self.keypoints[:, 1]))
        self._part_of_keypoint = np.repeat([-1, *range(len(SIDES))], len(CORNERS))
        self.panels = {
            side: np.array([points[f"{side}_panel_{corner}"] for corner in CORNERS])
            for side in SIDES
        }
        # Nearer, a lone picture may be on either panel
        self.same_label_spacing = math.dist(*(panel.mean(axis=0) for panel in self.panels.values()))
        top = points["upper_left"][2]
        divider = (0.0, 0.0, top), (0.0, 0.0, -game.props["gate"]["divider"])
        legs = [points[f"lower_{side}"] for side in SIDES]
        self._post_ends = np.array([divider, *(((0.0, foot[1], top), foot) for foot in legs)])
        # Its keypoints' offsets, then each picture's corners'
        first, each = 2 * len(self.keypoints), 2 * len(CORNERS)
        self._offset_of = {art: first + each * i for i, art in enumerate(images)}
        self.errors = LastingErrors(
            own=first + each * len(images), parts=len(SIDES), loose=PANEL_SIGMA
        )
        self._front = {left: self._front_with(left) for left in (None, *self.roles)}
        self._back = self._seen_from_behind()
        self._prints = {role: prints.load(f"gate_{role.lower()}", PANEL_PX) for role in self.roles}

    def _front_with(self, left: str | None) -> Features:
        outline = self.keypoints[: len(CORNERS)]
        things, offsets = [Thing("gate", outline, self.keypoints, part=self._part_of_keypoint)], [0]
        for taken_for in self.roles:
            there = self._sides(left or taken_for)
            for part, (side, role) in enumerate(self._sides(taken_for).items()):
                for art in self._game.roles[role].images:
                    is_there = there[side] == role
                    for real in (art,) if is_there else self._game.roles[there[side]].images:
                        things.append(self._picture(art, real, side, part, taken_for))
                        offsets.append(self._offset_of[real])
        return Features(things, offsets)

    def _picture(self, art: str, real: str, side: str, part: int, left: str) -> Thing:
        panel = self.panels[side]
        middle, size = panel.mean(axis=0), np.ptp(panel[:, 1])
        right, up, width, height = self._game.art["gate"][real]
        at = middle + np.array([0.0, -right * size, up * size])
        return Thing(art, diamond(at, width * size, height * size), panel, votes=left, part=part)

    def _seen_from_behind(self) -> Features:
        """Left is right then, and a model may put the panels where the front has them."""
        points = self._game.gate_keypoints
        keypoints = np.array([points[_mirrored(name)] for name in KEYPOINTS["gate"]])
        keypoints[len(CORNERS) :] = np.nan
        return Features([Thing("gate", self.keypoints[: len(CORNERS)], keypoints)], [0])

    def roles_on(self, track: Track) -> dict[str, str]:
        left = track.votes.reading(ROLE_VOTES)
        return {} if left is None else self._sides(left)

    def _sides(self, left: str) -> dict[str, str]:
        return dict(zip(SIDES, sorted(self.roles, key=lambda role: role != left), strict=True))

    def posts_among(self, seen_from: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """``ends`` ``(N, 2, 3)`` are directions to their upper and lower ends from ``seen_from``
        ``(N, 3)``.
        """
        posts = [self._post_ends @ rot_z(t.mean[3]).T + t.mean[:3] for t in self.tracks]
        x, y, z = np.moveaxis(np.concatenate(posts) - seen_from[:, None, None], 3, 0)
        away = np.hypot(x, y)[..., 0]
        bearing = np.arctan2(ends[:, 0, 1], ends[:, 0, 0])[:, None]
        beside = np.abs(wrap(np.arctan2(y[..., 0], x[..., 0]) - bearing)) * away
        upper, lower = np.moveaxis(z, 2, 0) / away
        high, low = (ends[..., 2] / np.hypot(ends[..., 0], ends[..., 1])).T[..., None]
        within = np.minimum(high, upper) - np.maximum(low, lower)
        in_line = beside < BESIDE + BESIDE_TURNED * away
        return (in_line & (within > MIN_OVERLAP * (high - low))).any(axis=1)

    def keypoint_px(self, distance: float, focal: float) -> float:
        near = max(MIN_KEYPOINT_SIGMA_PX, KEYPOINT_SIGMA * focal / distance)
        return near * max(1.0, distance / KEYPOINT_SIGMA_GROWS_FROM) ** KEYPOINT_SIGMA_POWER

    def worst_rms_px(self, distance: float, focal: float) -> float:
        return max(MIN_GOOD_FIT_PX, GOOD_FIT_SHARE * self._width * focal / distance)

    def features(self, track: Track | None, frame: Frame) -> Features:
        if track is None:
            return self._front[None]
        in_front = self.view(track.mean, frame.camera.position)[1] > 0.0
        return self._front[track.votes.reading(ROLE_VOTES)] if in_front else self._back

    def find(self, frame: Frame) -> Iterator[tuple[np.ndarray, Found]]:
        features = self._front[None]
        for d in frame.untaken(("gate",)):
            if frame.keypoints[d] is None:
                made = assemble(self, frame, np.array([d]), features, 0.3, BOX_TURNS)
                state = None if made is None else made[0]
            else:
                state = self._fitted(frame, d)
            if state is not None:
                yield from self._as_turned(state, [(d, features, 0)], frame)
        yield from self._find_by_pictures(frame, features)

    def _find_by_pictures(self, frame: Frame, features: Features):
        among = frame.untaken(self._pictures)
        while len(among) >= 2 and (made := assemble(self, frame, among, features, 0.2)):
            state, found = made
            # Near the release there is no octagon
            enough = 2 if self.release.is_near(state) else 3
            panels = {features.things[k].part for *_, k in found}
            if len(found) < enough or len(panels) < 2:
                return
            yield from self._as_turned(state, found, frame)
            among = among[~np.isin(among, [d for d, *_ in found])]

    def _fitted(self, frame: Frame, d: int) -> np.ndarray | None:
        rays, is_visible = frame.keypoints[d]
        points, rays = self.keypoints[is_visible], rays[is_visible]
        part = self._part_of_keypoint[is_visible]
        if len(points) < 2:
            return None
        focal = frame.camera.focal
        rough_distance = self._width / float(np.ptp(frame.edges[d][::2]))
        sigma = np.full(rays.shape, MIN_KEYPOINT_SIGMA_PX)
        sigma[part >= 0, 0] = math.hypot(
            MIN_KEYPOINT_SIGMA_PX, PANEL_SIGMA * focal / rough_distance
        )
        fitted = fit(points, rays, frame.camera, sigma)
        if fitted is None or fitted.covariance[3, 3] > WORST_YAW**2:
            return None
        state = fitted.state
        axes = np.repeat(frame.camera.rotation.T[None, :2], len(points), axis=0)
        off = rays - np.column_stack(
            [project(state, points, axes[:, i], frame.camera)[0] for i in (0, 1)]
        )
        for i in set(part[part >= 0].tolist()):
            off[part == i, 0] -= off[part == i, 0].mean()
        rms = focal * math.sqrt(float((off**2).sum()) / len(points))
        distance = self.view(state, frame.camera.position)[0]
        known = any(t.confirmed and apart(t.mean, state) < self.spacing for t in self.tracks)
        worst = self.worst_rms_px(distance, focal) * (CONFIRMED_FIT_FACTOR if known else 1.0)
        return state if rms <= worst else None

    def _is_from_behind(self, state: np.ndarray, frame: Frame) -> bool:
        for track in self.tracks:
            if apart(track.mean, state) < self.spacing:
                return math.cos(track.mean[3] - state[3]) < 0.0
        way = state[:2] - self.release.pose[:2]
        return np.hypot(*way) > 1.0 and way @ (state[:2] - frame.camera.position[:2]) < 0.0

    def _as_turned(self, state, found: Found, frame) -> Iterator[tuple[np.ndarray, Found]]:
        if self._is_from_behind(state, frame):
            state = np.array([*state[:3], wrap(state[3] + np.pi)])
            found = [
                (d, self._back, 0) for d, _, k in found if k == 0 and self._has_frame(frame, d)
            ]
        if found:
            yield state, found

    @staticmethod
    def _has_frame(frame: Frame, d: int) -> bool:
        keypoints = frame.keypoints[d]
        return keypoints is None or keypoints[1][: len(CORNERS)].any()

    def sighting(self, frame: Frame, state: np.ndarray, found: Found) -> Sighting:
        seen = super().sighting(frame, state, found)
        if frame.image is not None:
            for d, features, k in found:
                if k == 0 and features is not self._back and frame.keypoints[d] is not None:
                    seen.votes.update(self._read(d, frame))
        return seen

    def _read(self, d: int, frame: Frame) -> Counter:
        is_visible, keypoints = frame.keypoints[d][1], frame.detections[d].keypoints
        left, right = self.roles
        lead = 0.0
        for i, sign in ((1, 1.0), (2, -1.0)):
            panel = slice(i * len(CORNERS), (i + 1) * len(CORNERS))
            corners = keypoints[panel, :2]
            if not is_visible[panel].all() or np.ptp(corners[:, 0]) < MIN_PANEL_PX:
                continue
            image = prints.flatten(frame.image, corners, PANEL_PX)
            like = {
                role: float(prints.likeness(image, printed)[0, 0])
                for role, printed in self._prints.items()
            }
            lead += sign * (like[left] - like[right])
        if abs(lead) <= MIN_LIKENESS:
            return Counter()
        return Counter({left if lead > 0.0 else right: abs(lead)})
