"""The pool's frame is odom's at the release, unless odometry errs."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np
from pool import CAMERAS, FRONT, GAME, Camera, Course, Errors, Networks, away, turned

from sub_vision.course import CourseMap
from sub_vision.detection import Detection, View
from sub_vision.perception import MAYBE_A_BIN, Perception, PropEstimate

# Props that may share a track, and so its id
KINDS = {"opening": "torpedo", "basket": "table", "image": "octagon", "maybe": "bin"}


def kind_of(name: str) -> str:
    kind = name.split("_")[0]
    return KINDS.get(kind, kind)


class Odometry:
    """``scale`` is of every turn, ``drift`` in [rad/s], ``share`` of the way."""

    def __init__(self, scale=0.0, drift=0.0, share=0.0):
        self.scale, self.drift, self.share = scale, drift, share
        self.yaw, self.shift = 0.0, np.zeros(3)
        self._last: tuple[float, np.ndarray] | None = None

    def go(self, stamp: float, base: np.ndarray) -> None:
        if self._last is not None:
            before, last = self._last
            here = self.of(base)
            self.yaw += self.scale * (base[3] - last[3]) + self.drift * (stamp - before)
            step = turned((base[:3] - last[:3]) * (1, 1, 0), self.yaw)
            self.shift += here[:3] - self.of(base)[:3] + self.share * step
        self._last = stamp, np.array(base)

    def of(self, pose: np.ndarray) -> np.ndarray:
        yaw = math.remainder(pose[3] + self.yaw, math.tau)
        return np.array([*(turned(pose[:3], self.yaw) + self.shift), yaw])

    def back(self, poses: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [turned(poses[:, :3] - self.shift, -self.yaw), poses[:, 3] - self.yaw]
        )

    def begin_at(self, x: float, y: float, yaw: float) -> None:
        self.shift = turned(self.shift - (x, y, 0.0), -yaw)
        self.yaw -= yaw


class Laws:
    def __init__(self):
        self._known: dict[int, tuple[str, int]] = {}

    def check(self, props: Iterable[PropEstimate], now: float) -> None:
        props = list(props)
        names = [p.name for p in props]
        assert len(set(names)) == len(names)
        assert set(names) <= {*GAME.prop_names(), MAYBE_A_BIN}
        if not props:
            return
        poses = np.array([p.pose for p in props])
        covariances = np.array([p.covariance for p in props])
        assert np.isfinite(poses).all() and (np.abs(poses[:, 3]) <= math.pi + 1e-9).all()
        np.testing.assert_allclose(covariances, covariances.transpose(0, 2, 1), atol=1e-9)
        assert np.linalg.eigvalsh(covariances).min() > 0.0, "a covariance is not positive"
        for p in props:
            assert (p.id > 0) == (p.times_seen > 0), p.name
            assert p.stamp <= now + 1e-6, p.name
            if p.id:
                kind, seen = self._known.setdefault(p.id, (kind_of(p.name), 0))
                assert kind == kind_of(p.name), f"{p.name} has the number of a {kind}"
                assert p.times_seen >= seen or kind in ("octagon", "bin"), p.name
                self._known[p.id] = kind, p.times_seen


class Swim:
    def __init__(
        self,
        *courses: Course,
        known: CourseMap | None = None,
        heading: float | None = None,
        errors: Errors | None = None,
        odometry: Odometry | None = None,
        gate_within=7.0,
        seed=0,
        order=0,
        distortion=(0.0,) * 5,
    ):
        self.course, self.perception = courses[0], Perception(GAME, known, gate_within)
        self.perception.set_start_heading(heading)
        self.networks = Networks(courses, errors or Errors(), seed)
        self.cameras, self._mapped = {c: Camera(c, distortion) for c in CAMERAS}, known is not None
        self.odometry, self.laws = odometry or Odometry(), Laws()
        self._truths = {
            name: [courses[0].poses[n] for n in self._either(name) if n in courses[0].poses]
            for name in GAME.prop_names()
        }
        self.time = 0.0
        self.props: dict[str, PropEstimate] = {}
        # What Perception gets of the detections, and the labels looked for, None: all
        self.report: Callable[[View, list[Detection]], list[Detection]] = lambda _, found: found
        self.looks_for: frozenset[str] | None = None
        self.picture: Callable[[View], np.ndarray] | None = None
        # The largest error squared, in sigmas and by degree of freedom; None: any
        self.surest: float | None = 6.0
        self.surprises: list[float] = []
        self.map_is_right = True
        self._order = np.random.default_rng(order)
        self._phase = np.random.default_rng([seed, 2]).uniform(0, 6, 6)

    def to(self, *way, rate=4.0, speed=0.5, turn=0.6, cameras=CAMERAS):
        """Along waypoints [x, y, z, yaw] from the first; a fifth number: the least time to it
        [s]."""
        for a, b in itertools.pairwise(way):
            start, step = np.array(a[:4]), np.array(b[:4]) - a[:4]
            seconds = max(np.linalg.norm(step[:3]) / speed, abs(step[3]) / turn, *b[4:])
            steps = max(1, math.ceil(seconds * rate - 1e-6))
            for i in range(steps):
                self.look(start + step * i / steps, cameras)
                self.time += 1.0 / rate
                yield self.props

    def away(self, seconds: float, turns=0.0, at=(12.0, -6.0, -1.1, 0.0)) -> None:
        looks_for, report, self.looks_for = self.looks_for, self.report, frozenset()
        self.report = lambda *_: []
        there = (*at[:3], at[3] + turns * math.tau, seconds)
        self.swim(at, there, rate=0.5, turn=math.inf, cameras=[FRONT])
        self.looks_for, self.report = looks_for, report

    def swim(self, *way, **options) -> dict[str, PropEstimate]:
        for _ in self.to(*way, **options):
            pass
        return self.props

    def look(self, base: np.ndarray, cameras=CAMERAS) -> None:
        waves = np.sin(self.time * np.array([0.9, 1.1, 0.7, 1.3, 1.7, 1.4]) + self._phase)
        sway = turned(waves[:3] * (0.02, 0.02, 0.01), base[3])
        base = base + np.array([*sway, math.radians(1.0) * waves[3]])
        self.odometry.go(self.time, base)
        for name in cameras:
            view = self.cameras[name].view(base, self.time, np.radians(0.7) * waves[4:])
            found = self.networks.look(view)
            self._order.shuffle(found)
            self.take_in(self.believed(view), self.report(view, found))
        self.check()

    def check(self) -> None:
        props = self.told()
        self.laws.check(props, self.time)
        self._check_doubts(
            [p for p in props if (p.times_seen or self.map_is_right) and p.name != MAYBE_A_BIN]
        )
        self.props = {p.name: p for p in props}

    def take_in(self, view: View, found: list[Detection]) -> None:
        image = None if self.picture is None else self.picture(view)
        self.perception.process(view, found, image, self.looks_for)

    def told(self) -> list[PropEstimate]:
        return self.perception.props(self.time)

    def _check_doubts(self, props: list[PropEstimate]) -> None:
        if not props or self.surest is None:
            return
        off = self._errors(props)
        covariances = np.array([p.covariance for p in props])
        surprise = (off[:, None] @ np.linalg.solve(covariances, off[:, :, None])).ravel() / 4.0
        worst = int(np.argmax(surprise))
        assert surprise[worst] < self.surest, (
            f"{props[worst].name} after {self.time:.1f} s: {off[worst].round(3)} off, "
            f"with sigmas of {np.sqrt(np.diag(covariances[worst])).round(3)}"
        )
        self.surprises += surprise.tolist()

    def believed(self, view: View) -> View:
        rotation = view.rotation @ self.networks.mounts[view.camera]
        rotation = turned(rotation.T, self.odometry.yaw).T
        position = turned(view.position, self.odometry.yaw) + self.odometry.shift
        return replace(view, rotation=rotation, position=position)

    def begin_at(self, x: float, y: float, yaw: float) -> None:
        self.perception.reset((x, y, yaw))
        self.odometry.begin_at(x, y, yaw)

    def _either(self, name: str) -> list[str]:
        alike = name.startswith("bin_") and not self._mapped
        return [f"{name[:-1]}{i}" for i in (1, 2)] if alike else [name]

    def _errors(self, props: list[PropEstimate]) -> np.ndarray:
        found = self.odometry.back(np.array([p.pose for p in props]))
        off = np.empty_like(found)
        for i, p in enumerate(props):
            assert self._truths[p.name], f"a {p.name} that is not there after {self.time:.1f} s"
            each = found[i] - np.array(self._truths[p.name])
            off[i] = each[np.argmin(np.hypot(each[:, 0], each[:, 1]))]
        off[:, :3] = turned(off[:, :3], self.odometry.yaw)
        off[:, 3] = np.remainder(off[:, 3] + math.pi, math.tau) - math.pi
        return off

    def error(self, name: str) -> np.ndarray:
        return away(self.props[name].pose, self.odometry.of(self.course.poses[name]))

    def off(self, name: str) -> float:
        return math.hypot(*self.error(name)[:2])

    def seen(self) -> set[str]:
        return {p.name for p in self.props.values() if p.times_seen and p.name != MAYBE_A_BIN}
