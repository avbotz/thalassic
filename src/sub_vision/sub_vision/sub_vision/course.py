"""Where the props are expected, as measured or as an earlier run found them."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from sub_description.game import Game
from sub_vision.pose import apart, mean_angle, rot_z, spread, wrap

YAW_SIGMA = 0.15  # [rad]
HEIGHT_SIGMA = 0.1  # [m]
OUTLIER = 2.0  # sigmas, beyond which a prop counts for less
# The crates to each other, which hang on one frame
CRATES_ASIDE = 0.1  # [m]
CRATES_UP = 0.03  # [m]
CRATES_TURNED = 0.05  # [rad]
MAX_YAW_SIGMA = 0.6  # [rad]
UNKNOWN_YAW_SIGMA = 2.0  # [rad]
MAX_OFF_THE_DRAWING = 0.5  # [m]
MIN_BASELINE = 2.0  # [m]
MOST_ROUNDS = 5

Pose = tuple[np.ndarray, np.ndarray]  # [x, y, z, yaw] in odom, and its covariance
AT_THE_GATE: Pose = (np.zeros(4), 1e-6 * np.eye(4))
GATE_BAR = np.array([0.0, 0.0, -0.3, 0.0])


@dataclass(frozen=True)
class CourseMap:
    props: Mapping[str, np.ndarray]  # x, y and yaw in the gate's frame, z in odom
    sigma: float  # [m]
    # [x, y, yaw] from the release, x being straight towards the gate
    gate: np.ndarray | None = None
    sigmas: Mapping[str, float] = field(default_factory=dict)  # [m]
    left_role: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> CourseMap:
        try:
            data = yaml.safe_load(Path(path).read_text())
            if not isinstance(data, dict):
                raise ValueError("not a course map")
            if unknown := set(data) - {"gate", "left_role", "sigma", "props"}:
                raise ValueError(f"unknown {', '.join(sorted(map(str, unknown)))}")
            gate, props = data.get("gate"), data["props"] or {}
            own = {name: values["sigma"] for name, values in props.items() if "sigma" in values}
            props = {k: {"yaw": 0.0, **v} if kind_of(k) == "bin" else v for k, v in props.items()}
            return cls(
                props={
                    k: _numbers(k, v, ("x", "y", "z", "yaw"), "sigma") for k, v in props.items()
                },
                sigma=_sigma("sigma", data["sigma"]),
                gate=None if gate is None else _numbers("gate", gate, ("x", "y", "yaw")),
                sigmas={name: _sigma(f"{name}'s sigma", sigma) for name, sigma in own.items()},
                left_role=data.get("left_role"),
            )
        except KeyError as e:
            raise ValueError(f"{path}: missing key {e}") from e
        except (TypeError, ValueError, AttributeError, yaml.YAMLError) as e:
            raise ValueError(f"{path}: {e}") from e

    def to_dict(self) -> dict:
        def flow(keys, values) -> dict[str, float]:
            return {k: round(float(v), 3) for k, v in zip(keys, values, strict=True)}

        gate = {} if self.gate is None else {"gate": flow(("x", "y", "yaw"), self.gate)}
        if self.left_role is not None:
            gate["left_role"] = self.left_role
        props = {name: flow(("x", "y", "z", "yaw"), pose) for name, pose in self.props.items()}
        for name, sigma in self.sigmas.items():
            props[name] |= flow(("sigma",), (sigma,))
        return {**gate, "sigma": round(float(self.sigma), 3), "props": props}

    def sigma_of(self, name: str) -> float:
        return self.sigmas.get(name, self.sigma)

    def checked(self, game: Game) -> CourseMap:
        if unknown := set(self.props) - set(game.prop_names()):
            raise ValueError(f"the course map has unknown props: {', '.join(sorted(unknown))}")
        if self.left_role not in (None, *game.roles):
            raise ValueError(f"the course map's left_role is no role: {self.left_role}")
        return self.with_crates_turned(game)

    def with_crates_turned(self, game: Game) -> CourseMap:
        ways = []
        for role in game.roles:
            pair = [self.props.get(f"bin_{role}_{n}") for n in (1, 2)]
            one, two = (crate for crate in game.crates if game.role_of[crate.art] == role)
            if any(crate is None for crate in pair):
                continue
            (a, b), drawn = pair, np.subtract(two.at, one.at)
            if abs(apart(a, b) - math.hypot(*drawn)) < MAX_OFF_THE_DRAWING:
                higher, meant = b[2] - a[2], two.rim - one.rim
                x, y = (a - b if higher * meant < -(meant**2) / 2.0 else b - a)[:2]
                ways.append(math.atan2(y, x) - math.atan2(drawn[1], drawn[0]))
        if not ways or math.cos(ways[0] - ways[-1]) < 0.0:
            return self
        yaw = mean_angle(ways)
        turned = {
            name: np.array([*pose[:3], yaw])
            for name, pose in self.props.items()
            if kind_of(name) == "bin"
        }
        return replace(self, props={**self.props, **turned})

    def from_start(self) -> np.ndarray:
        """The release in the gate's frame, its yaw straight to the gate."""
        x, y = rot_z(-self.gate[2])[:2, :2] @ -self.gate[:2]
        return np.array([x, y, 0.0, wrap(-self.gate[2])])

    def place(
        self, seen: Mapping[str, Pose], start: Pose | None = None
    ) -> tuple[dict[str, Pose], dict[str, float]]:
        """None if the turn stays open; and how many sigmas they are off."""
        props, fixed = {**self.props}, {"gate": np.zeros(4)}
        if start is not None:
            # The gate's error then turns around the start: one prop far away puts it right
            props, seen = {**props, "gate": GATE_BAR}, {**seen, "start": start}
            fixed["start"] = self.from_start()
        names = [name for name in seen if name in fixed or name in self.props]
        if not names or not props:
            return {}, {}
        there = np.array([fixed[n] if n in fixed else self.props[n] for n in names])
        sigmas = np.array([0.0 if name == "gate" else self.sigma_of(name) for name in names])
        laid = _lay(there, [seen[name] for name in names], sigmas, [together(n) for n in names])
        if laid is None:
            return {}, {}
        misses = dict(zip(names, laid.misses.tolist(), strict=True))
        off = _off_together({name: miss for name, miss in misses.items() if name not in fixed})
        placed = self._placed(props, laid, _scale(list(off.values())))
        crates = {name: pose for name, pose in placed.items() if kind_of(name) == "bin"}
        return placed | _by_the_others(crates, seen), off

    def _placed(
        self, props: Mapping[str, np.ndarray], laid: _Laid, scale: float
    ) -> dict[str, Pose]:
        poses = np.array(list(props.values()))
        poses[:, :2] = poses[:, :2] @ rot_z(laid.turn)[:2, :2].T
        jacobian = np.zeros((len(props), 4, 3))
        jacobian[:, 0, 0] = jacobian[:, 1, 1] = jacobian[:, 3, 2] = 1.0
        jacobian[:, 0, 2], jacobian[:, 1, 2] = -poses[:, 1], poses[:, 0]
        doubts = jacobian @ laid.covariance @ jacobian.transpose(0, 2, 1)
        sigmas = [0.0 if name == "gate" else self.sigma_of(name) for name in props]
        doubts[:, 0, 0] += np.square(sigmas)
        doubts[:, 1, 1] += np.square(sigmas)
        doubts[:, 2, 2], doubts[:, 3, 3] = HEIGHT_SIGMA**2, doubts[:, 3, 3] + YAW_SIGMA**2
        doubts[:, :2, :2] *= scale**2
        poses[:, :2] += laid.shift
        poses[:, 3] = wrap(laid.turn + poses[:, 3])
        return dict(zip(props, zip(poses, doubts, strict=True), strict=True))

    def corrected(self, seen: Mapping[str, Pose], sigma: float) -> CourseMap:
        """What nobody saw gets neither surer nor less sure from run to run."""
        gate = {"gate": AT_THE_GATE}
        alone, _ = self.place(gate)

        def is_news(name: str, covariance: np.ndarray) -> bool:
            if name in alone:
                return spread(covariance) < spread(alone[name][1])
            return covariance[3, 3] < UNKNOWN_YAW_SIGMA**2

        seen = {name: pose for name, pose in seen.items() if is_news(name, pose[1])}
        placed, _ = self.place(gate | seen)
        poses = {name: pose.copy() for name, (pose, _) in (placed | seen).items()}
        for name, (_, covariance) in seen.items():
            if covariance[3, 3] >= UNKNOWN_YAW_SIGMA**2:
                poses[name][3] = placed[name][0][3]
        sigmas = {name: math.hypot(sigma, spread(doubt)) for name, (_, doubt) in seen.items()}
        course = CourseMap(poses, sigma, sigmas=sigmas)
        after, _ = course.place(gate | seen)
        for name in placed.keys() - seen.keys():
            more = spread(placed[name][1]) ** 2 - spread(after[name][1]) ** 2
            sigmas[name] = math.sqrt(max(self.sigma_of(name) ** 2, sigma**2 + more))
        return replace(course, sigmas=sigmas)

    def without_props(self) -> CourseMap:
        return replace(self, props={}, sigmas={}, left_role=None)


@dataclass(frozen=True)
class _Laid:
    turn: float  # [rad]
    shift: np.ndarray  # [m]
    covariance: np.ndarray
    misses: np.ndarray  # [sigma]


def _lay(there: np.ndarray, seen: list[Pose], sigmas: np.ndarray, kinds: list[str]) -> _Laid | None:
    """Weighted least squares from places ``there`` on the map to those ``seen``; None if the turn
    stays open.
    """
    here = np.array([pose for pose, _ in seen])
    covariances = np.array([covariance for _, covariance in seen])
    yaw_known = covariances[:, 3, 3] < MAX_YAW_SIGMA**2
    turn = _first_turn(there, here, yaw_known, kinds)
    if turn is None:
        return None
    shift = np.mean(here[:, :2] - there[:, :2] @ rot_z(turn)[:2, :2].T, axis=0)
    own = sigmas[:, None, None] ** 2 * np.eye(2)
    weights = np.linalg.inv(covariances[:, :2, :2] + own)
    yaw_weights = yaw_known / (covariances[:, 3, 3] + YAW_SIGMA**2)
    jacobian = np.zeros((len(seen), 2, 3))
    jacobian[:, 0, 0] = jacobian[:, 1, 1] = 1.0
    for _ in range(MOST_ROUNDS):
        arm = there[:, :2] @ rot_z(turn)[:2, :2].T
        off = here[:, :2] - shift - arm
        yaw_off = wrap(here[:, 3] - there[:, 3] - turn)
        jacobian[:, 0, 2], jacobian[:, 1, 2] = -arm[:, 1], arm[:, 0]
        misses = np.sqrt((off * (weights @ off[:, :, None])[:, :, 0]).sum(axis=1))
        trust = np.minimum(1.0, OUTLIER / np.maximum(misses, 1e-9))
        weighted = (trust[:, None, None] * weights @ jacobian).reshape(-1, 3).T
        normal, gradient = weighted @ jacobian.reshape(-1, 3), weighted @ off.ravel()
        agreed = yaw_weights * (np.abs(yaw_off) < MAX_YAW_SIGMA)
        normal[2, 2] += agreed.sum()
        gradient[2] += agreed @ yaw_off
        step = np.linalg.solve(normal, gradient)
        shift, turn = shift + step[:2], turn + step[2]
        if np.abs(step).max() < 1e-4:
            break
    return _Laid(turn, shift, np.linalg.inv(normal), misses)


def _first_turn(there, here, yaw_known: np.ndarray, kinds: list[str]) -> float | None:
    if yaw_known.any():
        turns = (here - there)[yaw_known, 3]
        agree = np.abs(wrap(turns[:, None] - turns)) < MAX_YAW_SIGMA
        weights = [(0.9 if kind == "bin" else 1.0) / kinds.count(kind) for kind in kinds]
        weights = np.array(weights)[yaw_known]
        turns = turns[agree[int(np.argmax(agree @ weights))]]
        return mean_angle(turns)
    between = there[:, None, :2] - there[:, :2]
    i, j = np.unravel_index(np.argmax((between**2).sum(axis=2)), between.shape[:2])
    if np.hypot(*between[i, j]) < MIN_BASELINE:
        return None
    (x, y), (u, v) = between[i, j], (here[i] - here[j])[:2]
    return math.atan2(v, u) - math.atan2(y, x)


def _off_together(misses: Mapping[str, float]) -> dict[str, float]:
    of: dict[str, list[float]] = {}
    for name, miss in misses.items():
        of.setdefault(together(name), []).append(miss)
    return {what: math.sqrt(np.mean(np.square(some))) for what, some in of.items()}


def _scale(off: list[float]) -> float:
    """Of three or more the worst may be false."""
    counted = sorted(off)[: max(2, len(off) - 1)]
    return max(1.0, math.sqrt(np.mean(np.square(counted)))) if counted else 1.0


def _by_the_others(crates: Mapping[str, Pose], seen: Mapping[str, Pose]) -> dict[str, Pose]:
    known = [name for name in crates if name in seen]
    if not known or len(known) == len(crates):
        return {}
    doubt = crates[known[0]][1]
    there = np.array([crates[name][0] for name in known])
    here = np.array([seen[name][0] for name in known])
    covariances = np.array([seen[name][1] for name in known])
    off = here - there
    off[:, 3] = wrap(off[:, 3])
    level = np.trace(covariances[:, :2, :2], axis1=1, axis2=2) / 2.0
    weights = 1.0 / (level + CRATES_ASIDE**2)
    up = 1.0 / (covariances[:, 2, 2] + CRATES_UP**2)
    # From the other side they look much the same
    right_way = (covariances[:, 3, 3] < MAX_YAW_SIGMA**2) & (np.abs(off[:, 3]) < MAX_YAW_SIGMA)
    by_yaw = right_way / (covariances[:, 3, 3] + CRATES_TURNED**2)
    middle = weights @ there[:, :2] / weights.sum()
    total = weights.sum() + 1.0 / doubt[0, 0]
    lifted = up.sum() + 1.0 / doubt[2, 2]
    shift = weights @ off[:, :2] / total
    arms = there[:, :2] - middle
    now = arms + off[:, :2] - weights @ off[:, :2] / weights.sum()
    stiff = max(0.0, weights @ (arms * now).sum(axis=1)) + by_yaw.sum() + 1.0 / YAW_SIGMA**2
    across = weights @ (arms[:, 0] * now[:, 1] - arms[:, 1] * now[:, 0])
    turn = float((across + by_yaw @ off[:, 3]) / stiff)
    own = np.diag([CRATES_ASIDE**2, CRATES_ASIDE**2, CRATES_UP**2, CRATES_TURNED**2])
    placed = {}
    for name in crates.keys() - seen.keys():
        pose, _ = crates[name]
        x, y = rot_z(turn)[:2, :2] @ (pose[:2] - middle)
        covariance = np.diag([1.0 / total, 1.0 / total, 1.0 / lifted, 1.0 / stiff]) + own
        covariance[:2, :2] += np.outer((-y, x), (-y, x)) / stiff
        z = pose[2] + up @ off[:, 2] / lifted
        placed[name] = np.array([*(middle + shift + (x, y)), z, wrap(pose[3] + turn)]), covariance
    return placed


def kind_of(name: str) -> str:
    return name.split("_")[0]


def together(name: str) -> str:
    kind = kind_of(name)
    return {"table": "octagon", "path": name}.get(kind, kind)


def _sigma(name: str, value: float) -> float:
    if not 0.0 < float(value) < math.inf:
        raise ValueError(f"{name} must be positive, not {value}")
    return float(value)


def _numbers(name: str, values: Mapping, keys: tuple[str, ...], *more: str) -> np.ndarray:
    if missing := [k for k in keys if k not in values]:
        raise ValueError(f"{name} has no {', '.join(missing)}")
    if unknown := set(values) - set(keys) - set(more):
        raise ValueError(f"{name} has an unknown {', '.join(sorted(map(str, unknown)))}")
    numbers = np.array([float(values[k]) for k in keys])
    if not np.isfinite(numbers).all():
        raise ValueError(f"{name} is not finite")
    return numbers
