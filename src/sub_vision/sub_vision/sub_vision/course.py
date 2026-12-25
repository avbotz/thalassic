"""The course map: where the props are expected, as the team measured them or as an earlier run
found them."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from sub_description.game import Game
from sub_vision.pose import apart, rot_z, spread, wrap

# How far off a map's yaws [rad] and heights [m] are; its positions by the map's own sigma
YAW_SIGMA, HEIGHT_SIGMA = 0.15, 0.1
# Props this many sigma from where the others put them count for less: one of them may be another
# course's
OUTLIER = 2.0
# What hangs on one frame a map has in its places to each other across the water [m], in height [m]
# and in yaw [rad]
ON_ONE_FRAME = {"bin": (0.1, 0.03, 0.05)}
# Yaws known worse than this [rad] do not turn the map; nor do those farther off, which are the wrong
# way round: the crates look much the same from the other side
MAX_YAW_SIGMA = 0.6
# The sigma of a yaw that nobody has measured [rad]
ANY_YAW = 2.0
# The two crates of a role were not measured one by one if they are so much nearer to each other than
# drawn, or farther apart [m]
NOT_MEASURED = 0.5
# From here on [rad] the yaw that a map gives its crates is a mistake, and not how well somebody took it
MISTAKEN = math.radians(45.0)
# What may be without a yaw in a map: a run can see these and not tell how they are turned
MAYBE_UNTURNED = ("bin_", "octagon")

# [x, y, z, yaw] in odom, and its covariance
Pose = tuple[np.ndarray, np.ndarray]
# The gate in its own frame, which everything else in a map is measured from
AT_THE_GATE = np.zeros(4), 1e-6 * np.eye(4)


@dataclass(frozen=True)
class CourseMap:
    """``props`` are ``[x, y, z, yaw]``: x, y and yaw in the gate's frame, z in odom. ``sigma`` [m]
    is how far off they may be, but for those that have one of their own in ``sigmas``. ``gate`` is
    ``[x, y, yaw]`` from where the vehicle is released, x being straight towards the gate, and
    ``left_role`` the role whose pictures hang on its left side. Of the ``unturned`` nobody knows the
    yaw, and the one in ``props`` is a guess: but the crates' is right or half a turn off if they may
    as well lie ``either_way``."""

    props: Mapping[str, np.ndarray]
    sigma: float
    gate: np.ndarray | None = None
    sigmas: Mapping[str, float] = field(default_factory=dict)
    left_role: str | None = None
    unturned: frozenset[str] = frozenset()
    either_way: bool = False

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
            unturned = {
                k for k, v in props.items() if k.startswith(MAYBE_UNTURNED) and "yaw" not in v
            }
            props = {k: {"yaw": 0.0, **v} if k in unturned else v for k, v in props.items()}
            return cls(
                props={
                    k: _numbers(k, v, ("x", "y", "z", "yaw"), "sigma") for k, v in props.items()
                },
                sigma=_sigma("sigma", data["sigma"]),
                gate=None if gate is None else _numbers("gate", gate, ("x", "y", "yaw")),
                sigmas={name: _sigma(f"{name}'s sigma", sigma) for name, sigma in own.items()},
                left_role=data.get("left_role"),
                unturned=frozenset(unturned),
            )
        except KeyError as e:
            raise ValueError(f"{path}: missing key {e}") from e
        except (TypeError, ValueError, AttributeError, yaml.YAMLError) as e:
            raise ValueError(f"{path}: {e}") from e

    def to_dict(self) -> dict:
        """As :meth:`load` reads it from YAML."""

        def flow(keys, values) -> dict[str, float]:
            return {k: round(float(v), 3) for k, v in zip(keys, values, strict=True)}

        gate = {} if self.gate is None else {"gate": flow(("x", "y", "yaw"), self.gate)}
        if self.left_role is not None:
            gate["left_role"] = self.left_role
        props = {name: flow(("x", "y", "z", "yaw"), pose) for name, pose in self.props.items()}
        for name in self.unturned & props.keys():
            del props[name]["yaw"]
        for name, sigma in self.sigmas.items():
            props[name] |= flow(("sigma",), (sigma,))
        return {**gate, "sigma": round(float(self.sigma), 3), "props": props}

    def sigma_of(self, name: str) -> float:
        return self.sigmas.get(name, self.sigma)

    def with_crates_turned(self, game: Game) -> tuple[CourseMap, str]:
        """The map with its crates turned as the two of each role stand in it, and what the crew should
        know about them. The yaw that it gives them may be a guess, or from the file that somebody
        copied, and only says which end of the pipeline is which. If the crates' heights say
        otherwise, or their names where they are all as high, nobody knows that. All stays as it is
        if no two are about as far apart as drawn, or where the roles contradict each other."""
        crates = {name: pose for name, pose in self.props.items() if name.startswith("bin_")}
        lies, ends = [], []
        for role in game.roles:
            pair = [crates.get(f"bin_{role}_{n}") for n in (1, 2)]
            drawn = [crate for crate in game.crates if game.role_of[crate.art] == role]
            if any(crate is None for crate in pair):
                continue
            (a, b), (c, d) = pair, drawn
            if abs(apart(a, b) - apart(c.at, d.at)) < NOT_MEASURED:
                ways = (b - a)[:2], np.subtract(d.at, c.at)
                by_map, by_drawing = (math.atan2(y, x) for x, y in ways)
                lies.append(by_map - by_drawing)
                higher, meant = b[2] - a[2], d.rim - c.rim
                exchanged = higher * meant < -(meant**2) / 2.0
                ends.append(lies[-1] + (math.pi if exchanged else 0.0))
        if not lies:
            return self, ""
        # Twice that is the same whichever of the two is called the first
        doubled = [2.0 * lie for lie in lies]
        if math.cos(doubled[0] - doubled[-1]) < 0.0:
            return self, (
                "the course map's crates: where it has the two of one role contradicts where it has "
                "the other's"
            )
        yaw = _mean(doubled) / 2.0
        given = [pose[3] for name, pose in crates.items() if name not in self.unturned]
        said = _mean(given) if given else ends[0]
        if math.cos(yaw - said) < 0.0:
            yaw += math.pi
        known = bool(given) and all(math.cos(yaw - end) > 0.0 for end in ends)
        turned = {name: np.array([*pose[:3], wrap(yaw)]) for name, pose in crates.items()}
        course = replace(
            self,
            props={**self.props, **turned},
            unturned=frozenset(
                {*self.unturned} - crates.keys() if known else {*self.unturned, *crates}
            ),
            either_way=not known,
        )
        if given and not known:
            return course, (
                "the course map's crates: their yaw contradicts which of each role's two is number 2, "
                "the higher one: the cameras have to tell"
            )
        if given and (off := abs(wrap(yaw - said))) > MISTAKEN:
            return course, (
                f"the course map's crates stand turned by {math.degrees(off):.0f} deg from the yaw "
                "that it gives them: their places count"
            )
        return course, ""

    def gate_at(self, start: np.ndarray, heading: float) -> Pose:
        """The gate in odom, for a release at ``start`` ``[x, y, yaw]`` with the gate at a bearing
        of ``heading``."""
        towards = start[2] + heading
        ahead = rot_z(towards)[:2, :2] @ self.gate[:2]
        covariance = np.diag([self.sigma**2, self.sigma**2, HEIGHT_SIGMA**2, YAW_SIGMA**2])
        # The vehicle is pointed by hand: how all that turns around it
        turning = np.array([-ahead[1], ahead[0], 0.0, 1.0]) * YAW_SIGMA
        return (
            np.array([*(start[:2] + ahead), -0.3, wrap(towards + self.gate[2])]),
            covariance + np.outer(turning, turning),
        )

    def from_start(self) -> np.ndarray:
        """Where the vehicle is released, from the gate, and which way the map has the gate there."""
        x, y = rot_z(-self.gate[2])[:2, :2] @ -self.gate[:2]
        return np.array([x, y, 0.0, wrap(-self.gate[2])])

    def place(
        self, seen: Mapping[str, Pose], start: Pose | None = None
    ) -> tuple[dict[str, Pose], dict[str, float]]:
        """Every prop of the map in odom, by the turn and shift that best fit those ``seen``, the
        gate among them; none while they do not say how the map is turned. And how many sigmas
        those seen are off the map's places all the same, by :func:`together`.

        Without the gate they are those seen and the ``start``: where the vehicle was released, and
        which way the gate was said to be from there. All that is off about the gate then turns
        around the start, so that one prop that was seen far away puts all the others right. The gate
        is placed as well."""
        fixed = {"gate": np.zeros(4)} | ({} if start is None else {"start": self.from_start()})
        seen = seen if start is None else {**seen, "start": start}
        # How something lies says nothing about the map if that does not know it
        seen = {
            name: (pose, _without_yaw(covariance) if name in self.unturned else covariance)
            for name, (pose, covariance) in seen.items()
        }
        names = [name for name in seen if name in fixed or name in self.props]
        if not names or not (self.props or start is not None):
            return {}, {}
        there = np.array([fixed[n] if n in fixed else self.props[n] for n in names])
        here = np.array([seen[n][0] for n in names])
        covariances = np.array([seen[n][1] for n in names])
        yaw_known = covariances[:, 3, 3] < MAX_YAW_SIGMA**2

        turn = self._turn(there, here, yaw_known, [together(name) for name in names])
        if turn is None:
            return {}, {}
        shift = np.mean(here[:, :2] - there[:, :2] @ rot_z(turn)[:2, :2].T, axis=0)
        # Weighted least squares over the shift and the turn. All else is measured from the gate,
        # which has no error of its own
        own = np.array([0.0 if n == "gate" else self.sigma_of(n) ** 2 for n in names])
        position_weights = np.linalg.inv(covariances[:, :2, :2] + own[:, None, None] * np.eye(2))
        yaw_weights = yaw_known / (covariances[:, 3, 3] + YAW_SIGMA**2)
        for _ in range(5):
            arm = there[:, :2] @ rot_z(turn)[:2, :2].T
            off = here[:, :2] - shift - arm
            yaw_off = wrap(here[:, 3] - there[:, 3] - turn)
            jacobian = np.zeros((len(names), 2, 3))
            jacobian[:, 0, 0] = jacobian[:, 1, 1] = 1.0
            jacobian[:, 0, 2], jacobian[:, 1, 2] = -arm[:, 1], arm[:, 0]
            size = np.sqrt(np.einsum("ni,nij,nj->n", off, position_weights, off))
            trust = np.minimum(1.0, OUTLIER / np.maximum(size, 1e-9))
            normal = np.einsum("nki,n,nkl,nlj->ij", jacobian, trust, position_weights, jacobian)
            gradient = np.einsum("nki,n,nkl,nl->i", jacobian, trust, position_weights, off)
            agreed = yaw_weights * (np.abs(yaw_off) < MAX_YAW_SIGMA)
            normal[2, 2] += agreed.sum()
            gradient[2] += agreed @ yaw_off
            step = np.linalg.solve(normal, gradient)
            shift, turn = shift + step[:2], turn + step[2]
        covariance = np.linalg.inv(normal)
        misses: dict[str, list[float]] = {}
        for name, miss in zip(names, size.tolist(), strict=True):
            if name not in fixed:
                misses.setdefault(together(name), []).append(miss)
        off = {what: math.sqrt(np.mean(np.square(some))) for what, some in misses.items()}
        # If those are so many times farther off than the map says, so are the others. Of three or
        # more the worst may be something else
        counted = sorted(off.values())[: max(2, len(off) - 1)]
        worse = max(1.0, math.sqrt(np.mean(np.square(counted)))) if counted else 1.0

        placed = {}
        gate = {} if start is None else {"gate": np.array([0.0, 0.0, -0.3, 0.0])}
        for name, pose in {**self.props, **gate}.items():
            x, y = rot_z(turn)[:2, :2] @ pose[:2]
            jacobian = np.array([[1.0, 0.0, -y], [0.0, 1.0, x], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            sigma = 0.0 if name == "gate" else self.sigma_of(name)
            doubt = jacobian @ covariance @ jacobian.T
            doubt += np.diag([sigma**2, sigma**2, HEIGHT_SIGMA**2, YAW_SIGMA**2])
            doubt[:2, :2] *= worse**2
            placed[name] = (
                np.array([shift[0] + x, shift[1] + y, pose[2], wrap(turn + pose[3])]),
                doubt,
            )
        for what, sigmas in ON_ONE_FRAME.items():
            frame = {name: pose for name, pose in placed.items() if together(name) == what}
            placed |= _by_the_others(frame, seen, *sigmas)
        for name in self.unturned & placed.keys():
            if not (self.either_way and together(name) == "bin"):
                pose, doubt = placed[name]
                placed[name] = pose, _without_yaw(doubt)
        return placed, off

    def corrected(self, seen: Mapping[str, Pose], sigma: float) -> CourseMap:
        """The map as a run leaves it that has ``seen`` props from the gate, each of them off by
        ``sigma`` [m] more than it knows. The others are where those put them, and known as well as
        makes the next run say of them what this one does, if it sees the same: no better for that
        nobody saw them, and no worse from run to run."""
        gate = {"gate": AT_THE_GATE}
        alone, _ = self.place(gate)
        # What was seen worse than the map has it is no news
        seen = {
            name: (pose, covariance)
            for name, (pose, covariance) in seen.items()
            if name not in alone or spread(covariance) < spread(alone[name][1])
        }
        placed, _ = self.place(gate | seen)
        poses = {name: pose.copy() for name, (pose, _) in (placed | seen).items()}
        unturned = {*self.unturned} - seen.keys()
        for name, (_, covariance) in seen.items():
            if covariance[3, 3] < ANY_YAW**2:
                continue
            if name in placed and name not in self.unturned:
                poses[name][3] = placed[name][0][3]
            elif name.startswith(MAYBE_UNTURNED):
                unturned.add(name)
        sigmas = {name: math.hypot(sigma, spread(doubt)) for name, (_, doubt) in seen.items()}
        course = CourseMap(poses, sigma, sigmas=sigmas, unturned=frozenset(unturned))
        after, _ = course.place(gate | seen)
        for name in placed.keys() - seen.keys():
            more = spread(placed[name][1]) ** 2 - spread(after[name][1]) ** 2
            sigmas[name] = math.sqrt(max(self.sigma_of(name) ** 2, sigma**2 + more))
        return replace(course, sigmas=sigmas)

    def without_props(self) -> CourseMap:
        """What is left of a map that is another course's: where the gate was found is not in doubt."""
        return replace(
            self, props={}, sigmas={}, left_role=None, unturned=frozenset(), either_way=False
        )

    @staticmethod
    def _turn(there, here, yaw_known: np.ndarray, kinds: list[str]) -> float | None:
        """A first turn of the map: from the yaws that most ``kinds`` of props agree on, else from the
        two props farthest apart."""
        if yaw_known.any():
            turns = (here - there)[yaw_known, 3]
            agree = np.abs(wrap(turns[:, None] - turns)) < MAX_YAW_SIGMA
            # The crates look much the same from the other side: where it is their word against another's
            # they are not believed
            weights = [(0.9 if kind == "bin" else 1.0) / kinds.count(kind) for kind in kinds]
            weights = np.array(weights)[yaw_known]
            turns = turns[agree[int(np.argmax(agree @ weights))]]
            return math.atan2(np.sin(turns).sum(), np.cos(turns).sum())
        apart = there[:, None, :2] - there[:, :2]
        i, j = np.unravel_index(np.argmax((apart**2).sum(axis=2)), apart.shape[:2])
        if np.hypot(*apart[i, j]) < 2.0:
            return None
        (x, y), (u, v) = apart[i, j], (here[i] - here[j])[:2]
        return math.atan2(v, u) - math.atan2(y, x)


def _by_the_others(
    frame: Mapping[str, Pose], seen: Mapping[str, Pose], aside: float, height: float, yaw: float
) -> dict[str, Pose]:
    """Those on one frame that nobody saw: they are off their places as those are that were
    ``seen``, but for ``aside`` and ``height`` [m] and ``yaw`` [rad]. How far it is turned those tell
    by where they are from each other, and by their own yaws."""
    known = [name for name in frame if name in seen]
    if not known or len(known) == len(frame):
        return {}
    doubt = frame[known[0]][1]  # much the same for all of them
    there = np.array([frame[name][0] for name in known])
    here = np.array([seen[name][0] for name in known])
    covariances = np.array([seen[name][1] for name in known])
    off = here - there
    off[:, 3] = wrap(off[:, 3])
    weights = 1.0 / (np.trace(covariances[:, :2, :2], axis1=1, axis2=2) / 2.0 + aside**2)
    up = 1.0 / (covariances[:, 2, 2] + height**2)
    # From the other side they look much the same
    right_way = (covariances[:, 3, 3] < MAX_YAW_SIGMA**2) & (np.abs(off[:, 3]) < MAX_YAW_SIGMA)
    round_ = right_way / (covariances[:, 3, 3] + yaw**2)
    middle = weights @ there[:, :2] / weights.sum()
    total = weights.sum() + 1.0 / doubt[0, 0]
    lifted = up.sum() + 1.0 / doubt[2, 2]
    shift = weights @ off[:, :2] / total
    arms = there[:, :2] - middle
    now = arms + off[:, :2] - weights @ off[:, :2] / weights.sum()
    # Two that have each other's names say nothing of that
    stiff = max(0.0, weights @ (arms * now).sum(axis=1)) + round_.sum() + 1.0 / YAW_SIGMA**2
    across = weights @ (arms[:, 0] * now[:, 1] - arms[:, 1] * now[:, 0])
    turn = float((across + round_ @ off[:, 3]) / stiff)
    placed = {}
    for name in frame.keys() - seen.keys():
        pose, _ = frame[name]
        x, y = rot_z(turn)[:2, :2] @ (pose[:2] - middle)
        covariance = np.diag([1.0 / total, 1.0 / total, 1.0 / lifted, 1.0 / stiff])
        covariance += np.diag([aside**2, aside**2, height**2, yaw**2])
        covariance[:2, :2] += np.outer((-y, x), (-y, x)) / stiff
        z = pose[2] + up @ off[:, 2] / lifted
        placed[name] = np.array([*(middle + shift + (x, y)), z, wrap(pose[3] + turn)]), covariance
    return placed


def _without_yaw(covariance: np.ndarray) -> np.ndarray:
    free = covariance.copy()
    free[3, :] = free[:, 3] = 0.0
    free[3, 3] = ANY_YAW**2
    return free


def _mean(angles: list[float]) -> float:
    return math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles)))


def together(name: str) -> str:
    """What a prop was put up with, and measured with: the rows of the slalom, the crates of the
    bins. If one of them is not where the map has it, none is."""
    kind = name.split("_")[0]
    return {"table": "octagon", "path": name}.get(kind, kind)


def _sigma(name: str, value: float) -> float:
    if not 0.0 < float(value) < math.inf:
        raise ValueError(f"{name} must be positive, not {value}")
    return float(value)


def _numbers(name: str, values: Mapping, keys: tuple[str, ...], *more: str) -> np.ndarray:
    """Those of ``keys``. It may have ``more``."""
    if missing := [k for k in keys if k not in values]:
        raise ValueError(f"{name} has no {', '.join(missing)}")
    if unknown := set(values) - set(keys) - set(more):
        raise ValueError(f"{name} has an unknown {', '.join(sorted(map(str, unknown)))}")
    numbers = np.array([float(values[k]) for k in keys])
    if not np.isfinite(numbers).all():
        raise ValueError(f"{name} is not finite")
    return numbers
