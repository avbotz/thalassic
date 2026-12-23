"""The course map: where the props are expected, as the team measured them or as an earlier run
found them."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from sub_vision.pose import rot_z, wrap

# How far off a map's yaws [rad] and heights [m] are; its positions by the map's own sigma
YAW_SIGMA, HEIGHT_SIGMA = 0.15, 0.1
# Props this many sigma from where the others put them count for less: one of them may be another
# course's
OUTLIER = 2.0
# Yaws known worse than this [rad] do not turn the map
MAX_YAW_SIGMA = 0.6

# [x, y, z, yaw] in odom, and its covariance
Pose = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class CourseMap:
    """``props`` are ``[x, y, z, yaw]``: x, y and yaw in the gate's frame, z in odom. ``sigma`` [m]
    is how far off they may be. ``gate`` is ``[x, y, yaw]`` from where the vehicle is released, x
    being straight towards the gate."""

    props: Mapping[str, np.ndarray]
    sigma: float
    gate: np.ndarray | None = None

    @classmethod
    def load(cls, path: str | Path) -> CourseMap:
        try:
            data = yaml.safe_load(Path(path).read_text())
            if not isinstance(data, dict):
                raise ValueError("not a course map")
            if unknown := set(data) - {"gate", "sigma", "props"}:
                raise ValueError(f"unknown {', '.join(sorted(map(str, unknown)))}")
            sigma = float(data["sigma"])
            if not 0.0 < sigma < math.inf:
                raise ValueError(f"sigma must be positive, not {sigma}")
            gate = data.get("gate")
            return cls(
                props={
                    k: _numbers(k, v, ("x", "y", "z", "yaw"))
                    for k, v in (data["props"] or {}).items()
                },
                sigma=sigma,
                gate=None if gate is None else _numbers("gate", gate, ("x", "y", "yaw")),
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
        props = {name: flow(("x", "y", "z", "yaw"), pose) for name, pose in self.props.items()}
        return {**gate, "sigma": round(float(self.sigma), 3), "props": props}

    def gate_at(self, start: np.ndarray, heading: float) -> Pose:
        """The gate in odom, for a release at ``start`` ``[x, y, yaw]`` with the gate at a bearing
        of ``heading``."""
        towards = start[2] + heading
        xy = start[:2] + rot_z(towards)[:2, :2] @ self.gate[:2]
        away = float(np.hypot(*self.gate[:2]))
        # The vehicle is pointed by hand
        spread = self.sigma**2 + (away * YAW_SIGMA) ** 2
        return (
            np.array([*xy, -0.3, wrap(towards + self.gate[2])]),
            np.diag([spread, spread, HEIGHT_SIGMA**2, 2.0 * YAW_SIGMA**2]),
        )

    def place(self, seen: Mapping[str, Pose]) -> dict[str, Pose]:
        """Every prop of the map in odom, by the turn and shift that best fit those ``seen``, the
        gate among them. Empty while they do not say how the map is turned."""
        names = [name for name in seen if name == "gate" or name in self.props]
        if not names:
            return {}
        there = np.array([np.zeros(4) if n == "gate" else self.props[n] for n in names])
        here = np.array([seen[n][0] for n in names])
        covariances = np.array([seen[n][1] for n in names])
        yaw_known = covariances[:, 3, 3] < MAX_YAW_SIGMA**2

        turn = self._turn(there, here, yaw_known)
        if turn is None:
            return {}
        shift = np.mean(here[:, :2] - there[:, :2] @ rot_z(turn)[:2, :2].T, axis=0)
        # Weighted least squares over the shift and the turn. All else is measured from the gate,
        # which has no error of its own
        own = np.array([0.0 if n == "gate" else self.sigma**2 for n in names])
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
            normal[2, 2] += yaw_weights.sum()
            gradient[2] += yaw_weights @ yaw_off
            step = np.linalg.solve(normal, gradient)
            shift, turn = shift + step[:2], turn + step[2]
        covariance = np.linalg.inv(normal)

        placed = {}
        for name, pose in self.props.items():
            x, y = rot_z(turn)[:2, :2] @ pose[:2]
            jacobian = np.array([[1.0, 0.0, -y], [0.0, 1.0, x], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            spread = jacobian @ covariance @ jacobian.T
            spread += np.diag([self.sigma**2, self.sigma**2, HEIGHT_SIGMA**2, YAW_SIGMA**2])
            placed[name] = (
                np.array([shift[0] + x, shift[1] + y, pose[2], wrap(turn + pose[3])]),
                spread,
            )
        return placed

    @staticmethod
    def _turn(there: np.ndarray, here: np.ndarray, yaw_known: np.ndarray) -> float | None:
        """A first turn of the map: from the yaws, else from the two props farthest apart."""
        if yaw_known.any():
            turns = (here - there)[yaw_known, 3]
            return math.atan2(np.sin(turns).sum(), np.cos(turns).sum())
        apart = there[:, None, :2] - there[:, :2]
        i, j = np.unravel_index(np.argmax((apart**2).sum(axis=2)), apart.shape[:2])
        if np.hypot(*apart[i, j]) < 2.0:
            return None
        (x, y), (u, v) = apart[i, j], (here[i] - here[j])[:2]
        return math.atan2(v, u) - math.atan2(y, x)


def _numbers(name: str, values: Mapping, keys: tuple[str, ...]) -> np.ndarray:
    if missing := [k for k in keys if k not in values]:
        raise ValueError(f"{name} has no {', '.join(missing)}")
    if unknown := set(values) - set(keys):
        raise ValueError(f"{name} has an unknown {', '.join(sorted(map(str, unknown)))}")
    numbers = np.array([float(values[k]) for k in keys])
    if not np.isfinite(numbers).all():
        raise ValueError(f"{name} is not finite")
    return numbers
