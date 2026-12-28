"""The game: the roles, the props' geometry and the points, from games/<name>.yaml."""

import fnmatch
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory

DEFAULT_GAME = "robosub_2026"
Point = tuple[float, float, float]


@dataclass(frozen=True)
class Role:
    name: str
    images: tuple[str, str]
    bin: str
    openings: dict[str, str]
    objects: tuple[str, str]
    basket: str

    @property
    def art(self) -> frozenset[str]:
        return frozenset(
            (*self.images, self.bin, *self.openings.values(), *self.objects, self.basket)
        )


@dataclass(frozen=True)
class Crate:
    art: str
    at: tuple[float, float]
    picture: float  # [m]
    rim: float  # [m]
    up: float  # [rad], the picture's way up, from the prop's x


@dataclass(frozen=True)
class Picture:
    at: tuple[float, float]  # y, z of the art's middle from the sheet's
    size: tuple[float, float]  # width, height


@dataclass(frozen=True)
class Opening:
    role: str
    size: str
    at: tuple[float, float]  # y, z from the sheet's middle
    diameter: float
    ring: float


@dataclass(frozen=True)
class Game:
    name: str
    roles: dict[str, Role]
    props: dict[str, Any]
    obstacles: dict[str, tuple[tuple[float, ...], ...]]  # by prop: left, radius[, top] [m]
    # On the square it is printed on: right, up, width, height, in sides
    art: dict[str, dict[str, tuple[float, float, float, float]]]
    points: dict[str, float]
    limits: dict[str, float]
    pool_depth: float
    pinger: dict[str, Any]

    @cached_property
    def role_of(self) -> dict[str, str]:
        return {art: role.name for role in self.roles.values() for art in role.art}

    @cached_property
    def gate_keypoints(self) -> dict[str, Point]:
        keypoints = self.props["gate"]["keypoints"]
        return {k: (float(x), float(y), float(z)) for k, (x, y, z) in keypoints.items()}

    @cached_property
    def crates(self) -> tuple[Crate, ...]:
        return tuple(Crate(**{**c, "at": tuple(c["at"])}) for c in self.props["bins"]["crates"])

    @property
    def layouts(self) -> tuple[str, ...]:
        return tuple(self.props["torpedo_board"]["layouts"])

    def pictures(self, layout: str) -> dict[str, Picture]:
        return {
            art: Picture((y, z), (width, height))
            for art, (y, z, width, height) in self._layout(layout)["pictures"].items()
        }

    def openings(self, layout: str) -> tuple[Opening, ...]:
        board = self.props["torpedo_board"]
        at = self._layout(layout)["openings"]
        return tuple(
            Opening(role.name, size, tuple(at[art]), board["diameters"][size], board["rings"][size])
            for role in self.roles.values()
            for size, art in role.openings.items()
        )

    @cached_property
    def sizes(self) -> dict[str, float]:
        """As mission trees have them: @gate_lane and so on [m]."""
        slalom, baskets = self.props["slalom"], self.props["table"]["baskets"]
        sizes = {
            "gate_lane": self.gate_keypoints["upper_left"][1] / 2,
            "slalom_half_gap": slalom["spacing"] / 2,
        }
        for i, (x, y) in enumerate(slalom["rows"][1:], start=2):
            sizes |= {f"slalom_{i}_x": x, f"slalom_{i}_y": y}
        for size in ("large", "small"):
            upper = [
                max((o.at for o in self.openings(layout) if o.size == size), key=lambda at: at[1])
                for layout in self.layouts
            ]
            y, z = np.mean(upper, axis=0)
            sizes |= {f"hole_{size}_y": y, f"hole_{size}_z": z}
        length, width = baskets["size"]
        sizes |= {
            "basket_x": baskets["x"],
            "basket_edge": baskets["x"] - length / 2,
            "basket_half_width": width / 2,
            "octagon_radius": self.props["octagon"]["radius"],
        }
        return {name: round(float(size), 4) for name, size in sizes.items()}

    def _layout(self, layout: str) -> dict:
        return self.props["torpedo_board"]["layouts"][layout]

    def prop_names(self) -> tuple[str, ...]:
        rows = len(self.props["slalom"]["rows"])
        names = ["gate", "path_1", "path_2", *(f"slalom_{i + 1}" for i in range(rows))]
        for role in self.roles:
            names += [f"bin_{role}_1", f"bin_{role}_2"]
            names += [f"opening_{role}_{size}" for size in ("large", "small")]
            names += [f"image_{role}_1", f"image_{role}_2", f"basket_{role}"]
            names += [f"object_{role}_1", f"object_{role}_2"]
        return (*names, "torpedo_board", "octagon", "table")

    @classmethod
    def from_file(cls, path: Path) -> Game:
        try:
            data = yaml.safe_load(Path(path).read_text())
            game = cls(
                name=data["name"],
                roles={
                    name: Role(
                        name=name,
                        images=tuple(role["images"]),
                        bin=role["bin"],
                        openings=dict(role["openings"]),
                        objects=tuple(role["objects"]),
                        basket=role["basket"],
                    )
                    for name, role in data["roles"].items()
                },
                props=data["props"],
                obstacles={
                    prop: tuple(tuple(map(float, place)) for place in places)
                    for prop, places in data["obstacles"].items()
                },
                art={
                    where: {
                        k: (float(x), float(y), float(width), float(height))
                        for k, (x, y, width, height) in pictures.items()
                    }
                    for where, pictures in data["art"].items()
                },
                points={k: float(v) for k, v in data["points"].items()},
                limits={k: float(v) for k, v in data["limits"].items()},
                pool_depth=float(data["pool"]["depth"]),
                pinger=data["pinger"],
            )
            game._check()
        except KeyError as e:
            raise ValueError(f"{path}: missing key {e}") from e
        except (TypeError, ValueError, yaml.YAMLError) as e:
            raise ValueError(f"{path}: {e}") from e
        return game

    def _check(self) -> None:
        art = [a for role in self.roles.values() for a in role.art]
        if len(set(art)) != len(art):
            raise ValueError("art shared by two roles")
        for layout in self.layouts:
            wanted = {a for role in self.roles.values() for a in role.openings.values()}
            for kind in ("pictures", "openings"):
                if set(self._layout(layout)[kind]) != wanted:
                    raise ValueError(f"torpedo board {layout}'s {kind} must be {sorted(wanted)}")
        for where, pictures in self.art.items():
            if unknown := sorted(set(pictures) - set(art)):
                raise ValueError(f"no role has the {where}'s {', '.join(unknown)}")
        for crate in self.crates:
            if crate.art not in {role.bin for role in self.roles.values()}:
                raise ValueError(f"no role's bin shows {crate.art}")
        baskets = {role.basket for role in self.roles.values()}
        if set(self.props["table"]["basket_order"]) != baskets:
            raise ValueError(f"basket_order must be {sorted(baskets)}")
        for prop in self.obstacles:
            if not fnmatch.filter(self.prop_names(), prop):
                raise ValueError(f"an obstacle for {prop}, but there is no such prop")
        if any(len(place) not in (2, 3) for places in self.obstacles.values() for place in places):
            raise ValueError("an obstacle is [left, radius] or [left, radius, top]")
        for key in ("keypoints", "half_width", "divider", "height"):
            if key not in self.props["gate"]:
                raise ValueError(f"the gate has no {key}")
        for name, size in self.sizes.items():
            if not math.isfinite(size):
                raise ValueError(f"{name}, which missions go by, is {size}")


def load_game(name: str = DEFAULT_GAME) -> Game:
    path = Path(get_package_share_directory("sub_description")) / "games" / f"{name}.yaml"
    if not path.is_file():
        raise ValueError(f"no game {name!r} in sub_description")
    return Game.from_file(path)


# Flat things as four corners: upper left, upper right, lower right, lower left


def hanging(middle: Point, width: float, height: float) -> np.ndarray:
    x, y, z = middle
    w, h = width / 2, height / 2
    return np.array([(x, y + w, z + h), (x, y - w, z + h), (x, y - w, z - h), (x, y + w, z - h)])


def lying(middle: Point, width: float, height: float, up: float = 0.0) -> np.ndarray:
    """`up` is the picture's way up, from x [rad]."""
    x, y, z = middle
    c, s = math.cos(up), math.sin(up)
    a, b = height / 2, width / 2
    corners = ((a, b), (a, -b), (-a, -b), (-a, b))
    return np.array([(x + c * i - s * j, y + s * i + c * j, z) for i, j in corners])


def art_on(square: np.ndarray, art: tuple[float, float, float, float]) -> np.ndarray:
    x, y, width, height = art
    right, up = square[1] - square[0], square[0] - square[3]
    middle = square.mean(axis=0) + x * right + y * up
    w, h = width / 2 * right, height / 2 * up
    return np.array([middle - w + h, middle + w + h, middle + w - h, middle - w - h])
