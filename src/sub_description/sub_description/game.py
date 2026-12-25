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
    openings: dict[str, str]  # by size: the art beside it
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
    picture: float  # height of the picture in its bottom
    rim: float  # height of its rim
    up: float  # the way up the picture is, from the prop's x [rad]


@dataclass(frozen=True)
class Picture:
    """On the torpedo board: the art's middle, y, z from the sheet's, and its width and height."""

    at: tuple[float, float]
    size: tuple[float, float]


@dataclass(frozen=True)
class Opening:
    """On the torpedo board, `at` y, z from the sheet's middle."""

    role: str
    size: str  # large or small
    at: tuple[float, float]
    diameter: float
    ring: float  # outside diameter of the ring printed around it


@dataclass(frozen=True)
class Game:
    name: str
    roles: dict[str, Role]
    props: dict[str, Any]
    # What a mission goes around, by prop (slalom_*: each of them): how far to the left of its origin, its radius and, if there
    # is a way over it, its top above the origin [m]
    obstacles: dict[str, tuple[tuple[float, ...], ...]]
    # Where each picture's art is on its square, by where the picture is: right, up, width, height, in sides
    art: dict[str, dict[str, tuple[float, float, float, float]]]
    points: dict[str, float]
    limits: dict[str, float]
    pool_depth: float
    pinger: dict[str, Any]

    @cached_property
    def role_of(self) -> dict[str, str]:
        """The role each piece of art belongs to."""
        return {art: role.name for role in self.roles.values() for art in role.art}

    @cached_property
    def gate_keypoints(self) -> dict[str, Point]:
        return {k: tuple(map(float, v)) for k, v in self.props["gate"]["keypoints"].items()}

    @cached_property
    def crates(self) -> tuple[Crate, ...]:
        return tuple(Crate(**{**c, "at": tuple(c["at"])}) for c in self.props["bins"]["crates"])

    @property
    def layouts(self) -> tuple[str, ...]:
        """The torpedo board's printed versions."""
        return tuple(self.props["torpedo_board"]["layouts"])

    def pictures(self, layout: str) -> dict[str, Picture]:
        """The torpedo board's pictures."""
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
        """The measures that missions go by [m], which their trees have as @gate_lane and so on."""
        slalom, baskets = self.props["slalom"], self.props["table"]["baskets"]
        sizes = {
            # From the gate's middle to a lane's
            "gate_lane": self.gate_keypoints["upper_left"][1] / 2,
            # From a red pole to the middle of the gap beside it
            "slalom_half_gap": slalom["spacing"] / 2,
        }
        # A row's red pole from the first one's, in the direction of travel
        for i, (x, y) in enumerate(slalom["rows"][1:], start=2):
            sizes |= {f"slalom_{i}_x": x, f"slalom_{i}_y": y}
        # The upper opening of each size, left of the board's middle and above it: its place hardly
        # depends on the layout
        for size in ("large", "small"):
            upper = [
                max((o.at for o in self.openings(layout) if o.size == size), key=lambda at: at[1])
                for layout in self.layouts
            ]
            for axis, places in zip("yz", zip(*upper, strict=True), strict=True):
                sizes[f"hole_{size}_{axis}"] = sum(places) / len(places)
        length, width = baskets["size"]
        sizes |= {
            # A basket's middle and its inner edge along the table, from its middle; and across it
            "basket_x": baskets["x"],
            "basket_edge": baskets["x"] - length / 2,
            "basket_half_width": width / 2,
            "octagon_radius": self.props["octagon"]["radius"],
        }
        return {name: round(float(size), 4) for name, size in sizes.items()}

    def _layout(self, layout: str) -> dict:
        return self.props["torpedo_board"]["layouts"][layout]

    def prop_names(self) -> tuple[str, ...]:
        """Every prop a mission may move to, but the pinger (sub_acoustics' own)."""
        rows = len(self.props["slalom"]["rows"])
        names = ["gate", "path_1", "path_2", *(f"slalom_{i + 1}" for i in range(rows))]
        for role in self.roles:
            names += [f"bin_{role}_1", f"bin_{role}_2"]
            names += [f"opening_{role}_{size}" for size in ("large", "small")]
            names += [f"image_{role}_1", f"image_{role}_2", f"basket_{role}"]
            names += [f"object_{role}_1", f"object_{role}_2"]
        return (*names, "torpedo_board", "octagon", "table")

    @classmethod
    def from_file(cls, path: Path) -> "Game":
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
                    where: {k: tuple(map(float, v)) for k, v in pictures.items()}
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
        """A name used twice or not at all would otherwise only show in the water."""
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


# Flat things, as four corners: upper left, upper right, lower right, lower left of what is on them


def hanging(middle: Point, width: float, height: float) -> np.ndarray:
    """Across x, seen looking along it."""
    x, y, z = middle
    w, h = width / 2, height / 2
    return np.array([(x, y + w, z + h), (x, y - w, z + h), (x, y - w, z - h), (x, y + w, z - h)])


def lying(middle: Point, width: float, height: float, up: float = 0.0) -> np.ndarray:
    """Face up, the way up of the picture being `up` from x [rad]."""
    x, y, z = middle
    c, s = math.cos(up), math.sin(up)
    a, b = height / 2, width / 2  # up and to the left
    corners = ((a, b), (a, -b), (-a, -b), (-a, b))
    return np.array([(x + c * i - s * j, y + s * i + c * j, z) for i, j in corners])


def art_on(square: np.ndarray, art: tuple[float, float, float, float]) -> np.ndarray:
    """The art on the square it is printed on (Game.art)."""
    x, y, width, height = art
    right, up = square[1] - square[0], square[0] - square[3]
    middle = square.mean(axis=0) + x * right + y * up
    w, h = width / 2 * right, height / 2 * up
    return np.array([middle - w + h, middle + w + h, middle + w - h, middle - w - h])
