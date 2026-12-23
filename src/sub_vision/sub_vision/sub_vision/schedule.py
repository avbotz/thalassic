"""Which networks look at a frame. Those that find what the mission needs now (vision/focus) look at
every frame of their camera; the others in turn, and closer looks at what is needed, use the time
that this leaves, or a fifth of all if it leaves none."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sub_description.game import Game
from sub_vision import crops
from sub_vision.detection import View
from sub_vision.models import CAMERAS, Network

Known = Mapping[str, tuple[np.ndarray, np.ndarray]]  # props' positions and covariances
# However busy the needed looks keep the computer, the extra ones may take this share of their time: on
# the vehicle two networks may already fill it between two frames. What stands still is better seen
# from twice as far than a few times more a second
EXTRA = 0.25
# By the first word of its name, what a prop is a part of: that is what to search for
PART_OF = {"opening": "torpedo_board", "image": "octagon", "basket": "table", "object": "table"}


def shown_by(game: Game) -> dict[str, dict[str, frozenset[str]]]:
    """By camera and prop, the labels that show it."""
    roles = game.roles.values()
    images = frozenset(image for role in roles for image in role.images)
    bins = frozenset(role.bin for role in roles)
    board = frozenset(art for role in roles for art in role.openings.values())
    board |= {"torpedo_board", "opening"}
    path, table = frozenset({"path"}), frozenset({"table"})
    by_kind = {
        "front": {
            "gate": images | {"gate"},
            "path": path,
            "slalom": frozenset({"red_pole", "white_pole"}),
            "bin": frozenset({"crate"}),
            "torpedo": board,
            "opening": board,
            "octagon": images | table,
            "image": images,
            "table": table,
        },
        "down": {
            "path": path,
            "bin": bins | {"crate"},
            "octagon": table,
            "table": table,
            "basket": table | {role.basket for role in roles},
            "object": table | {art for role in roles for art in role.objects},
        },
    }
    return {
        camera: {
            name: kinds[name.split("_")[0]]
            for name in game.prop_names()
            if name.split("_")[0] in kinds
        }
        for camera, kinds in by_kind.items()
    }


def matching(pattern: str, names: Sequence[str]) -> list[str]:
    """The names that a pattern of ``vision/focus`` means: a name, or a prefix ending in ``*``."""
    if pattern.endswith("*"):
        return [name for name in names if name.startswith(pattern[:-1])]
    return [name for name in names if name == pattern]


def whole_of(name: str) -> str | None:
    return PART_OF.get(name.split("_")[0])


@dataclass(frozen=True)
class Look:
    """A network's inference on a frame, or on a region of it for a ``target``."""

    network: Network
    region: crops.Region | None = None
    target: str = ""


class Schedule:
    def __init__(self, networks: Sequence[Network], game: Game):
        """Raises ValueError if a network's spans name a prop that the game does not have."""
        self._networks = {c: [n for n in networks if c in n.spec.cameras] for c in CAMERAS}
        self._shown = shown_by(game)
        self._names = game.prop_names()
        self._focus: frozenset[str] = frozenset()  # empty: everything
        self._spans: dict[str, dict[str, float]] = {}
        for network in networks:
            self._spans[network.name] = spans = {}
            for pattern, span in network.spec.spans.items():
                if not (props := matching(pattern, self._names)):
                    raise ValueError(f"{network.spec.file}: no prop is called '{pattern}'")
                spans.update(dict.fromkeys(props, span))
        # Time [s] that looks which are not needed may take
        self._spare = dict.fromkeys(CAMERAS, 0.0)
        self._clock = itertools.count(1)
        self._last: dict[tuple[str, ...], int] = {}

    def focus_on(self, patterns: Sequence[str]) -> list[str]:
        """Sets what is needed; a part needs its whole. Returns the patterns that no prop has."""
        by_pattern = {pattern: matching(pattern, self._names) for pattern in patterns}
        props = {name for names in by_pattern.values() for name in names}
        self._focus = frozenset(props | {whole for p in props if (whole := whole_of(p))})
        return [pattern for pattern, names in by_pattern.items() if not names]

    def labels(self, camera: str) -> frozenset[str]:
        """What means something in a camera's image."""
        return frozenset().union(*self._shown[camera].values())

    def wanted(self, camera: str) -> dict[str, frozenset[str]]:
        """The props to look for in a camera's image, and the labels that show them."""
        shown = self._shown[camera]
        return {p: shown[p] for p in shown if not self._focus or p in self._focus}

    def needed(self, camera: str) -> list[Network]:
        if not self._focus:
            return []
        labels = frozenset().union(*self.wanted(camera).values())
        return [n for n in self._networks[camera] if n.spec.labels & labels]

    def idle(self, seconds: float) -> None:
        """The worker had nothing to do for so long: looks that are not needed may take as long
        again, half of it each camera's, which leaves some rest whatever they cost."""
        for camera in self._networks:
            self._grant(camera, seconds / len(self._networks))

    def _grant(self, camera: str, seconds: float) -> None:
        most = 2.0 * max((n.cost for n in self._networks[camera]), default=0.0)
        self._spare[camera] = min(most, self._spare[camera] + seconds)

    def plan(self, view: View, known: Known) -> list[Look]:
        """The looks at a frame: with every network needed; then, time permitting, with one of the
        others and with one closer. Empty if there is nothing to look for and no time to spare."""
        camera = view.camera
        looks = [Look(network) for network in self.needed(camera)]
        self._grant(camera, EXTRA * sum(look.network.cost for look in looks))
        needless = not any(self.needed(c) for c in CAMERAS)
        others = [Look(n) for n in self._networks[camera] if Look(n) not in looks]
        extras = [("turn", others)]
        cheapest = min((n.cost for n in self._networks[camera]), default=np.inf)
        if self._spare[camera] >= cheapest:
            extras += self._closer(view, known)
        zoomed = False
        for kind, choice in sorted(extras, key=lambda extra: self._last.get((camera, extra[0]), 0)):
            if not choice or (kind != "turn" and zoomed):
                continue
            look = min(choice, key=lambda c: self._last.get(self._key(camera, c), 0))
            free = needless and not looks  # with nothing needed there is always time for one
            if not free and self._spare[camera] < look.network.cost:
                continue
            if not free:
                self._spare[camera] -= look.network.cost
            looks.append(look)
            zoomed |= kind != "turn"
            self._last[(camera, kind)] = self._last[self._key(camera, look)] = next(self._clock)
        return looks

    @staticmethod
    def _key(camera: str, look: Look) -> tuple[str, ...]:
        return camera, look.network.name, look.target

    def _closer(self, view: View, known: Known) -> list[tuple[str, list[Look]]]:
        """Closer looks at the wanted props that are known, and for those that are not."""
        wanted = self.wanted(view.camera)
        close, search = [], []
        for network in self._networks[view.camera]:
            spans = {
                prop: span
                for prop, span in self._spans[network.name].items()
                if prop in wanted
                and wanted[prop] & network.spec.labels
                and (prop in known or not whole_of(prop))
            }
            regions, lost = crops.close_ups(
                view, known, spans, network.spec.zoom, network.input_size
            )
            close += [Look(network, region, prop) for prop, region in regions.items()]
            if lost:
                parts = crops.sweep(view, network.input_size)
                search += [Look(network, region, f"part {i}") for i, region in enumerate(parts)]
        return [("close", close), ("search", search)]
