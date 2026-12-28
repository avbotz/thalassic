"""Which networks look at a frame: those needed (vision/focus) at each, the rest in turn."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sub_description.game import Game
from sub_vision import crops
from sub_vision.course import kind_of
from sub_vision.detection import CAMERAS, View
from sub_vision.models import Network

Known = Mapping[str, tuple[np.ndarray, np.ndarray]]
EXTRA_SHARE = 0.25
MAX_SPARE_LOOKS = 2.0
# By kind, what to search for instead
PART_OF = {"opening": "torpedo_board", "image": "octagon", "basket": "table", "object": "table"}


def shown_by(game: Game) -> dict[str, dict[str, frozenset[str]]]:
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
            name: labels[kind_of(name)] for name in game.prop_names() if kind_of(name) in labels
        }
        for camera, labels in by_kind.items()
    }


def matching(pattern: str, names: Sequence[str]) -> list[str]:
    """``pattern`` is a name, or a prefix ending in ``*``."""
    if pattern.endswith("*"):
        return [name for name in names if name.startswith(pattern[:-1])]
    return [name for name in names if name == pattern]


def whole_of(name: str) -> str | None:
    return PART_OF.get(kind_of(name))


@dataclass(frozen=True)
class Look:
    network: Network
    region: crops.Region | None = None  # None: the whole frame
    target: str = ""


class Schedule:
    def __init__(self, networks: Sequence[Network], game: Game):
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
        self._spare = dict.fromkeys(CAMERAS, 0.0)  # [s]
        self._turn = itertools.count(1)
        self._last_turn: dict[tuple[str, ...], int] = {}

    def focus_on(self, patterns: Sequence[str]) -> list[str]:
        by_pattern = {pattern: matching(pattern, self._names) for pattern in patterns}
        props = {name for names in by_pattern.values() for name in names}
        self._focus = frozenset(props | {whole for p in props if (whole := whole_of(p))})
        return [pattern for pattern, names in by_pattern.items() if not names]

    def labels(self, camera: str) -> frozenset[str]:
        return frozenset().union(*self._shown[camera].values())

    def wanted(self, camera: str) -> dict[str, frozenset[str]]:
        shown = self._shown[camera]
        return {p: shown[p] for p in shown if not self._focus or p in self._focus}

    def needed(self, camera: str) -> list[Network]:
        if not self._focus:
            return []
        labels = frozenset().union(*self.wanted(camera).values())
        return [n for n in self._networks[camera] if n.spec.labels & labels]

    def idle(self, seconds: float) -> None:
        """After ``seconds`` of rest, looks not needed may take as long, half of it per camera."""
        for camera in self._networks:
            self._grant(camera, seconds / len(self._networks))

    def _grant(self, camera: str, seconds: float) -> None:
        most = MAX_SPARE_LOOKS * max((n.cost for n in self._networks[camera]), default=0.0)
        self._spare[camera] = min(most, self._spare[camera] + seconds)

    def _spend(self, camera: str, seconds: float) -> bool:
        if self._spare[camera] < seconds:
            return False
        self._spare[camera] -= seconds
        return True

    def plan(self, view: View, known: Known) -> list[Look]:
        """With every network needed; then, time permitting, one other and one closer."""
        camera = view.camera
        looks = [Look(network) for network in self.needed(camera)]
        self._grant(camera, EXTRA_SHARE * sum(look.network.cost for look in looks))
        is_nothing_needed = not any(self.needed(c) for c in CAMERAS)
        others = [Look(n) for n in self._networks[camera] if Look(n) not in looks]
        cheapest = min((n.cost for n in self._networks[camera]), default=np.inf)
        choices = {"turn": others}
        if self._spare[camera] >= cheapest:
            choices |= self._closer(view, known)
        has_closer = False
        for kind in sorted(choices, key=lambda kind: self._last_turn.get((camera, kind), 0)):
            is_closer = kind != "turn"
            if not choices[kind] or (is_closer and has_closer):
                continue
            look = min(choices[kind], key=lambda c: self._last_turn.get(self._key(camera, c), 0))
            is_free = is_nothing_needed and not looks
            if not is_free and not self._spend(camera, look.network.cost):
                continue
            looks.append(look)
            has_closer |= is_closer
            turn = next(self._turn)
            self._last_turn[camera, kind] = self._last_turn[self._key(camera, look)] = turn
        return looks

    @staticmethod
    def _key(camera: str, look: Look) -> tuple[str, ...]:
        return camera, look.network.name, look.target

    def _closer(self, view: View, known: Known) -> dict[str, list[Look]]:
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
            regions, is_any_lost = crops.close_ups(
                view, known, spans, network.spec.zoom, network.input_size
            )
            close += [Look(network, region, prop) for prop, region in regions.items()]
            if is_any_lost:
                parts = crops.sweep(view, network.input_size)
                search += [Look(network, region, f"part {i}") for i, region in enumerate(parts)]
        return {"close": close, "search": search}
