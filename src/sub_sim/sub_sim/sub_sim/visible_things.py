"""What there is to find on each kind of prop: its outline, its keypoints and the side that shows
it. No ROS here."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sub_description.game import Game, art_on, hanging, lying
from sub_sim.truth import (
    BOARD_HEIGHT,
    GATE_ROLES,
    Placed,
    basket_poses,
    board_layout,
    crates_by_name,
    object_height,
    octagon_pictures,
)
from sub_vision.detection import CORNERS, KEYPOINTS

FLAT_LIMIT = math.cos(math.radians(70.0))  # the most oblique view a flat thing is found in
PATH_LIMIT = math.cos(math.radians(80.0))


@dataclass(frozen=True)
class Window:
    """An opening above what lies in a crate or a basket: its middle, half its sides, its height."""

    middle: tuple[float, float]
    half: tuple[float, float]
    height: float


@dataclass(frozen=True)
class Thing:
    """Something a network finds, in the frame of the prop it is on (x ahead, y left, z up)."""

    name: str  # its own among the prop's, for its random numbers
    label: str
    outline: np.ndarray  # (N, 3) points its box goes around
    keypoints: np.ndarray | None = None  # (K, 3) in KEYPOINTS[label]'s order
    normal: tuple[float, float, float] | None = None  # out of the side that shows it
    limit: float = FLAT_LIMIT  # cosine of the most oblique view
    window: Window | None = None
    mistake: bool = False  # it is not one, and only a perfect network knows


def picture_outline(corners: np.ndarray) -> np.ndarray:
    """The outline of a picture that reaches the sides of this rectangle: without its corners, as a
    network's box of a turned drop is much smaller than that of the rectangle around the drop."""
    along = np.roll(corners, -1, axis=0) - corners
    return np.concatenate([corners + CUT * along, corners + (1.0 - CUT) * along])


FRONT, BEHIND, ABOVE = (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
# How much of a side a picture does not reach at each end: the boxes are then those that training
# takes from the pictures themselves (pose/props.py in remora, whose tests compare the two), to 15 %
CUT = 0.35
# The width and height of the art as a share of the object's side, and the baskets' sheets [m], as in the
# textures
OBJECT_ART = {
    "nut_bolt": (0.62, 0.62),
    "plug": (0.33, 0.72),
    "pill": (0.62, 0.62),
    "bandage": (0.72, 0.72),
}
SHEET, SHEET_ART = (0.26, 0.178), (0.15, 0.15)


def _on_gate(prop: Placed, game: Game) -> list[Thing]:
    points, names = game.gate_keypoints, KEYPOINTS["gate"]
    corners = np.array([points[name] for name in names])
    # From behind left is right, a network names what it sees, and the panels are blank
    mirror = {"left": "right", "right": "left"}
    seen = ["_".join(mirror.get(word, word) for word in name.split("_")) for name in names]
    behind = np.array([points[name] for name in seen])
    things = [
        Thing("gate", "gate", corners[:4], corners, FRONT),
        Thing("gate behind", "gate", corners[:4], behind, BEHIND),
    ]
    for side, role in zip(("left", "right"), GATE_ROLES[prop.args["visual"]], strict=True):
        panel = np.array([points[f"{side}_panel_{corner}"] for corner in CORNERS])
        for art in game.roles[role].images:
            things.append(
                Thing(art, art, picture_outline(art_on(panel, game.art["gate"][art])), panel, FRONT)
            )
    # Red and upright: ffc_rs_26 and slalom_redpoles_osu both take these for a slalom's poles
    divider = ((0.0, 0.0, 0.0), (0.0, 0.0, -game.props["gate"]["divider"]))
    legs = [(points[f"upper_{side}"], points[f"lower_{side}"]) for side in ("left", "right")]
    for name, ends in zip(("divider", "left leg", "right leg"), (divider, *legs), strict=True):
        outline = _pole(np.array(ends), game.props["slalom"]["pole_diameter"] / 2)
        things.append(Thing(name, "red_pole", outline, np.array(ends), mistake=True))
    return things


def _on_path(prop: Placed, game: Game) -> list[Thing]:
    path = game.props["path"]
    corners = lying((0.0, 0.0, path["height"]), path["width"], path["length"])
    return [Thing("path", "path", corners, corners, ABOVE, PATH_LIMIT)]


def _on_slalom(prop: Placed, game: Game) -> list[Thing]:
    slalom, things = game.props["slalom"], []
    half = slalom["pole_height"] / 2
    for label, side in (("white_pole", 1), ("red_pole", 0), ("white_pole", -1)):
        ends = np.array([(0.0, side * slalom["spacing"], z) for z in (half, -half)])
        outline = _pole(ends, slalom["pole_diameter"] / 2)
        things.append(Thing(f"{label} {side}", label, outline, ends))
    return things


def _pole(ends: np.ndarray, radius: float) -> np.ndarray:
    turns = np.arange(8) * math.tau / 8
    ring = np.stack([radius * np.cos(turns), radius * np.sin(turns), 0.0 * turns], axis=1)
    return np.concatenate([ring + end for end in ends])


def _on_bins(prop: Placed, game: Game) -> list[Thing]:
    bins, things = game.props["bins"], []
    side = bins["opening"]
    for name, crate in crates_by_name(game).items():
        rim = lying((*crate.at, crate.rim), side, side)
        sheet = lying((*crate.at, crate.picture), bins["image"], bins["image"], crate.up)
        art = picture_outline(art_on(sheet, game.art["bins"][crate.art]))
        window = Window(crate.at, (side / 2, side / 2), crate.rim)
        things.append(Thing(f"{name} rim", "crate", rim, rim, ABOVE))
        things.append(Thing(name, crate.art, art, sheet, ABOVE, window=window))
    return things


def _on_board(prop: Placed, game: Game) -> list[Thing]:
    size, layout = game.props["torpedo_board"]["size"], board_layout(prop)
    sheet = hanging((0.0, 0.0, BOARD_HEIGHT), size, size)
    things = [Thing("board", "torpedo_board", sheet, sheet, FRONT)]
    turns = np.arange(16) * math.tau / 16
    ring = np.stack([0.0 * turns, np.cos(turns), np.sin(turns)], axis=1)
    for opening in game.openings(layout):
        middle = (0.0, opening.at[0], opening.at[1] + BOARD_HEIGHT)
        outline = opening.ring / 2 * ring + middle
        things.append(Thing(f"{opening.role} {opening.size}", "opening", outline, normal=FRONT))
    for art, picture in game.pictures(layout).items():
        middle = (0.0, picture.at[0], picture.at[1] + BOARD_HEIGHT)
        things.append(
            Thing(art, art, picture_outline(hanging(middle, *picture.size)), normal=FRONT)
        )
    return things


def _on_octagon(prop: Placed, game: Game) -> list[Thing]:
    size, things = game.props["octagon"]["picture"]["size"], []
    for art, pose in octagon_pictures(game).items():
        square = transform_points(pose.M, hanging((0.0, 0.0, 0.0), size, size))
        outline = picture_outline(art_on(square, game.art["octagon"][art]))
        things.append(Thing(art, art, outline, square, pose.rotate(FRONT)))
    return things


def _on_table(prop: Placed, game: Game) -> list[Thing]:
    table = game.props["table"]
    top = lying((0.0, 0.0, table["height"]), table["size"], table["size"])
    things = [Thing("table", "table", top, top, ABOVE)]
    baskets = table["baskets"]
    half = (baskets["size"][0] / 2, baskets["size"][1] / 2)
    for art, pose in basket_poses(game).items():
        x, y, rim = pose.xyz
        rim += table["height"]
        floor = (x, y, rim - baskets["depth"])
        window = Window((x, y), half, rim)
        outline, sheet = picture_outline(lying(floor, *SHEET_ART)), lying(floor, *SHEET)
        things.append(Thing(art, art, outline, sheet, ABOVE, window=window))
    return things


def _object(art: str, game: Game) -> Thing:
    """The picture on an object's top, in the frame of its middle."""
    table = game.props["table"]
    shape = table["object_shapes"][art]
    size = table["objects"][shape]
    side = size.get("diameter") or size["side"]
    top = (0.0, 0.0, object_height(game, art) / 2)
    width, height = OBJECT_ART[art]
    printed = picture_outline(lying(top, width * side, height * side))
    return Thing(art, art, printed, lying(top, side, side), ABOVE)


ON = {
    "gate": _on_gate,
    "path": _on_path,
    "slalom": _on_slalom,
    "bin": _on_bins,
    "torpedo": _on_board,
    "octagon": _on_octagon,
    "table": _on_table,
    "object": lambda prop, game: [_object(prop.name, game)],
}


def transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ pose[:3, :3].T + pose[:3, 3]
