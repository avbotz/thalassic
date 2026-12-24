"""The numbers of a season that stand outside the game file, held against it. A new handbook goes into
sub_description/games: what fails here then says which other file has the old number, and what the
game file makes of it. (sub_description's tests do the same for the mission's defaults.)"""

import re
from dataclasses import dataclass
from pathlib import Path

import pytest

import sub_sim.randomize_locs
from sub_acoustics.simulate import SECTIONS
from sub_description.game import load_game
from sub_sim.randomize_locs import nominal_truth
from sub_sim.truth import POOL, crates_by_name

SRC = Path(__file__).parents[3]
GAME = load_game()
COURSE = "sub_mission/test/course.hpp"
BAND = tuple(GAME.pinger["frequencies"])
SPACING = GAME.props["slalom"]["spacing"]
RADIUS = GAME.props["octagon"]["radius"]
BASKET = GAME.props["table"]["baskets"]["x"]
BAR = GAME.gate_keypoints["upper_left"][1] + 0.05  # it goes on for so much behind a leg's middle


@dataclass(frozen=True)
class Place:
    file: str
    has: str  # a pattern with a group for each number
    game: tuple[float, ...]  # what they have to be
    what: str


def openings() -> dict[tuple[str, str], tuple[float, ...]]:
    """Where the board's upper and lower ones are, by size: the mean of its layouts, as only the role
    that each is of changes much between those."""
    found: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for layout in GAME.layouts:
        for opening in GAME.openings(layout):
            where = "upper" if opening.at[1] > 0.0 else "lower"
            found.setdefault((where, opening.size), []).append(opening.at)
    return {k: tuple(sum(v) / len(v) for v in zip(*at, strict=True)) for k, at in found.items()}


PLACES = [
    *(
        Place(
            COURSE,
            rf'"{name}", ([-\d.]+), ([-\d.]+), -2.1 \+ ([\d.]+)\)',
            (*crate.at, crate.rim),
            f"the place of {name}",
        )
        for name, crate in crates_by_name(GAME).items()
    ),
    *(
        Place(
            COURSE,
            rf'{where} \+ "_{size}", 0.0, ([-\d.]+), board ([-+] [\d.]+)\)',
            at,
            f"the {where} {size} opening",
        )
        for (where, size), at in openings().items()
    ),
    Place(COURSE, r"([\d.]+) \* std::cos\(angle\), ([\d.]+) \*", (RADIUS, RADIUS), "its pictures"),
    Place(COURSE, r"from_middle < (1[\d.]+)", (RADIUS,), "the octagon's radius"),
    Place(COURSE, r'"basket_\w+", -?([\d.]+)', (BASKET,), "the baskets"),
    Place(COURSE, r"\{-([\d.]+), 0.0, ([\d.]+)\}", (SPACING, SPACING), "the slalom's poles"),
    Place(COURSE, r"fabs\(now\[Y\]\) < ([\d.]+)", (SPACING,), "the slalom's spacing"),
    Place(COURSE, r'"coin flip", "", ([\d.]+)', (GAME.points["coin_flip"],), "the coin's points"),
    Place(COURSE, r'"home", "", ([\d.]+)', (GAME.points["return_home"],), "the points for home"),
    Place(COURSE, r"run_time = ([\d.]+);", (GAME.limits["run_time"],), "how long a run lasts"),
    Place(
        "sub_vision/training/props.py",
        r"rod\(\(0\.0, ([\d.]+), 0\.0\), \(0\.0, -([\d.]+), 0\.0\), rng",
        (BAR, BAR),
        "the gate's bar",
    ),
    Place(
        "sub_acoustics/sub_acoustics/sub_acoustics/ping_detector.py",
        r'"section_frequencies": \[([\d.]+), .*?([\d.]+)\]',
        BAND,
        "the pingers' band",
    ),
    Place(
        "sub_bringup/sub_bringup/run_config.py",
        r"if not ([\de.]+) <= frequency <= ([\de.]+)",
        BAND,
        "the pingers' band",
    ),
]


@pytest.mark.parametrize("place", PLACES, ids=lambda p: f"{Path(p.file).name}, {p.what}")
def test_it_is_the_game_files(place):
    text = (SRC / place.file).read_text()
    found = list(re.finditer(place.has, text))
    assert found, (
        f"{place.file} has {place.what} in other words now, or not at all: look, and say so"
    )
    for match in found:
        numbers = [float(group.replace(" ", "")) for group in match.groups()]
        line = text.count("\n", 0, match.start()) + 1
        assert numbers == pytest.approx(place.game, abs=0.012), (
            f"{place.file}:{line} has {numbers} for {place.what}, the game file {place.game}"
        )


def test_no_tree_has_one():
    """They have them by name, from Game.sizes: @slalom_half_gap."""
    # A 0.4 may be anything, and so may what is next to 0
    sizes = {name: abs(size) for name, size in GAME.sizes.items()}
    telling = {name: size for name, size in sizes.items() if size > 0.05 and len(f"{size:g}") > 4}
    assert {"gate_lane", "slalom_half_gap", "basket_x", "octagon_radius"} < set(telling)
    for tree in sorted((SRC / "sub_mission" / "resources").rglob("*.xml")):
        for i, line in enumerate(
            re.sub(r"<!--.*?-->", _blank, tree.read_text(), flags=re.S).splitlines()
        ):
            for number in map(float, re.findall(r"(?<![\w.])\d\.\d{2,}", line)):
                for name, size in telling.items():
                    assert abs(number - size) > 0.003, f"{tree.name}:{i + 1}: {number} is @{name}"


def _blank(comment: re.Match) -> str:
    return "\n" * comment[0].count("\n")


def test_the_drawn_courses_have_this_seasons_slalom(monkeypatch):
    """woollett.scn.j2's `slalom_sets`."""
    package = Path(__file__).parents[1]
    monkeypatch.setattr(sub_sim.randomize_locs, "get_package_share_directory", lambda _: package)
    first, *others = (row.pose for row in nominal_truth("D1").of("slalom"))
    places = [(0.0, 0.0), *((first.inverse() @ row).xyz[:2] for row in others)]
    assert places == [pytest.approx(row, abs=0.01) for row in GAME.props["slalom"]["rows"]]


def test_the_simulated_pool_and_pingers_are_this_seasons():
    assert POOL[2] == pytest.approx(GAME.pool_depth, abs=0.01)
    assert all(BAND[0] <= frequency <= BAND[1] for frequency, _ in SECTIONS.values())
