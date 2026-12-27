"""What a vehicle can do in a run, how a Pilot does it, and what the handbook gives for it."""

from collections.abc import Callable
from dataclasses import dataclass, field

from pilot import AFLOAT, GAME, TURN_RATE, Pilot

from sub_description.vehicle import Transform
from sub_sim.truth import at

P = GAME.points
Flight = Callable[[Pilot], object]


@dataclass(frozen=True)
class Deed:
    what: str
    fly: Flight
    earns: dict[str, float] = field(default_factory=dict)  # by the task and what for
    says: str = ""  # how the log explains it, as a regular expression


def gate(y: float, z=-1.0) -> Flight:
    return lambda p: p.through("gate", y, z)


def row(i: int, y: float, z=0.0, **how) -> Flight:
    """`y` is to the side of the red pole that the lane through the gate was on."""
    return lambda p: p.through(f"slalom_{i}", y * p.side, z, **how)


def marker(i=1, own=True, x=0.0, y=0.0, **how) -> Flight:
    return lambda p: p.drop(f"bin_{p.role if own else p.other}_{i}", x, y, **how)


def shot(size="large", own=True, y=0.0, z=0.0, **how) -> Flight:
    """`y` to the left of the opening's middle and `z` above it."""

    def fly(p: Pilot) -> None:
        left, up = p.opening(p.role if own else p.other, size)
        p.fire(left + y, up + z, **how)

    return fly


def style(away=2.0, **turns: float) -> Flight:
    return lambda p: [p.near_gate(away), p.spin(**turns)]


def picture(own: bool, i: int) -> Flight:
    return lambda p: p.look_at(GAME.roles[p.role if own else p.other].images[i])


def over_the_poles(p: Pilot) -> None:
    """The hull's top, 38 cm above base_link, stays under the surface."""
    p.through("slalom_2", 0.7 * p.side, -0.385 - p.props["slalom_2"].xyz[2])


def shaken_on_a_pole(p: Pilot) -> None:
    middle = p.props["slalom_1"]
    p.jump(middle @ at(-1.0, 1.0))
    for _ in range(3):
        p.go(middle @ at(0.2, 1.0), middle @ at(-0.2, 1.0))
    p.go(middle @ at(-1.0, 1.0))


def turn_back_and_forth(p: Pilot) -> None:
    p.near_gate()
    for _ in range(3):
        p.go(p.pose @ at(0.0, 0.0, yaw=1.6))
        p.go(p.pose @ at(0.0, 0.0, yaw=-1.6))


def turn_and_roll(p: Pilot) -> None:
    p.near_gate()
    p.spin(yaw=360)
    p.spin(roll=540)


def turn_while_tilted(p: Pilot) -> None:
    """About its own axes such a vehicle rolls and pitches as well."""
    p.near_gate()
    start, tilt = p.pose, Transform.from_xyz_rpy((0, 0, 0), (-0.2, 0.17, 0.0))
    p.jump(start @ tilt)
    for step in range(1, round(6.5 / TURN_RATE / p.dt)):
        p.tick(start @ at(0.0, 0.0, yaw=TURN_RATE * p.dt * step) @ tilt)


def turn_afloat(p: Pilot) -> None:
    """In the octagon, past every picture."""
    octagon = p.props["octagon"]
    p.jump(octagon @ at(0.0, 0.0, -1.0, 0.8))
    p.go(octagon @ at(0.0, 0.0, AFLOAT, 0.8))
    for _ in range(round(8.0 / p.dt)):
        p.tick(p.pose @ at(0.0, 0.0, yaw=0.8 * p.dt))
    p.go(p.pose @ at(0.0, 0.0, -0.75))


CONTROLLED = P["gate"] + P["maintain_control"]
ROW, WRONG_ROW, DEPTH = P["slalom_correct"], P["slalom_any"], P["slalom_depth"]
YAW, ROLL = P["style_yaw"], P["style_roll_pitch"]
IN_A_CRATE = {"bins marker": P["bin_any"]}
ONCE = P["bin_correct"] - P["bin_any"]  # more, for the first in each of the role's crates
RIGHT_CRATE = {"bins crate 1": ONCE}
THROUGH = {"torpedoes torpedo": P["torpedo_any"]}
FAR = {**THROUGH, "torpedoes distance": P["torpedo_far"]}
FARTHER = {**THROUGH, "torpedoes distance": P["torpedo_farther"]}
TOUCHED = {"torpedoes torpedo": P["torpedo_any"] / 2}  # the judges gave half in 2026
AFLOAT_INSIDE = {"octagon surface": P["octagon_surface"]}
PARTLY_INSIDE = {"octagon surface": P["octagon_surface"] / 2}  # half in 2026, too
OWN_PICTURE = {**AFLOAT_INSIDE, "octagon image": P["octagon_image_role"]}
ANY_PICTURE = {**AFLOAT_INSIDE, "octagon image": P["octagon_image_any"]}


def between(i: int, points: float) -> dict[str, float]:
    """A row crossed between the ends of its poles."""
    return {f"slalom row {i}": points, f"slalom depth {i}": DEPTH}


THE_GATE = Deed("the gate", Pilot.pass_gate, {"gate passed": CONTROLLED})
OUR_ROW = Deed("a row on the lane's side", row(1, 0.7), between(1, ROW), "70 cm (left|right) of")
SURFACING = Deed("surfacing between pictures", lambda p: p.surface(45, 0.1, -0.1), AFLOAT_INSIDE)
OUR_CRATE = Deed("a marker in crate 1", marker(1, x=0.1, y=-0.1), RIGHT_CRATE | IN_A_CRATE, "14 cm")
WRONG_CRATE = Deed("a marker in the other role's", marker(own=False), IN_A_CRATE, "the wrong one")
LARGE = Deed(
    "a torpedo through the large opening",
    shot("large", y=0.02, z=-0.02),
    FARTHER,
    r"from 0.50 m, aimed 2 cm left and 2 cm below the middle of opening_\w+_large",
)
SMALL = Deed("a torpedo through the small one, from nearer", shot("small", nose=0.35), FAR)

MARKERS = [
    OUR_CRATE,
    WRONG_CRATE,
    Deed("a marker in crate 2", marker(2), {"bins crate 2": ONCE} | IN_A_CRATE),
    Deed("a marker beside a crate", marker(y=-0.3), says=r"rest 13 cm beside bin_\w+_1"),
    Deed("a marker on the rim", marker(on=0.04), says=r"rest on top of bin_\w+_1"),
]
TORPEDOES = [
    LARGE,
    SMALL,
    Deed("a torpedo through the other role's, close by", shot(own=False, nose=0.1), THROUGH),
    Deed("a torpedo that bounces off", shot(y=0.07, z=0.03), TOUCHED, "7 cm left and 3 cm above"),
    Deed("a torpedo that sticks to the sheet", shot(y=0.07, sticks=True), TOUCHED, "only touched"),
    Deed("a torpedo stuck in an opening", shot(reach=0.6), TOUCHED, "only touched"),
    Deed("a torpedo past the board", lambda p: p.fire(0.5, 0.0), says="missed the board, 3. cm"),
    Deed("a torpedo that stops short", shot(reach=0.3), says=r"stopped 0.2\d m short of the board"),
]
# These can be done any number of times
DEEDS = [
    OUR_ROW,
    Deed("a row over its poles", over_the_poles, {"slalom row 2": ROW}),
    Deed("a row on the wrong side", row(3, -0.7), between(3, WRONG_ROW), "the wrong side"),
    # What is left and right turns with the vehicle
    Deed("a row the other way", row(3, -0.7, back=True), between(3, ROW)),
    Deed("a row beside its poles", row(1, 1.8), says="went 28 cm OUTSIDE of slalom row 1's poles"),
    Deed("a row that holds the vehicle for a while", shaken_on_a_pole),
    Deed("one turn of yaw", style(yaw=360), {"gate style": 4 * YAW}),
    Deed("three turns of yaw", style(yaw=-1080), {"gate style": 8 * YAW}),
    Deed("a roll", style(roll=360), {"gate style": 4 * ROLL}),
    Deed("a somersault", style(pitch=-360), {"gate style": 4 * ROLL}),
    Deed("a turn, a roll and a half", turn_and_roll, {"gate style": 6 * ROLL + 2 * YAW}),
    Deed("turns back to where it was", turn_back_and_forth, {"gate style": YAW}),
    Deed("a turn of yaw while tilted", turn_while_tilted, {"gate style": 4 * YAW}),
    Deed("a roll far from the gate", style(3.2, roll=360)),
    SURFACING,
    Deed("surfacing in front of one of the role's pictures", picture(True, 0), OWN_PICTURE),
    Deed("surfacing in front of the other role's", picture(False, 1), ANY_PICTURE),
    Deed("turning past the pictures", turn_afloat, AFLOAT_INSIDE),
    Deed("surfacing partly outside", lambda p: p.surface(25, 1.2), PARTLY_INSIDE, "partly outside"),
    Deed("surfacing for a moment", lambda p: p.surface(0, seconds=0.4)),
    Deed("the way home", Pilot.go_home, {"home back": P["return_home"]}),
]
# Counts for each of the two
EACH = ("bins marker", "torpedoes torpedo", "torpedoes distance")


def worth(deeds: list[Deed]) -> dict[str, float]:
    """By task: of what is done again the best counts."""
    best: dict[tuple, float] = {}
    for n, deed in enumerate(deeds):
        for what, points in deed.earns.items():
            key = what, n if what in EACH else None
            best[key] = max(points, best.get(key, 0.0))
    if [deed for deed in deeds if deed in TORPEDOES] == [LARGE, SMALL]:
        best["torpedoes sequence", None] = P["torpedo_sequence"] - 2 * P["torpedo_any"]
    total: dict[str, float] = {}
    for (what, _), points in best.items():
        task = what.split()[0]
        total[task] = total.get(task, 0.0) + points
    return total
