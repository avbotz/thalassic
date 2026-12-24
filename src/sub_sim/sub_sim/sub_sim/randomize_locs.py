import math
import os
import random
import tempfile
from collections.abc import Callable
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from jinja2 import StrictUndefined, Template

from sub_description.game import DEFAULT_GAME
from sub_sim.truth import EXACT, PINGER_TASKS, Errors, Placed, Truth

PINGERS = ("off", *PINGER_TASKS, "random")


def vary_limited(rng, low, high, base, vary_factor):
    effective_low = base - (base - low) * vary_factor
    effective_high = base + (high - base) * vary_factor

    # weigh the triangular distribution towards the base value
    return rng.triangular(effective_low, effective_high, base)


def moved(at: dict, ahead: float, left: float) -> dict[str, float]:
    """A point ahead and to the left of `at` (x, y, yaw), in the simulator's world."""
    c, s = math.cos(at["yaw"]), math.sin(at["yaw"])
    x, y = at["x"] + c * ahead + s * left, at["y"] + s * ahead - c * left
    return {"x": x, "y": y, "yaw": at["yaw"]}


def from_start(dock: dict, layout: dict) -> dict:
    """A layout measured from the start as one of the template's areas, for a start at this dock.
    The paths were not measured: the first is 1.8 m from the gate on the way to the slalom, the
    second 1 m past the slalom, pointing at the bins."""
    start = {**dock, "yaw": dock["yaw"] - math.pi / 2}  # base_link_ned's y points back

    def place(ahead: float, left: float, degrees: float) -> dict[str, float]:
        return moved(start, ahead, left) | {"yaw": start["yaw"] - math.radians(degrees)}

    def towards(here: dict, there: dict) -> dict[str, float]:
        return here | {"yaw": math.atan2(there["y"] - here["y"], there["x"] - here["x"])}

    area = {kind: place(*layout[kind]) for kind in ("gate", "slalom", "bin", "torpedo", "octagon")}
    past = moved(moved(area["slalom"], *layout["rows"][-1]), 1.0, 0.0)
    area["paths"] = [
        moved(towards(area["gate"], area["slalom"]), 1.8, 0.0),
        towards(past, area["bin"]),
    ]
    area["slalom"]["sets"] = [[0.0, 0.0], *layout["rows"]]
    area["octagon"]["table_yaw"] = place(0.0, 0.0, layout["table_yaw"])["yaw"]
    return area


def _render(
    template: Path,
    course: str,
    start_turn: float,
    render_robot: Callable[..., str],
    errors: Errors,
    **variables,
) -> tuple[str, dict]:
    """The scenario, and what it holds as Truth has it: its area, start and props."""
    found = {"area": "", "start": {}, "props": []}

    def start(area: str, **pose) -> str:
        pose["x"] += errors.start_x
        pose["y"] += errors.start_y
        pose["yaw"] += math.radians(errors.start_turn)
        found["area"] = area
        found["start"] = {k: pose[k] for k in ("x", "y", "z", "yaw")} | {"turn": start_turn}
        return render_robot(**pose)

    def off_the_map(area: dict) -> dict:
        """The run's own area, with the props that the jitter leaves alone where the errors have
        them."""

        def off(at: dict, name: str, *yaws: str) -> dict:
            x, y, turn = (getattr(errors, f"{name}_{way}") for way in ("x", "y", "turn"))
            turned = {yaw: at.get(yaw, 0) + math.radians(turn) for yaw in yaws}
            return at | {"x": at["x"] + x, "y": at["y"] + y} | turned

        paths = [off(path, f"path_{i + 1}", "yaw") for i, path in enumerate(area["paths"])]
        moved = {"paths": paths, "slalom": off(area["slalom"], "slalom", "yaw")}
        if "octagon" in area:
            moved["octagon"] = off(area["octagon"], "octagon", "yaw", "table_yaw")
        return area | moved

    def record(area: str, kind: str, file: str, x, y, z, yaw, args: dict) -> str:
        found["props"].append(Placed(kind, area, file, x, y, z, yaw, dict(args)))
        return ""

    def beside(kind: str, ahead: float, left: float) -> dict[str, float]:
        """A point ahead and to the left of the last prop of this kind."""
        prop = next(p for p in reversed(found["props"]) if p.kind == kind)
        return moved({"x": prop.x, "y": prop.y, "yaw": prop.yaw}, ahead, left)

    text = Template(template.read_text(), undefined=StrictUndefined).render(
        PI=math.pi,
        course=course,
        start_turn=start_turn,
        render_robot=start,
        record=record,
        beside=beside,
        moved=moved,
        from_start=from_start,
        off_the_map=off_the_map,
        **variables,
    )
    return text, found


def truth_file(scenario: Path | str) -> Path:
    """The ground truth of a rendered scenario (truth.Truth), beside it: remove the two together."""
    return Path(scenario).with_suffix(".json")


def randomize_scenario_locations(
    scenario_template_file: Path | str,
    DX: float,
    DY: float,
    DZ: float,
    DYAW: float,
    render_robot: Callable[..., str],
    seed: int | None = None,
    appearance: float = 0.0,
    *,
    course: str,
    robot_name: str,
    start_turn: float = 0.0,
    coin_flip: str = "none",
    pinger: str = "off",
    game: str = DEFAULT_GAME,
    conditions: str = "ideal",
    errors: Errors = EXACT,
) -> Path:
    """Renders the scenario, and its ground truth into truth_file(). `errors` are the run's, drawn
    from the `conditions` of that name; of theirs this needs the start's and the props'."""
    scenario_template_file = Path(scenario_template_file)
    if pinger not in PINGERS:
        raise ValueError(f"pinger must be one of {', '.join(PINGERS)}, not {pinger!r}")

    appearance = max(min(appearance, 1.0), 0.0)

    rng = random.Random(seed)

    def fuzz(base, mag):
        return base + rng.uniform(-mag, mag)

    def fuzz_z(base, mag):
        return max(0.0, fuzz(base, mag))

    def vary(low, high, base):
        return vary_limited(rng, low, high, base, appearance)

    rendered, found = _render(
        scenario_template_file,
        course,
        start_turn,
        render_robot,
        errors,
        fuzz=fuzz,
        fuzz_z=fuzz_z,
        choose=rng.choice,
        vary=vary,
        DX=DX,
        DY=DY,
        DZ=DZ,
        DYAW=DYAW,
        robot_name=robot_name,
    )
    # A draw of its own, so that asking for a random pinger moves no prop
    first = random.Random(f"pinger {seed}").choice(PINGER_TASKS) if pinger == "random" else pinger

    fd, temp_path = tempfile.mkstemp(prefix=scenario_template_file.stem, suffix=".scn")
    with os.fdopen(fd, "w") as f:
        f.write(rendered)
    scenario = Path(temp_path)
    Truth(
        game=game,
        seed=seed,
        course=course,
        coin_flip=coin_flip,
        pinger=first,
        random_pinger=pinger == "random",
        conditions=conditions,
        errors=errors,
        **found,
    ).save(truth_file(scenario))
    return scenario


def nominal_truth(course: str, game: str = DEFAULT_GAME) -> Truth:
    """The course as drawn or measured, before anything is moved at random."""
    template = Path(get_package_share_directory("sub_sim")) / "scenarios" / "woollett.scn.j2"
    _, found = _render(
        template,
        course,
        0.0,
        lambda **_: "",
        EXACT,
        fuzz=lambda base, _: base,
        fuzz_z=lambda base, _: base,
        choose=lambda options: options[0],
        vary=lambda low, high, base: base,
        DX=0.0,
        DY=0.0,
        DZ=0.0,
        DYAW=0.0,
        robot_name="",
    )
    return Truth(game, None, course, coin_flip="none", pinger="off", random_pinger=False, **found)
