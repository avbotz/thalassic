import math
import os
import random
import tempfile
from collections.abc import Callable
from pathlib import Path

from jinja2 import StrictUndefined, Template


def vary_limited(rng, low, high, base, vary_factor):
    effective_low = base - (base - low) * vary_factor
    effective_high = base + (high - base) * vary_factor

    # weigh the triangular distribution towards the base value
    return rng.triangular(effective_low, effective_high, base)


def randomize_scenario_locations(
    scenario_template_file: Path | str,
    DX: float,
    DY: float,
    DZ: float,
    DYAW: float,
    render_robot: Callable[..., str],
    seed: int | None = None,
    appearance: float = 0.0,
    **variables,
) -> Path:
    scenario_template_file = Path(scenario_template_file)

    # Clamp appearance to [0.0, 1.0]
    appearance = max(min(appearance, 1.0), 0.0)

    rng = random.Random()
    if seed is not None:
        rng.seed(seed)

    def fuzz(base, mag):
        return base + rng.uniform(-mag, mag)

    def fuzz_z(base, mag):
        return max(0.0, fuzz(base, mag))

    def rand(a, b):
        return rng.uniform(a, b)

    def choose(options):
        return rng.choice(options)

    def vary(low, high, base):
        return vary_limited(rng, low, high, base, appearance)

    with open(scenario_template_file) as f:
        scenario_template = Template(f.read(), undefined=StrictUndefined)

    rendered = scenario_template.render(
        fuzz=fuzz,
        fuzz_z=fuzz_z,
        rand=rand,
        choose=choose,
        vary=vary,
        DX=DX,
        DY=DY,
        DZ=DZ,
        DYAW=DYAW,
        render_robot=render_robot,
        PI=math.pi,
        **variables,
    )

    fd, temp_path = tempfile.mkstemp(prefix=scenario_template_file.stem, suffix=".scn")
    with os.fdopen(fd, "w") as f:
        f.write(rendered)

    return Path(temp_path)
