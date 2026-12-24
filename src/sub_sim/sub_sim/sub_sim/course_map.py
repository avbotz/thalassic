"""Prints the course map of a simulated course: what a team that measured it would write.

    ros2 run sub_sim course_map D1 > src/sub_bringup/config/courses/sim_D1.yaml

The positions are the scenario template's, before the launch moves the props at random: a map is as
far off as the real ones are. The gate is as seen from the start, x being straight towards it, and
the rest as seen from the gate.
"""

import argparse

from sub_description.game import load_game
from sub_sim.randomize_locs import nominal_truth
from sub_sim.truth import at

# [m] The launch moves props by 0.25 m on each axis at most, or 0.5 m in a pool's conditions, and
# turns the gate that they are placed from
SIGMA = 0.5
# Measured on the day. The rest follows from these once vision has read what they show
PROPS = ("path_", "slalom_", "bin_", "torpedo_board", "octagon", "table")


def course_map(course: str) -> dict:
    truth = nominal_truth(course)
    props = truth.named(load_game(truth.game))
    gate = props["gate"]
    from_start = (truth.start_frame @ at(0.0, 0.0, yaw=truth.start_heading)).inverse() @ gate
    from_gate = {k: gate.inverse() @ pose for k, pose in props.items() if k.startswith(PROPS)}

    def rounded(**values: float) -> dict[str, float]:
        return {k: round(v, 3 if k == "yaw" else 2) + 0.0 for k, v in values.items()}

    return {
        "gate": rounded(x=from_start.xyz[0], y=from_start.xyz[1], yaw=from_start.rpy[2]),
        "sigma": SIGMA,
        "props": {
            name: rounded(x=pose.xyz[0], y=pose.xyz[1], z=props[name].xyz[2], yaw=pose.rpy[2])
            for name, pose in from_gate.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("course", help="as sim_launch.py's course argument: D1, M2, ...")
    course = parser.parse_args().course
    data = course_map(course)

    def flow(values: dict[str, float]) -> str:
        return "{" + ", ".join(f"{k}: {v}" for k, v in values.items()) + "}"

    print(f"# The simulator's course {course}, before the props' random placement. Made by")
    print(f"# ros2 run sub_sim course_map {course}")
    print(f"gate: {flow(data['gate'])}  # from the start, x towards it")
    print(f"sigma: {data['sigma']}  # [m] how far off the map may be")
    print("props:  # from the gate, x the way through it, y left; z below the surface")
    for name, values in data["props"].items():
        print(f"  {name}: {flow(values)}")


if __name__ == "__main__":
    main()
