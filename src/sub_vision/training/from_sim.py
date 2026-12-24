"""Labels the pictures of a recorded simulator run, from what the simulator knew:

    python from_sim.py bags/2027-02-11_19-02-11_sim_full sets/sim-full --every 0.5

A bag says with which seed and arguments it was made; the course follows from those (or give
--truth). In the pixi environment after a build, with the checkout that made the bag. The run needs
its cameras, and them where the vehicle has them: `headless:=false conditions:=ideal`. The
simulator's water flatters every network (see the README):
these pictures are for finding mistakes in the stack and for more shapes and viewpoints, not for
judging a model.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import dataset
import numpy as np
import pool
import props
import sources  # noqa: F401
import synth
import yaml
from from_bag import finished, shots
from render import Water

from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.conditions import CAMERAS, Conditions
from sub_sim.randomize_locs import randomize_scenario_locations, truth_file
from sub_sim.ros import transform
from sub_sim.truth import (
    BOARD_HEIGHT,
    GATE_ROLES,
    POOL,
    Truth,
    board_layout,
    from_ned,
    vehicle_pose,
)
from sub_vision.detection import View

ANY = Water(*(np.full(3, 0.1) for _ in range(4)))  # it is only drawn to see what hides what
CORNER = np.array([POOL[0], POOL[1], 0.0])  # of the pool from its middle: pool.py counts from there
STILL = 0.01  # [m] an object that moved less did not move
# What a course follows from, all of which its launch leaves in the bag
ARGUMENTS = ("seed", "course", "conditions", "DX", "DY", "DZ", "DYAW", "appearance")


def regenerated(arguments: dict[str, str]) -> Truth:
    """The course that a launch with these arguments made."""
    from ament_index_python.packages import get_package_share_directory

    if missing := [name for name in ARGUMENTS if not arguments.get(name)]:
        raise SystemExit(f"the bag does not say with which {', '.join(missing)}: give --truth")
    template = f"scenarios/{arguments.get('scenario', 'woollett')}.scn.j2"
    # As sim_launch.py does
    conditions = Conditions.load(arguments["conditions"], arguments)
    scenario = randomize_scenario_locations(
        Path(get_package_share_directory("sub_sim")) / template,
        **conditions.props.jitter,
        appearance=float(arguments["appearance"]),
        render_robot=lambda **_: "",
        seed=int(arguments["seed"]),
        course=arguments["course"],
        conditions=conditions.name,
        errors=conditions.draw(f"{arguments['course']} {arguments['seed']}"),
        robot_name=arguments.get("robot_name", "marlin_v3"),
        coin_flip=arguments.get("coin_flip", "none"),
        pinger=arguments.get("pinger", "off"),
        **({"game": arguments["game"]} if arguments.get("game") else {}),
    )
    try:
        return Truth.load(truth_file(scenario))
    finally:
        scenario.unlink()
        truth_file(scenario).unlink()


def placed(truth: Truth, moved: dict[str, Transform]) -> list[props.Prop]:
    """The course as props.py has it, with the objects where they were ``moved`` to."""
    game, exact, made = load_game(truth.game), props.Exact(), []
    for prop in truth.props:
        above, pose = 0.0, prop.pose
        if prop.kind == "gate":
            one = props.gate(game, GATE_ROLES[prop.args["visual"]][0], exact)
        elif prop.kind == "path":
            one, above = props.path(game, exact), game.props["path"]["height"]
        elif prop.kind == "slalom":
            one = props.slalom(game, exact, 1.0)
        elif prop.kind == "bin":
            one = props.bins(game, exact, printed=1.0)
        elif prop.kind == "torpedo":
            one, above = props.torpedo_board(game, board_layout(prop), exact), BOARD_HEIGHT
        elif prop.kind == "octagon":
            one = props.octagon(game, exact)
        elif prop.kind == "table":
            one, above = props.table(game, exact, objects=False), game.props["table"]["height"]
        elif prop.kind == "object":
            shape = game.props["table"]["object_shapes"][prop.name]
            one, pose = props.table_object(game, prop.name), moved.get(prop.name, pose)
            above = -game.props["table"]["objects"][shape]["height"] / 2.0
        else:
            continue
        made.append(one.at(*(np.array(pose.xyz) + CORNER + (0.0, 0.0, above)), pose.rpy[2]))
    return made


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("bag", type=Path)
    add("out", type=Path)
    add("--truth", type=Path, help="the scenario's, if the bag does not say how it was made")
    add("--every", type=float, default=0.5, help="seconds between a camera's pictures")
    add("--robot", default="marlin_v3")
    args = parser.parse_args(argv)

    cv2.setNumThreads(1)
    # All as text: YAML takes the pinger that is off for false
    about = yaml.load((finished(args.bag) / "metadata.yaml").read_text(), yaml.BaseLoader)
    arguments = about["rosbag2_bagfile_information"].get("custom_data") or {}
    truth = Truth.load(args.truth) if args.truth else regenerated(arguments)
    off = [f"{camera}_{way}" for camera in CAMERAS for way in ("x", "y", "z", "focal", "late")]
    if any(getattr(truth.errors, name) for name in off):
        raise SystemExit(
            f"in {truth.conditions} conditions the cameras are not where the vehicle has them, so the "
            "labels would lie beside things: record a run with conditions:=ideal"
        )
    game, vehicle = load_game(truth.game), load_vehicle(args.robot)
    session, origin, made, lines = args.bag.resolve().name, None, None, []
    moved: dict[str, Transform] = {}
    there: dict[str, Transform] = {}

    def move(topic: str, message) -> None:
        moved[topic.split("/")[-2]] = from_ned(transform(message.pose.pose))

    def base_link(pose: Transform) -> Transform:
        return vehicle_pose(vehicle, pose)

    others = {"/sim/objects/": move}
    for shot in shots(args.bag, vehicle, args.every, "sim/odometry", base_link, others):
        size = synth.PICTURES[shot.camera]
        image = cv2.imdecode(np.frombuffer(shot.jpeg, np.uint8), cv2.IMREAD_COLOR)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        matrix = synth.view_from(shot.camera, (0.0, 0.0, 0.0), 0.0).matrix
        pose = shot.pose.M[:3, :3], np.array(shot.pose.xyz) + CORNER
        view = View(shot.camera, shot.stamp, *pose, matrix, np.zeros(5), size)
        if made is None or any(
            name not in there or math.dist(at.xyz, there[name].xyz) > STILL
            for name, at in moved.items()
        ):
            there = dict(moved)
            around = 2.0 * POOL[0], 2.0 * POOL[1], POOL[2]
            course = placed(truth, moved)
            made = pool.World(around, course, ANY, np.zeros(2), 0.5, 0.0, picture=np.zeros(3))
            made.build(np.random.default_rng(0))
        labels = synth.label(made, made.see(view), image)
        origin = origin or synth.origin_of(view)
        view = synth.from_origin(view, *origin)
        name = f"images/{session}/{shot.camera}-{len(lines):05d}.jpg"
        frame = dataset.Frame(name, session, shot.camera, size, labels, view, shot.stamp)
        encoded = cv2.imencode(".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, 92))[1]
        lines.append(dataset.write(args.out, frame, encoded.tobytes()))
    if not lines:
        raise SystemExit("no picture has the vehicle's pose at its time")
    left, right = truth.gate[1]["left"], truth.gate[1]["right"]
    facts = {"gate": {"left_panel": left, "right_panel": right}}
    if truth.layout:
        facts["torpedo_board"] = {"layout": truth.layout}
    where = {
        name: synth.pose_from((*(np.array(pose.xyz) + CORNER), pose.rpy[2]), *origin)
        for name, pose in truth.named(game).items()
    }
    dataset.save(args.out, lines, {session: dataset.Session(where, facts, floor=-POOL[2])})
    images = (args.out / "images").resolve()
    dataset.describe(args.out / "data.yaml", images, images, drawn=True)
    print(f"{len(lines)} pictures in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
