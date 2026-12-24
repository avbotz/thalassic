"""What is off in a run: within what the conditions say, the same again for the same run, and nothing
at all in ideal ones."""

import hashlib
import json
import math
import re
import statistics
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

import sub_sim.conditions
import sub_sim.randomize_locs
from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.conditions import Conditions, pretended
from sub_sim.course_map import PROPS
from sub_sim.generate_robot import render_robot_scenario, true_frames
from sub_sim.randomize_locs import nominal_truth, randomize_scenario_locations, truth_file
from sub_sim.simulated_detector import QUALITIES, finds_nothing
from sub_sim.truth import EXACT, Errors, Truth, at

PACKAGE = Path(__file__).parents[1]
VISION = PACKAGE.parents[1] / "sub_vision"
VEHICLE = load_vehicle("marlin_v3")
GAME = load_game()


@pytest.fixture(autouse=True)
def in_the_source_tree(tmp_path, monkeypatch):
    shares = {"sub_sim": PACKAGE, "sub_vision": VISION / "sub_vision"}
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(sub_sim.randomize_locs, "get_package_share_directory", shares.get)
    monkeypatch.setattr(sub_sim.conditions, "get_package_share_directory", shares.get)


def render(course="D1", seed=0, **options) -> tuple[str, Truth]:
    """In what ideal.yaml has for the props, whatever else is off."""
    scenario = randomize_scenario_locations(
        PACKAGE / "scenarios" / "woollett.scn.j2",
        **{"DX": 0.25, "DY": 0.25, "DZ": 0.10, "DYAW": 0.10, **options},
        render_robot=lambda **_: "robot.scn",
        seed=seed,
        course=course,
        robot_name="marlin_v3",
    )
    return scenario.read_text(), Truth.load(truth_file(scenario))


# Ideal ones


@pytest.mark.parametrize(
    "course, seed, digest, options",
    [
        ("D1", 0, "3eb8d94b4521ce10", {}),
        (
            "M2",
            22,
            "e92ce42f08ad9271",
            {"start_turn": -math.pi / 2, "coin_flip": "heads", "pinger": "random"},
        ),
        (
            "C2",
            5,
            "900505eb2e8b0b6b",
            {
                "start_turn": math.pi,
                "coin_flip": "tails",
                "pinger": "octagon",
                "appearance": 0.5,
            },
        ),
        ("practice_B1", 3, "7cfbf948204f6997", {}),
    ],
)
def test_a_seed_is_the_run_that_it_always_was(course, seed, digest, options):
    """To the byte, but for the errors that the truth lists. Versions are compared over the same seeds
    (score --against): if a course is changed on purpose, put in the new digest here, and compare with
    nothing from before."""
    ideal = Conditions.load("ideal")
    errors = ideal.draw(f"{course} {seed}")
    scenario, truth = render(course, seed, errors=errors, **ideal.props.jitter, **options)
    placed = asdict(truth)
    assert (placed.pop("conditions"), placed.pop("errors")) == ("ideal", asdict(EXACT))
    text = scenario + json.dumps(placed, indent=1)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == digest


def test_nothing_is_off_in_ideal_conditions():
    ideal = Conditions.load("ideal")
    assert all(ideal.draw(f"D1 {seed}") == EXACT for seed in range(20))
    assert (ideal.networks.quality, ideal.networks.finds) == (QUALITIES["good"], "all")
    assert (ideal.course_map, ideal.left_role) == ("auto", "told")
    frames = VEHICLE.poses("base_link_ned")
    assert all(
        (true_frames(VEHICLE, EXACT)[name].M == pose.M).all() for name, pose in frames.items()
    )


# A pool's


def test_a_pools_errors_are_within_its_limits_either_way():
    pool = Conditions.load("pool")
    drawn = [asdict(pool.draw(f"M1 {seed}")) for seed in range(400)]
    limits = {"start_x": 0.3, "start_turn": 10.0, "bearing": 10.0, "gyro_scale": 0.003}
    limits |= {"gyro_drift": 1.0, "dvl_scale": 0.01, "dvl_turn": 1.0, "front_z": 1.0}
    limits |= {"down_focal": 0.02, "tubes_up": 1.0, "shot_1_left": 2.0}
    for name, limit in limits.items():
        values = [errors[name] for errors in drawn]
        assert -limit <= min(values) < -0.98 * limit and 0.98 * limit < max(values) <= limit, name
        assert abs(statistics.fmean(values)) < 0.1 * limit, name
    late = [errors["front_late"] for errors in drawn]  # a frame is not stamped before it was taken
    assert 0.0 <= min(late) and max(late) == pytest.approx(0.05, rel=0.02)
    assert {(errors["dvl_gaps"], errors["dvl_gap"]) for errors in drawn} == {(1.0, 3.0)}
    assert set(drawn[0]) == set(asdict(Errors()))


def test_each_error_has_a_random_stream_of_its_own():
    """So that a run stays the same but for what is changed."""
    pool = Conditions.load("pool")
    once, again = pool.draw("D1 7"), pool.draw("D1 7")
    assert once == again
    assert len(set(asdict(once).values())) == len(asdict(once))
    for other in ("D1 8", "A1 7"):
        assert not set(asdict(once).values()) & (
            set(asdict(pool.draw(other)).values()) - {1.0, 3.0}
        )
    calm = replace(pool, gyro=replace(pool.gyro, drift=0.0)).draw("D1 7")
    assert calm == replace(once, gyro_drift=0.0)


def test_what_is_off_of_the_vehicle_and_the_crew_moves_no_prop():
    pool = Conditions.load("pool")
    pool = replace(pool, props=replace(pool.props, others=0.0))
    errors = pool.draw("M2 4")
    _, exact = render("M2", 4, pinger="random", start_turn=1.0)
    _, off = render("M2", 4, pinger="random", start_turn=1.0, errors=errors, conditions="pool")
    assert (off.props, off.pinger) == (exact.props, exact.pinger)
    # The vehicle is where it was put down, and the file says so
    assert off.start["x"] - exact.start["x"] == pytest.approx(errors.start_x)
    assert off.start["y"] - exact.start["y"] == pytest.approx(errors.start_y)
    assert off.start["yaw"] - exact.start["yaw"] == pytest.approx(math.radians(errors.start_turn))
    assert off.start["turn"] == exact.start["turn"] == 1.0
    assert (off.conditions, off.errors) == ("pool", errors)


@pytest.mark.parametrize("course", ["D1", "M3"])
def test_every_prop_of_a_pool_is_as_far_off_the_map_as_the_conditions_say(course):
    """And not only those that the scenario's own jitter moves by so much."""
    there = nominal_truth(course).named(GAME)
    furthest = {}
    for name in ("ideal", "pool"):
        conditions = Conditions.load(name)
        for seed in range(40):
            errors = conditions.draw(f"{course} {seed}")
            _, truth = render(course, seed, errors=errors, **conditions.props.jitter)
            for prop, pose in truth.named(GAME).items():
                if prop.startswith(PROPS) or prop == "gate":
                    x, y, _ = np.subtract(pose.xyz, there[prop].xyz)
                    off = furthest.setdefault((name, prop.split("_")[0]), [0.0, 0.0, 0.0])
                    turn = abs(math.remainder(pose.rpy[2] - there[prop].rpy[2], math.tau))
                    off[:] = map(max, off, (abs(x), abs(y), turn if prop != "gate" else 0.0))
    for (name, prop), (x, y, turn) in furthest.items():
        if name == "pool":  # the crates and the rows turn around their middles, or the first row
            assert 0.4 < x < 1.2 and 0.4 < y < 1.2 and (turn > 0.11 or prop == "gate"), prop
        elif prop in ("path", "slalom", "octagon", "table"):
            assert max(x, y) <= 0.05, prop


def test_what_is_moved_as_a_whole_stays_one():
    errors = Errors(
        slalom_x=0.3, slalom_turn=20.0, octagon_y=-0.4, octagon_turn=-30.0, path_2_x=0.2
    )
    before, after = (render("M2", 2, errors=e, pinger="octagon")[1] for e in (EXACT, errors))
    old, new = before.named(GAME), after.named(GAME)
    same = [name for name in old if (old[name].M == new[name].M).all()]
    assert {"gate", "path_1", "bin_SURVEY_1", "torpedo_board", "opening_SEARCH_large"} <= set(same)
    x, y, _ = np.subtract(new["octagon"].xyz, old["octagon"].xyz)
    assert (x, y) == pytest.approx((0.0, 0.4))  # y to the left here, and to the right in the errors
    turned = [math.degrees(new[n].rpy[2] - old[n].rpy[2]) for n in ("slalom_3", "table", "path_2")]
    assert turned == pytest.approx([-20.0, 30.0, 0.0])
    # The rows and what lies on the table have a jitter of their own, up to 5 cm, that does not turn
    for whole in (("octagon", "table", "image_", "basket_", "object_"), ("slalom_",)):
        first, *others = (name for name in old if name.startswith(whole))
        for name in others:
            was, now = (named[first].inverse() @ named[name] for named in (old, new))
            assert now.M == pytest.approx(was.M, abs=0.05), name
    was, now = (t.of("table")[0].pose.inverse() @ t.of("pinger")[1].pose for t in (before, after))
    assert now.xyz == pytest.approx(was.xyz)


def test_the_crew_is_off_about_the_bearing_from_where_the_vehicle_really_is():
    _, truth = render("D1", 1, errors=Errors(start_turn=10.0, bearing=-4.0))
    _, exact = render("D1", 1)
    # Turned clockwise by 10 degrees, it has the gate that much more to its left
    turned = math.degrees(truth.start_heading - exact.start_heading)
    assert turned == pytest.approx(10.0, abs=1e-6)
    assert math.degrees(truth.told_heading - truth.start_heading) == pytest.approx(-4.0)
    assert exact.told_heading == exact.start_heading


def test_dark_is_the_pool_with_nothing_to_go_by():
    pool, dark = Conditions.load("pool"), Conditions.load("dark")
    assert dark.networks.labels() == finds_nothing()
    assert dark.course_map == "none"
    same = replace(dark, name="pool", networks=pool.networks, course_map="auto", left_role="told")
    assert same == pool


# One's own


def own(tmp_path, text: str) -> str:
    (tmp_path / "ours.yaml").write_text(text)
    return str(tmp_path / "ours.yaml")


def test_a_team_writes_down_what_it_measured(tmp_path):
    ours = Conditions.load(
        own(
            tmp_path,
            """
            like: pool
            gyro: {drift: 0.4}
            networks: {recall: 0.1, front: {gate: [[8.0, 0.6]]}}
            """,
        )
    )
    pool = Conditions.load("pool")
    assert (ours.name, ours.gyro.drift, ours.gyro.scale) == ("ours", 0.4, pool.gyro.scale)
    quality = ours.networks.quality
    assert (quality.recall, quality.lost) == (0.1, pool.networks.quality.lost)
    assert list(quality.front["gate"]) == [[8.0, 0.6]]
    assert quality.front["opening"] == pool.networks.quality.front["opening"]
    assert ours.start == pool.start and ours.networks.finds == "configured"


def test_a_whole_number_will_do(tmp_path):
    """A node's parameter that is a number with a point takes no other."""
    ours = Conditions.load(own(tmp_path, "like: pool\ndvl: {gaps: 2, gap: 4}\nbearing: 5"))
    errors = asdict(ours.draw("D1 1"))
    assert (errors["dvl_gaps"], errors["dvl_gap"]) == (2.0, 4.0)
    assert {type(error) for error in errors.values()} == {float}


@pytest.mark.parametrize(
    "text, says",
    [
        ("like: pool\ngyros: {drift: 1.0}", "gyros"),
        ("like: pool\ngyro: {drifts: 1.0}", "drifts"),
        ("like: pool\ngyro: {drift: -1.0}", "gyro: drift must be a number from 0 on, not -1.0"),
        ("like: pool\nbearing: ten", "bearing must be a number from 0 on, not 'ten'"),
        ("like: pool\nnetworks: {quality: best}", "quality must be one of perfect, good"),
        ("like: pool\nnetworks: {finds: some}", "networks must be one of all, configured, nothing"),
        ("like: pool\nnetworks: {recall: 30}", "recall must be a chance from 0 to 1, not 30"),
        ("like: pool\nnetworks: {front: {gates: [[8.0, 0.6]]}}", "no label 'gates'"),
        ("like: pool\nnetworks: {down: {fire: [[2.0, 0.6], [1.0, 0.2]]}}", "nearest first"),
        ("like: pool\ncourse_map: D1", "course_map must be auto or none"),
        ("like: pool\nleft_role: SURVEY", "left_role must be told or unknown"),
        ("gyro: {scale: 0.0, drift: 0.0}", "it leaves out bearing, cameras"),
        ("just some words", "does not name any conditions"),
        ("gyro: {", "ours.yaml"),
    ],
)
def test_what_is_wrong_in_a_file_is_named(tmp_path, text, says):
    path = own(tmp_path, text)
    with pytest.raises(ValueError, match=re.escape(says)) as error:
        Conditions.load(path)
    assert path in str(error.value)


def test_a_file_that_is_like_itself(tmp_path):
    one, other = own(tmp_path, f"like: {tmp_path / 'other.yaml'}"), tmp_path / "other.yaml"
    other.write_text(f"like: {one}")
    with pytest.raises(ValueError, match=r"ours\.yaml is `like` itself"):
        Conditions.load(one)


def test_there_are_no_such_conditions():
    with pytest.raises(ValueError, match="no conditions 'poll': they are dark, ideal, pool"):
        Conditions.load("poll")


def test_what_the_launch_is_given_wins():
    given = {
        "DX": "0.1",
        "DYAW": "0",
        "quality": "",
        "networks": "all",
        "course_map": "",
        "seed": "3",
    }
    pool = Conditions.load("pool", given)
    assert pool.props.jitter == {"DX": 0.1, "DY": 0.5, "DZ": 0.15, "DYAW": 0.0}
    assert (pool.networks.quality, pool.networks.finds) == (QUALITIES["measured"], "all")
    assert pool.course_map == "auto"
    dark = Conditions.load("dark", {"quality": "good", "course_map": "sim_D1"})
    assert (dark.networks.quality, dark.networks.finds) == (QUALITIES["good"], "nothing")
    assert dark.course_map == "sim_D1"


def test_the_configured_networks_are_as_good_as_they_were_measured():
    ideal = Conditions.load("ideal", {"networks": "configured"}).networks
    assert (ideal.quality, ideal.finds) == (QUALITIES["measured"], "configured")
    assert "warning" not in ideal.labels()["down"]  # none knows the baskets' pictures
    asked = Conditions.load("ideal", {"networks": "configured", "quality": "good"}).networks
    assert asked.quality == QUALITIES["good"]
    # But a team's own numbers about them stay
    pool = Conditions.load("pool", {"networks": "configured"}).networks
    assert pool == Conditions.load("pool").networks


def test_a_score_says_what_it_assumes():
    told = "\n".join(Conditions.load("pool").describe())
    for what in (
        "conditions: pool",
        "0.3 m and 10 deg",
        "0.3 %, 1 deg/min",
        "1 x 3 s a minute without bottom lock",
        "opening 14% to 1.5 m and 58% to 3.2 m",
    ):
        assert what in told
    assert "networks: find nothing\ncourse map: none" in "\n".join(
        Conditions.load("dark").describe()
    )


# Where they go


def test_the_torpedoes_go_where_the_errors_say():
    errors = Errors(tubes_left=1.0, tubes_up=-0.5, shot_0_left=2.0, shot_1_up=3.0)
    robot = render_robot_scenario(VEHICLE, x=3.0, y=1.0, yaw=0.7, cameras=False, errors=errors)
    placed = {r.get("name"): r.find("world_transform") for r in ET.parse(robot).iter("robot")}
    base = Transform.from_xyz_rpy((3.0, 1.0, 0.0), (0.0, 0.0, 0.7)) @ VEHICLE.pose(
        "base_link", "base_link_ned"
    )
    for name, left, up in (("torpedo_0", 3.0, -0.5), ("torpedo_1", 1.0, 2.5)):
        xyz, rpy = (tuple(map(float, placed[name].get(k).split())) for k in ("xyz", "rpy"))
        # It is pushed out along its mesh's -y
        ahead = base.M[:3, :3].T @ Transform.from_xyz_rpy(xyz, rpy).rotate((0.0, -1.0, 0.0))
        went = math.degrees(math.atan2(ahead[1], ahead[0])), math.degrees(math.asin(ahead[2]))
        assert went == pytest.approx((left, up), abs=0.01), name


@pytest.mark.parametrize("left", [(2.0, -2.0), (-2.0, 2.0), (0.0, 0.0)])
def test_the_torpedoes_do_not_push_into_each_other(left):
    """They are 16.2 mm thick 6.5 cm from their tails, 13 mm 9 cm from there, and have fins on the
    outside only."""
    frames = true_frames(VEHICLE, Errors(shot_0_left=left[0], shot_1_left=left[1], shot_1_up=2.0))
    for ahead, thick in ((0.0, 0.0148), (0.065, 0.0162), (0.09, 0.013)):
        first, second = (
            np.array((frames[f"torpedo_{i}_link"] @ at(ahead, 0.0)).xyz) for i in range(2)
        )
        assert np.linalg.norm(first - second) > thick + 0.0005


def test_only_the_pictures_know_that_a_camera_is_turned():
    """What the vehicle goes by, its description, stays as it is."""
    errors = Errors(front_y=2.0, down_x=-1.0)
    robot = render_robot_scenario(VEHICLE, errors=errors)
    drawn = {s.get("name"): s.find("origin") for s in ET.parse(robot).iter("sensor")}
    for name, axis, angle in (
        ("front_camera_optical", 1, 2.0),
        ("down_camera_optical", 0, -1.0),
        ("dvl_link", 0, 0.0),
    ):
        described = VEHICLE.pose(name, "base_link_ned")
        rpy = tuple(map(float, drawn[name].get("rpy").split()))
        off = described.inverse() @ Transform.from_xyz_rpy(described.xyz, rpy)
        about = np.array(
            [off.M[2, 1] - off.M[1, 2], off.M[0, 2] - off.M[2, 0], off.M[1, 0] - off.M[0, 1]]
        )
        expected = np.zeros(3)
        expected[axis] = 2.0 * math.sin(math.radians(angle))
        assert about == pytest.approx(expected, abs=1e-6), name


def test_what_is_not_fitted_is_only_pretended_when_asked_for():
    devices = {name: d for name, d in VEHICLE.devices.items() if name != "hydrophones"}
    without, fitted = (
        replace(VEHICLE, devices=devices, actuators=replace(VEHICLE.actuators, grabber=grabber))
        for grabber in (False, True)
    )
    assert pretended(without, "auto", "off") == pretended(without, "false", "off") == []
    assert pretended(without, "true", "random") == ["grabber", "hydrophones"]
    assert pretended(fitted, "true", "off") == pretended(fitted, "auto", "off") == []
    with pytest.raises(ValueError, match="description says that it has one"):
        pretended(fitted, "false", "off")  # it would have it all the same
