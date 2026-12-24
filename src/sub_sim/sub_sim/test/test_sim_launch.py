"""What sub_bringup's sim_launch.py makes of the conditions: where each error goes, what wins over
them, and what the vehicle has. `sub_bringup` depends on this package, so these need the workspace."""

import json
import math
import tempfile
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
)
from launch.launch_description_sources import load_python_launch_file_as_module
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

from sub_description.vehicle import load_vehicle
from sub_sim import score
from sub_sim.conditions import Conditions
from sub_sim.truth import Truth

pytest.importorskip("sub_bringup.entities")
FILE = Path(__file__).parents[3] / "sub_bringup" / "launch" / "sim_launch.py"


@pytest.fixture
def launched(tmp_path, monkeypatch):
    """The launch file and its context, up to where it starts the nodes."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    sim = load_python_launch_file_as_module(str(FILE))

    def launch(**given) -> tuple[object, LaunchContext, Truth]:
        context = LaunchContext()
        for entity in sim.generate_launch_description().entities:
            if isinstance(entity, DeclareLaunchArgument):
                entity.execute(context)
        context.launch_configurations.update({"seed": "3", "headless": "true"} | given)
        for step in (sim._render_scn, sim._simulated):
            for action in step(context):
                if isinstance(action, SetLaunchConfiguration):
                    action.execute(context)
        return sim, context, Truth.load(context.launch_configurations["truth_file"])

    return launch


def parameters(context: LaunchContext, given) -> dict:
    merged = {}
    for each in evaluate_parameters(context, given):
        merged |= each if isinstance(each, dict) else {}
    return merged


def sensors(sim, context: LaunchContext) -> dict[str, dict]:
    """Their parameters, by the nodes' names."""
    [container] = sim._sim_sensors(context)
    return {
        perform_substitutions(context, node.node_name): parameters(context, node.parameters)
        for node in container._ComposableNodeContainer__composable_node_descriptions
    }


def test_the_vehicle_has_what_is_fitted_unless_asked_for_more(launched):
    fitted = load_vehicle("marlin_v3").capabilities
    _, context, _ = launched()
    assert context.launch_configurations["simulated_capabilities"] == ""
    _, context, _ = launched(grabber="true", pinger="octagon")
    more = [name for name in ("grabber", "hydrophones") if name not in fitted]
    assert context.launch_configurations["simulated_capabilities"].split() == more


def test_score_knows_which_control_profile_is_flown(launched):
    _, context, _ = launched()
    assert context.launch_configurations["gains"] == score.GAINS
    flown, own = map(score.top_speed, (score.GAINS, score.VEHICLES_GAINS))
    assert 0.1 < own <= flown < 2.0
    with pytest.raises(ValueError, match=r"control/fast\.yaml does not say how fast"):
        score.top_speed("control/fast.yaml")


def test_every_error_reaches_what_it_is_an_error_of(launched):
    sim, context, truth = launched(conditions="pool", course="M1")
    config, errors = context.launch_configurations, truth.errors
    assert (truth.conditions, errors) == ("pool", Conditions.load("pool").draw("M1 3"))
    # As the bag's metadata has them, for whoever makes the same course again
    assert [config[k] for k in ("DX", "DY", "DZ", "DYAW")] == ["0.5", "0.5", "0.15", "0.15"]
    told = math.degrees(float(config["start_heading"]) - truth.start_heading)
    assert told == pytest.approx(errors.bearing, abs=0.01)

    nodes = sensors(sim, context)
    imu, dvl = nodes["sim_imu_remapper"], nodes["sim_dvl_remapper"]
    assert imu["gyro_scale"] == errors.gyro_scale != 0.0
    assert math.degrees(imu["gyro_drift"]) * 60 == pytest.approx(errors.gyro_drift)
    assert (dvl["scale"], dvl["gaps"], dvl["gap"]) == (errors.dvl_scale, 1.0, 3.0)
    assert math.degrees(dvl["turn"]) == pytest.approx(errors.dvl_turn)

    perception = next(
        node for node in sim._ground_truth(context) if node._Node__node_name == "sim_perception"
    )
    told = parameters(context, perception._Node__parameters)
    assert (told["conditions"], told["quality"], told["networks"]) == ("pool", "", "")
    assert told["course_map"].endswith("sim_M1.yaml")


def test_the_dvls_gaps_are_the_courses_and_the_seeds(launched):
    """A few seeds over all courses are then as many different runs."""

    def seed(**given) -> int:
        sim, context, _ = launched(conditions="pool", **given)
        return sensors(sim, context)["sim_dvl_remapper"]["seed"]

    assert seed(course="M1") == seed(course="M1")
    assert len({seed(course="M1"), seed(course="M2"), seed(course="M1", seed="4")}) == 3


def test_what_is_given_wins_over_the_conditions(launched, tmp_path):
    (tmp_path / "ours.yaml").write_text("like: dark\nprops: {DX: 0.4}")
    ours = str(tmp_path / "ours.yaml")
    _, context, truth = launched(conditions=ours, DY="0.0", start_heading="1.25")
    config = context.launch_configurations
    assert (config["DX"], config["DY"], config["DYAW"]) == ("0.4", "0.0", "0.15")
    assert (config["start_heading"], config["course_map"]) == ("1.25", "")
    assert truth.conditions == "ours"
    _, context, _ = launched(conditions="dark", course_map="auto")
    assert context.launch_configurations["course_map"].endswith("sim_D1.yaml")
    _, context, _ = launched(course_map="none")
    assert context.launch_configurations["course_map"] == ""


def test_the_crew_says_whose_pictures_hang_on_the_left(launched):
    def told(**given) -> tuple[str, str]:
        _, context, truth = launched(**given)
        return context.launch_configurations["left_role"], truth.gate[1]["left"]

    seen = [
        told(conditions="pool", course=course, seed=str(seed))
        for course in ("D1", "B2")
        for seed in range(4)
    ]
    assert all(said == there for said, there in seen) and len(set(seen)) == 2
    assert told(conditions="dark")[0] == ""
    assert told(left_role="")[0] == ""  # nobody looked
    assert (
        told(left_role="SEARCH", seed="1")[0] == told(left_role="SEARCH", seed="2")[0] == "SEARCH"
    )


def test_ideal_conditions_are_the_default(launched):
    _, context, truth = launched()
    assert truth.conditions == "ideal"
    heading = float(context.launch_configurations["start_heading"])
    assert heading == pytest.approx(truth.start_heading, abs=1e-4)
    assert not any(
        json.loads(Path(context.launch_configurations["truth_file"]).read_text())["errors"].values()
    )


def test_nothing_of_the_simulators_leaves_the_computer():
    """Its kill switch would release a vehicle on the same network."""
    entities = load_python_launch_file_as_module(str(FILE)).generate_launch_description().entities
    context = LaunchContext()
    ranges = [
        (i, perform_substitutions(context, entity.value))
        for i, entity in enumerate(entities)
        if isinstance(entity, SetEnvironmentVariable)
        and perform_substitutions(context, entity.name) == "ROS_AUTOMATIC_DISCOVERY_RANGE"
    ]
    first = next(
        i for i, e in enumerate(entities) if isinstance(e, IncludeLaunchDescription | Node)
    )
    assert [value for _, value in ranges] == ["LOCALHOST"] and ranges[0][0] < first
