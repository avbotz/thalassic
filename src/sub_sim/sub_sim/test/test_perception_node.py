"""sim_perception by its topics: what the mission is told of the props, by a vehicle that is wrong
about itself or its cameras, and when."""

import math
from dataclasses import replace

import numpy as np
import pytest
import yaml
from pilot import GAME, VEHICLE, Pilot
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data as IMAGES
from sensor_msgs.msg import CameraInfo, Range
from std_msgs.msg import Header

from sub_mission_interfaces.msg import MissionStatus
from sub_sim.course_map import course_map
from sub_sim.perception_node import SimPerception
from sub_sim.randomize_locs import nominal_truth
from sub_sim.truth import Errors, at
from sub_vision_interfaces.msg import DetectionArray, PropArray

RUNNING, WAITING = MissionStatus.RUNNING, MissionStatus.WAITING
UP_CLOSE = 1.6  # [m] from the torpedo board
FROM_LENS = UP_CLOSE - VEHICLE.pose("front_camera_link").xyz[0]


class Vision:
    """The node, and a vehicle that looks around."""

    def __init__(self, world, course="D1", errors=None, **parameters):
        truth = replace(nominal_truth(course), seed=1, errors=errors or Errors())
        self.pilot = Pilot(None, truth, dt=0.04)
        self.world = self.pilot.judge = world(SimPerception, truth, **parameters)
        self.places = self.pilot.props
        self.heard = self.world.hear(PropArray, "vision/props")
        self.front, self.down = (
            self.world.hear(DetectionArray, topic, IMAGES)
            for topic in ("vision/detections", "vision/detections_down")
        )
        self.pilot.wait(0.12)

    def look_from(self, *places) -> None:
        """Going on by 40 cm: a picture alone does not say how far away it is."""
        for place in places:
            self.pilot.jump(place)
            self.pilot.go(place @ at(0.4, 0.0), speed=0.3)

    def look_at_the_board(self, speed=0.3) -> None:
        board = self.places["torpedo_board"]
        self.pilot.go(board @ at(-UP_CLOSE - 0.4, 0.0), speed=10.0)
        self.pilot.wait(0.5)  # until no picture is from the way there
        self.pilot.go(board @ at(-UP_CLOSE, 0.0), speed=speed)

    @property
    def props(self) -> dict:
        return {prop.name: prop for prop in self.heard[-1].props}

    def place(self, name: str):
        """In odom."""
        p, q = self.props[name].pose.pose.position, self.props[name].pose.pose.orientation
        return at(p.x, p.y, p.z, 2.0 * math.atan2(q.z, q.w))

    def off(self, name: str) -> tuple:
        """Ahead of, left of and above where it is, from the vehicle [m]."""
        to_vehicle = (self.world.odom @ self.pilot.pose).inverse()
        seen = (to_vehicle @ self.place(name)).xyz
        # Which of a role's two crates is 1 only a map can tell
        names = [name[:-1] + i for i in "12"] if name.startswith("bin_") else [name]
        true = [(to_vehicle @ self.world.odom @ self.places[each]).xyz for each in names]
        return tuple(np.subtract(seen, min(true, key=lambda place: math.dist(place, seen))))


@pytest.fixture
def perfect(tmp_path):
    """Conditions in which the networks make no mistakes."""
    (tmp_path / "perfect.yaml").write_text("like: ideal\nnetworks: {quality: perfect}")
    return tmp_path / "perfect.yaml"


def everywhere(places) -> list:
    """From where all of the course can be seen."""
    octagon, bins = places["octagon"], [places[f"bin_{role}_1"] for role in GAME.roles]
    x, y = np.mean([crate.xyz[:2] for crate in bins], axis=0)
    return [
        places["gate"] @ at(-3.0, 0.7, -0.8),
        places["path_1"] @ at(-0.4, 0.0, 1.0),
        *(places[f"slalom_{i}"] @ at(-2.2, 0.7, 0.1) for i in (1, 2, 3)),
        places["path_2"] @ at(-0.4, 0.0, 1.0),
        *(at(x, y, -0.6, bins[0].rpy[2]) @ at(ahead, 0.0) for ahead in (-0.5, 0.1)),
        *(places["torpedo_board"] @ at(-away, 0.2, 0.0) for away in (2.2, 1.6)),
        *(octagon @ at(0.0, 0.0, -0.31, quarter * math.pi / 2) for quarter in range(4)),
    ]


def test_every_prop_is_where_the_vehicle_believes_it_to_be(world, perfect):
    """The mission is not given the truth: odometry that is wrong puts the props just as wrong."""
    vision = Vision(world, conditions=perfect)
    vision.world.odom = at(0.4, -0.2, 0.0, 0.1) @ vision.world.odom
    moved = vision.places["object_SEARCH_1"] = vision.places["object_SEARCH_1"] @ at(0.05, 0.1)
    height = GAME.props["table"]["objects"]["jar"]["height"]
    vision.world.object("pill", 0.0, np.subtract(moved.xyz, (0.0, 0.0, height / 2)))
    vision.look_from(*everywhere(vision.places))
    assert set(vision.props) == set(GAME.prop_names())
    for name, prop in vision.props.items():
        # A crate or a picture without its neighbours is only as well known as its height
        roughly = name.startswith(("bin_", "image_", "octagon"))
        assert math.hypot(*vision.off(name)) < (0.12 if roughly else 0.03), name
        assert prop.header.frame_id == "marlin_v3/odom"


ASIDE = FROM_LENS * math.tan(math.radians(2.0))


@pytest.mark.parametrize(
    "wrong, off",
    [
        # It looks to the right and up; and the down camera is not asked about the board
        ({"front_y": 2.0, "front_x": 2.0, "down_y": 5.0, "down_late": 0.4}, (0.0, ASIDE, -ASIDE)),
        ({"front_focal": 0.1}, (-FROM_LENS * 0.1 / 1.1, 0.0, 0.0)),
        ({"front_late": 0.4}, (0.12, 0.0, 0.0)),  # it has gone on by then, at 0.3 m/s
    ],
)
def test_a_camera_unlike_its_description_puts_props_beside_where_they_are(
    world, perfect, wrong, off
):
    vision = Vision(world, errors=Errors(**wrong), conditions=perfect)
    vision.look_at_the_board()
    assert vision.off("opening_SURVEY_large") == pytest.approx(off, abs=0.025)


def test_detections_come_as_from_the_vehicles_networks(world):
    """At the rates that those manage, each with its image's stamp and frame."""
    vision = Vision(world, conditions="ideal")
    vision.look_at_the_board(speed=0.1)
    for heard, rate, frame in ((vision.front, 8, "front"), (vision.down, 5, "down")):
        stamps = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in heard]
        periods = np.diff([t for t in stamps if t > vision.pilot.time - 3.0])
        assert np.mean(periods) == pytest.approx(1 / rate, rel=0.05)
        assert heard[-1].header.frame_id == f"marlin_v3/{frame}_camera_optical"
        # The networks take 80 ms, and the vehicle's samples come every 40
        assert vision.pilot.time - stamps[-1] < 1 / rate + 0.13
    found = {d.detection.results[0].hypothesis.class_id for m in vision.front for d in m.detections}
    assert {"torpedo_board", "opening"} <= found


def test_with_rendered_cameras_detections_are_of_their_images(world, perfect):
    """A viewer draws them on the image with the same stamp. One is taken between two samples of the
    vehicle's pose."""
    vision = Vision(world, conditions=perfect, rendered="true")
    images, tell = [], vision.world.vehicle

    def image_and_pose(t: float, pose) -> None:
        images.append(t - 0.01)
        header = Header(stamp=vision.world.stamp(images[-1]))
        vision.world.say("front_camera/camera_info", CameraInfo(header=header), IMAGES)
        tell(t, pose)

    vision.world.vehicle = image_and_pose
    vision.look_at_the_board(speed=1.0)
    vision.look_at_the_board(speed=1.0)
    stamps = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in vision.front]
    assert len(stamps) >= 4 and not vision.down
    assert all(min(abs(t - image) for image in images) < 1e-6 for t in stamps)
    assert vision.off("opening_SURVEY_large") == pytest.approx((0.0, 0.0, 0.0), abs=0.004)


def test_a_pose_reset_carries_the_props_over_and_a_new_run_forgets_them(world, perfect):
    vision = Vision(world, conditions=perfect)
    vision.look_at_the_board()
    vision.world.pose_reset(at(1.0, 0.5, 0.0, 0.3))
    assert vision.off("torpedo_board") == pytest.approx((0.0, 0.0, 0.0), abs=0.02)
    vision.world.pose_reset()
    assert vision.props == {}
    vision.pilot.go(vision.pilot.pose @ at(-0.4, 0.0), speed=0.3)
    assert vision.off("torpedo_board") == pytest.approx((0.0, 0.0, 0.0), abs=0.02)


@pytest.fixture
def mapped(world, tmp_path):
    """Nothing is recognised: what is known of the props is the course map's."""
    (tmp_path / "map.yaml").write_text(yaml.safe_dump(course_map("D1")))
    told = {"conditions": "dark", "course_map": tmp_path / "map.yaml"}
    return lambda heading: Vision(world, **told, start_heading=heading)


def test_the_start_heading_says_where_the_gate_is(mapped):
    """The mission's if it has one, else the parameter's, which during a run is for the next."""
    vision = mapped(2.0)

    def bearing(at_the_release=True) -> float:
        if at_the_release:
            vision.world.pose_reset()
        x, y, _ = vision.place("gate").xyz
        return math.atan2(y, x)

    def tell(heading: float) -> None:
        [result] = vision.world.under_test.set_parameters(
            [Parameter("start_heading", value=heading)]
        )
        assert result.successful
        vision.pilot.wait(0.4)

    assert bearing() == pytest.approx(2.0)
    tell(1.0)
    assert bearing(at_the_release=False) == pytest.approx(1.0)
    vision.world.mission(RUNNING, start_heading=math.nan)
    tell(0.5)
    assert bearing(at_the_release=False) == pytest.approx(1.0)
    vision.world.mission(RUNNING, start_heading=0.25)
    vision.world.mission(WAITING, start_heading=3.0)  # which is about the next release
    vision.pilot.wait(0.4)
    assert bearing(at_the_release=False) == pytest.approx(0.25)
    assert bearing() == pytest.approx(0.5)


def test_props_become_unsure_while_the_dvl_is_silent(mapped):
    vision = mapped(0.0)

    def grown(seconds: float, dvl: bool) -> float:
        """By how much the variance of the octagon's place grows meanwhile."""
        before = vision.props["octagon"].pose.covariance[0]
        for _ in range(round(seconds / 0.2)):
            if dvl:
                header = Header(stamp=vision.world.stamp())
                vision.world.say("altitude", Range(header=header), IMAGES)
            vision.pilot.wait(0.2)
        return vision.props["octagon"].pose.covariance[0] - before

    grown(1.0, dvl=True)
    with_it = grown(4.0, dvl=True)
    assert grown(4.0, dvl=False) > 10 * with_it
    assert not any(message.detections for message in vision.front)
