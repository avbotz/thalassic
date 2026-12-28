import numpy as np
import pytest
from pilot import VEHICLE
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tank import Tank, filled, slab

from sub_sim.generate_robot import render_robot_scenario
from sub_sim.ros import listen

DEPTH = 1.5  # [m]
SHOOTER, GATE = ("shooter_joint",), ("dropper_joint",)
JAWS = ("left_grabber_joint", "right_grabber_joint")
TALL = {"pill": 0.05, "nut_bolt": 0.05, "plug": 0.03, "bandage": 0.03}  # [m]
TORPEDO_LENGTH = 0.106  # [m]
BODIES = ("torpedo_0", "torpedo_1", "dropper_ball_0", "dropper_ball_1")


def ahead(thruster) -> float:
    push = VEHICLE.pose(thruster.frame, "base_link").M[0, 0]
    return (np.sign(push) if abs(push) > 0.3 else 0.0) * (-1.0 if thruster.left_hand else 1.0)


FULL_AHEAD = [ahead(thruster) for thruster in VEHICLE.thrusters]

OBJECT = """<include file="tasks/octagon_task/{name}/{name}.scn">{place}</include>
  <glue name="grasp_{name}" activated="false">
    <first_body name="marlin_v3/base_link_ned" />
    <second_body name="{name}" />
    <jaw joint="marlin_v3/left_grabber_joint" />
    <jaw joint="marlin_v3/right_grabber_joint" />
  </glue>"""


class Workshop(Tank):
    def __init__(self, domain: int, name: str = ""):
        super().__init__(domain)
        self.tracks: dict[str, list] = {}
        topics = {body: f"sim/{body}/odometry" for body in BODIES}
        topics |= {"vehicle": "sim/odometry"}
        topics |= {"object": f"/sim/objects/{name}/odometry"} if name else {}
        for body, topic in topics.items():
            self.tracks[body] = []
            listen(self.node, topic, self.tracks[body].append, 1000)
        self.servos = self.node.create_publisher(JointState, "sim/joint_setpoints", 10)
        self.until(lambda: self.servos.get_subscription_count() > 0)
        self.until(lambda: all(self.node.count_publishers(topic) for topic in topics.values()))
        self.run(0.2)

    def has_heard(self, end: float) -> bool:
        return bool(self.tracks["torpedo_0"]) and self.tracks["torpedo_0"][-1].t > end - 0.015

    def turn(self, joints: tuple[str, ...], *angles: float) -> None:
        names = [f"{VEHICLE.name}/{joint}" for joint in joints]
        self.tell(self.servos, JointState(name=names, position=list(angles)))

    def place(self, name: str) -> np.ndarray:
        return np.array(self.tracks[name][-1].pose.xyz) - [0.0, 0.0, DEPTH]

    def start(self, name: str) -> np.ndarray:
        return np.array(self.tracks[name][0].pose.xyz) - [0.0, 0.0, DEPTH]

    def moved(self, name: str) -> np.ndarray:
        first, last = (self._aboard(self.tracks[name][k]) for k in (0, -1))
        return last - first

    def _aboard(self, sample) -> np.ndarray:
        vehicle = min(self.tracks["vehicle"], key=lambda at: abs(at.t - sample.t))
        return np.array((vehicle.pose.inverse() @ sample.pose).xyz)

    def flight(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        t = np.array([sample.t for sample in self.tracks[name]])
        way = np.array([sample.pose.xyz for sample in self.tracks[name]])
        gone = np.linalg.norm(way - way[0], axis=1)
        return gone[1:], np.diff(gone) / np.diff(t)


@pytest.fixture
def tank(tmp_path, request):
    name, aside = getattr(request, "param", ("pill", 0.12))
    x, y, z = VEHICLE.pose("grasp_link", "base_link_ned").xyz
    top = z + 0.01 + DEPTH
    place = {
        "x": x,
        "y": y + aside,
        "z": top - TALL[name] / 2,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
    }
    arguments = "".join(f'<arg name="{key}" value="{value}" />' for key, value in place.items())
    shelf = slab("shelf", (0.3, 0.4, 0.02), (x, y + 0.1, top))
    things = shelf + OBJECT.format(name=name, place=arguments)
    robot = render_robot_scenario(VEHICLE, z=DEPTH, cameras=False)
    with filled(lambda domain: Workshop(domain, name), tmp_path, robot, things) as workshop:
        yield workshop


def test_the_spring_pushes_a_torpedo_only_while_it_is_in_its_tube(tank):
    tank.turn(SHOOTER, 0.61)
    tank.run(1.0)
    gone, speed = tank.flight("torpedo_0")
    assert 2.5 < speed.max() < 4.0
    assert gone[speed.argmax()] < 0.08, "it is still pushed out there"
    assert tank.place("torpedo_0")[1] < -1.0, "it does not go ahead"
    assert tank.moved("torpedo_1") == pytest.approx(np.zeros(3), abs=0.002)
    tank.turn(SHOOTER, 1.57)
    tank.run(1.0)
    assert tank.moved("torpedo_1")[1] < -0.6


def test_a_loaded_torpedo_that_meets_a_wall_stops_the_vehicle(tmp_path):
    x, tail, _ = VEHICLE.pose("torpedo_0_link", "base_link_ned").xyz
    wall = slab("wall", (0.4, 0.03, 2.0), (x, tail - 0.3, 0.5))
    robot = render_robot_scenario(VEHICLE, z=DEPTH, cameras=False)
    with filled(lambda domain: Workshop(domain), tmp_path, robot, wall) as tank:
        thrusters = tank.node.create_publisher(Float64MultiArray, "sim/thruster_setpoints", 10)
        tank.until(lambda: thrusters.get_subscription_count() > 0)
        tank.tell(thrusters, Float64MultiArray(data=FULL_AHEAD))
        tank.run(3.0)
        way = tank.place("vehicle")[1] - tank.start("vehicle")[1]
        assert -way == pytest.approx(0.3 - 0.015 - TORPEDO_LENGTH, abs=0.03)
        for torpedo in ("torpedo_0", "torpedo_1"):
            assert tank.moved(torpedo) == pytest.approx(np.zeros(3), abs=0.002)


def test_the_way_to_tube_1_is_past_tube_0(tank):
    tank.turn(SHOOTER, 1.57)
    tank.run(1.0)
    for torpedo in ("torpedo_0", "torpedo_1"):
        assert tank.moved(torpedo)[1] < -0.6, torpedo


@pytest.mark.parametrize("ball, angle", [(0, -0.785), (1, 0.785)])
def test_the_gate_drops_one_marker_and_holds_the_other(tank, ball, angle):
    tank.turn(GATE, angle)
    tank.run(1.0)
    aside, _, down = tank.moved(f"dropper_ball_{ball}")
    assert down > 0.4
    assert abs(aside) < 0.03, "the gate throws it aside"
    assert tank.moved(f"dropper_ball_{1 - ball}") == pytest.approx(np.zeros(3), abs=0.002)
    tank.turn(GATE, -angle)
    tank.run(1.0)
    assert tank.moved(f"dropper_ball_{1 - ball}")[2] > 0.4


@pytest.mark.parametrize("tank", [(name, 0.0) for name in TALL], ids=TALL, indirect=True)
def test_the_jaws_hold_what_they_close_on_until_they_open(tank):
    tank.turn(JAWS, 1.45, -1.45)
    tank.run(1.0)
    held = tank.moved("object")
    tank.run(2.0)
    assert tank.moved("object") == pytest.approx(held, abs=0.005), "it slips"
    assert tank.place("object")[2] < tank.start("object")[2] - 0.2, "it is still on the shelf"
    tank.turn(JAWS, 0.0, 0.0)
    tank.run(1.0)
    assert tank.moved("object")[2] > held[2] + 0.1, "it does not let go"


def test_the_jaws_do_not_hold_what_is_beside_them(tank):
    tank.turn(JAWS, 1.45, -1.45)
    tank.run(3.0)
    assert tank.place("object") == pytest.approx(tank.start("object"), abs=0.02)
