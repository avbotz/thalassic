"""What the octagon's objects are worth to a vehicle with a gripper, by the handbook."""

import numpy as np
import pytest
from pilot import GAME, VEHICLE, Pilot

from sub_sim.randomize_locs import nominal_truth
from sub_sim.referee import Referee
from sub_sim.truth import at

P = GAME.points
GRASP = VEHICLE.pose("grasp_link").xyz
FROM_GRASP = at(*(-distance for distance in GRASP))


class Gripper(Pilot):
    """SURVEY's, past the gate."""

    def __init__(self):
        truth = nominal_truth("D1")
        super().__init__(Referee(truth, GAME, VEHICLE, "SURVEY", gate_passed=True), truth)
        self.objects = {p.name: np.array(p.pose.xyz) for p in truth.of("object")}
        self.held = None
        self.wait(1.5)
        self.release()

    def tick(self, pose):
        super().tick(pose)
        if self.held:
            self.objects[self.held] = np.array((pose @ at(*GRASP)).xyz)
        for name, place in self.objects.items():
            self.judge.object(name, self.time, place)

    def deliver(self, name: str, role: str) -> None:
        """From the table over the surface to a basket."""
        self.jump(at(*self.objects[name]) @ FROM_GRASP)
        self.held = name
        self.surface(45.0)
        basket = self.props[f"basket_{role}"]
        self.jump(basket @ at(0.0, 0.0, 0.1) @ FROM_GRASP)
        self.held = None
        self.wait(0.3)
        self.objects[name] = np.array((basket @ at(0.0, 0.0, -0.1)).xyz)
        self.wait(1.5)

    def turn(self, degrees: float) -> None:
        self.jump(self.props["octagon"] @ at(0.0, 0.0, -1.0))
        self.spin(yaw=degrees)
        self.wait(1.7)

    def earned(self) -> float:
        return self.judge.report()["tasks"].get("octagon", 0.0)


CARRIED = P["octagon_with_object"] + P["octagon_drop_object"]


@pytest.mark.parametrize(
    "delivered, pictures, turned, turns",
    [
        ({"plug": "SURVEY"}, ("hammer_and_wrench", "compass"), 360, P["basket_turns"]),
        (
            dict.fromkeys(("pill", "nut_bolt"), "SEARCH"),
            ("compass", "hammer_and_wrench"),
            -360,
            P["basket_turns_close"],
        ),
    ],
)
def test_objects_in_the_baskets(delivered, pictures, turned, turns):
    """The turns are to tell how many there are, and so is the picture that it surfaces before: the
    second of `pictures`, as the first is only the role's."""
    gripper = Gripper()
    gripper.turn(360)
    assert gripper.earned() == 0.0
    expected = P["octagon_surface"] + turns
    for name, role in delivered.items():
        gripper.deliver(name, role)
        own = GAME.role_of[name] == role
        expected += CARRIED + P["basket_correct" if own else "basket_any"]
    gripper.turn(turned)
    assert gripper.earned() == expected
    gripper.look_at(pictures[0])
    assert gripper.earned() == expected + P["octagon_image_role"]
    gripper.look_at(pictures[1])
    assert gripper.earned() == expected + P["octagon_image_correct"]
