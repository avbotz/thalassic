"""The pingers: what a hydrophone array hears of the one that is on, and how the team lead has
another one switched on."""

import math
from dataclasses import replace

import numpy as np
import pytest
from pilot import Pilot
from rclpy.parameter import Parameter
from std_msgs.msg import String
from topics import LATCHED

from sub_acoustics.array import Array
from sub_acoustics.detector import Detector
from sub_acoustics.ros import block
from sub_acoustics.simulate import SECTIONS, SQUARE
from sub_acoustics_interfaces.msg import HydrophoneBlock, Ping
from sub_sim.hydrophones_node import SimHydrophones
from sub_sim.randomize_locs import nominal_truth
from sub_sim.referee_node import SimReferee
from sub_sim.truth import at

FREQUENCY = SECTIONS["D"][0]


@pytest.mark.parametrize("samples", [False, True])
def test_the_pinger_that_is_on_is_heard_from_where_it_is(world, samples):
    truth = replace(nominal_truth("D1"), pinger="torpedo_board", seed=1)
    pilot = Pilot(None, truth, dt=0.02 if samples else 0.04)
    pilot.judge = world(SimHydrophones, pilot.truth, samples=samples)
    topic, kind = ("hydrophones/samples", HydrophoneBlock) if samples else ("acoustics/ping", Ping)
    heard = pilot.judge.hear(kind, topic, 100)
    pilot.jump(at(17.0, 0.0, -1.0, 0.7))

    def bearings(seconds: float) -> list[float]:
        heard.clear()
        pilot.wait(seconds)
        if not samples:
            return [math.atan2(ping.direction.y, ping.direction.x) for ping in heard]
        detector = Detector(Array(SQUARE), FREQUENCY)
        pings = [ping for message in heard for ping in detector.push(block(message))]
        return [math.atan2(*ping.direction[1::-1]) for ping in pings]

    def off(task: str) -> float:
        """Of the median ping [deg], which some that are far out do not spoil."""
        x, y, _ = (pilot.pose.inverse() @ pilot.truth.pinger_poses()[task]).xyz
        errors = [math.remainder(b - math.atan2(y, x), math.tau) for b in bearings(6.0)]
        assert len(errors) >= 3
        return abs(math.degrees(np.median(errors)))

    assert off("torpedo_board") < 15
    assert heard[0].header.frame_id == "marlin_v3/base_link"
    if not samples:
        assert heard[0].frequency == pytest.approx(FREQUENCY, abs=100)
        pilot.judge.say("sim/pinger", String(data="octagon"))
        pilot.wait(2.0)
        assert off("octagon") < 15
        pilot.judge.say("sim/pinger", String(data="off"))
        pilot.wait(2.0)
        assert bearings(3.0) == []


def test_the_team_lead_may_have_the_pinger_switched(world):
    """Which gives up the points of a random one; the next run has that one again."""
    truth = replace(nominal_truth("D1"), pinger="torpedo_board", random_pinger=True)
    pilot = Pilot(None, truth, dt=0.04)
    pilot.judge = world(SimReferee, truth)
    announced = pilot.judge.hear(String, "sim/pinger", LATCHED)
    pilot.release()

    def ask_for(pinger: str) -> bool:
        [result] = pilot.judge.under_test.set_parameters([Parameter("pinger", value=pinger)])
        pilot.wait(0.1)
        return result.successful

    assert not ask_for("gate")
    assert ask_for("octagon")
    assert announced[-1].data == pilot.judge.report()["pinger"] == "octagon"
    pilot.pass_gate()
    pilot.fire(*pilot.opening(pilot.role, "large"))
    pilot.surface(45.0)
    assert "pinger" not in pilot.judge.report()["tasks"]
    pilot.judge.kill_switch(pilot.time, True)
    pilot.release()
    assert announced[-1].data == "torpedo_board"
