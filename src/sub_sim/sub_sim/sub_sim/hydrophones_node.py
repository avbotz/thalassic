"""sim_hydrophones: what a hydrophone array on the vehicle would hear of the pingers.

As raw samples for sub_acoustics' detector (hydrophones/samples), or for whole missions, at next to
no cost, as the pings that detector would report (acoustics/ping). The course's own pinger is the
one that sim/pinger names; each neighbouring course has one going as well, at its section's
frequency and time.
"""

from __future__ import annotations

from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

from sub_acoustics.ros import block_message, ping_message
from sub_acoustics.simulate import SECTIONS, SQUARE, Bearings, Hydrophones, Pinger
from sub_acoustics_interfaces.msg import HydrophoneBlock, Ping
from sub_description.game import load_game
from sub_description.vehicle import load_vehicle
from sub_sim.ros import LATCHED, seconds, spin, transform
from sub_sim.truth import Truth

BLOCK_PERIOD = 0.035  # [s] every second sample of sim/odometry


class SimHydrophones(Node):
    """Keeps time by the stamps on sim/odometry, which saves it from following /clock."""

    def __init__(self):
        super().__init__("sim_hydrophones")
        self._truth = Truth.load(self.declare_parameter("truth_file", "").value)
        self._height = load_game(self._truth.game).pinger["height"]
        vehicle = load_vehicle(self.declare_parameter("robot_name", "marlin_v3").value)
        samples = self.declare_parameter("samples", True).value  # else pings
        # A vehicle without an array gets one at base_link
        device = vehicle.devices.get("hydrophones")
        self._frame = device.frame if device else vehicle.frame("base_link")
        positions = device.positions if device else SQUARE
        mount = vehicle.pose(self._frame.removeprefix(f"{vehicle.name}/"), "base_link_ned")
        self._mount = mount.M

        seed = self._truth.seed or 0
        self._pinger = self._pinger_of(self._truth.area, self._truth.pinger)
        if samples:
            areas = {prop.area for prop in self._truth.props} - {self._truth.area}
            others = [
                self._pinger_of(area, task)
                for area in sorted(areas)
                for task in list(self._truth.pinger_poses(area))[:1]
            ]
            self._array = Hydrophones(positions, [self._pinger, *others], seed=seed)
            self._pub = self.create_publisher(HydrophoneBlock, "hydrophones/samples", 10)
        else:
            self._array = Bearings(self._pinger, seed=seed)
            self._pub = self.create_publisher(Ping, "acoustics/ping", 10)
        self._listened_at = 0.0
        self.create_subscription(String, "sim/pinger", self._on_pinger, LATCHED)
        self.create_subscription(Odometry, "sim/odometry", self._on_odometry, 50)

    def _pinger_of(self, area: str, task: str) -> Pinger:
        """The one at a task of an area, silent if `task` is off."""
        frequency, offset = SECTIONS[area[0]]
        return Pinger(self._place(area, task), frequency, offset)

    def _place(self, area: str, task: str) -> tuple[float, float, float] | None:
        """In the simulator's world, as sub_acoustics.simulate takes it."""
        pose = self._truth.pinger_poses(area).get(task)
        if pose is None:
            return None
        x, y, z = pose.xyz
        return x, -y, -z - self._height

    def _on_pinger(self, msg: String) -> None:
        self._pinger.position = self._place(self._truth.area, msg.data)

    def _on_odometry(self, msg: Odometry) -> None:
        now = seconds(msg.header.stamp)
        if now - self._listened_at < BLOCK_PERIOD:
            return
        self._listened_at = now
        array = transform(msg.pose.pose).M @ self._mount
        if isinstance(self._array, Bearings):
            for ping in self._array.hear(now, array[:3, 3], array[:3, :3]):
                self._pub.publish(ping_message(ping, self._frame))
        elif (block := self._array.record(now, array[:3, 3], array[:3, :3])) is not None:
            self._pub.publish(block_message(block, self._frame))


def main():
    spin(SimHydrophones)


if __name__ == "__main__":
    main()
