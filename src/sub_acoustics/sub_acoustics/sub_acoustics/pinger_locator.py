"""Finds the pinger from its bearings: acoustics/ping, /tf and the tasks' places in vision/props in,
acoustics/props out, which is the prop `pinger` or nothing.

It keeps time by the stamps on /tf: to follow the simulator's /clock takes more than all it does."""

from __future__ import annotations

import time
from collections import Counter, deque

import numpy as np
import tf_transformations as tft
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper, Updater
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Range
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException

from sub_acoustics import ros
from sub_acoustics.detector import MIN_FIT
from sub_acoustics.locator import MIN_DEPTH, Estimate, Locator, Place, bearing
from sub_acoustics_interfaces.msg import Ping
from sub_control_interfaces.msg import PoseReset
from sub_description.floor import Floor
from sub_description.game import DEFAULT_GAME, load_game
from sub_description.node import spin
from sub_vision_interfaces.msg import PropArray

# [s] a ping's stamp may be away from the newest pose for odometry to reach it yet
MAX_POSE_WAIT = 0.5
PERIOD = 0.5  # [s] acoustics/props comes at least so often
# After a pose reset [s]: odometry around it mixes the two frames, and sub_vision's props are still
# in the old one until it has heard of it too
RESET_MARGIN, SETTLE = 0.1, 1.0
# [s] without a ping before saying so
SILENCE = 10.0


class PingerLocator(Node):
    def __init__(self):
        super().__init__("pinger_locator")
        game = load_game(self.declare_parameter("game", DEFAULT_GAME).value)
        tasks = game.pinger.get("at", ())
        if unknown := sorted(set(tasks) - set(game.prop_names())):
            raise ValueError(
                f"{game.name}: the pinger is at {', '.join(unknown)}, which is no prop"
            )
        self._locator = Locator(tasks)
        self._pinger: Estimate | None = None
        self._height = float(game.pinger["height"])  # [m] above the floor
        self._floor, self._pool_depth = Floor(), game.pool_depth
        self._mapped: set[str] = set()  # the tasks that are only on sub_vision's course map

        namespace = self.get_namespace().strip("/")
        self._odom_frame = f"{namespace}/odom" if namespace else "odom"
        self._tf = Buffer()
        self._now = self._published = -np.inf  # [s] the newest pose, and our newest message
        # Pings and their stamps, until odometry reaches those
        self._pending: deque[tuple[Time, Ping]] = deque(maxlen=20)
        self._started, self._reset = np.inf, -np.inf  # [s] the first pose, and odometry anew
        self._settled = 0.0  # [s] on time.monotonic(), sub_vision after that
        self._last_ping: float | None = None  # [s]
        self._azimuth = np.nan
        self._ignored: Counter[str] = Counter()

        latched = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._props_pub = self.create_publisher(PropArray, "acoustics/props", 10)
        self.create_subscription(TFMessage, "/tf_static", self._on_mounts, latched)
        self.create_subscription(TFMessage, "/tf", self._on_poses, 100)
        self.create_subscription(Ping, "acoustics/ping", self._on_ping, 10)
        self.create_subscription(PropArray, "vision/props", self._on_props, 1)
        self.create_subscription(Range, "altitude", self._on_altitude, qos_profile_sensor_data)
        self.create_subscription(PoseReset, "control/pose_reset", self._on_pose_reset, latched)

        self._diagnostics = Updater(self, period=2.0)
        self._diagnostics.setHardwareID("hydrophones")
        self._diagnostics.add("pinger", self._diagnose)

    @property
    def _floor_z(self) -> float:
        """In odom: by the pool's known depth until the DVL has measured it."""
        return -self._pool_depth if self._floor.z is None else self._floor.z

    def _on_mounts(self, message: TFMessage) -> None:
        for mount in message.transforms:
            self._tf.set_transform_static(mount, "")

    def _on_poses(self, message: TFMessage) -> None:
        for pose in message.transforms:
            self._tf.set_transform(pose, "")
            self._now = ros.seconds(pose.header.stamp)
        self._started = min(self._started, self._now)
        self._process_pending()
        if not self._published <= self._now < self._published + PERIOD:
            self._publish()

    def _on_altitude(self, message: Range) -> None:
        if not message.min_range <= message.range <= message.max_range:
            return
        try:
            dvl = self._tf.lookup_transform(self._odom_frame, message.header.frame_id, Time())
        except TransformException:
            return
        at, q = dvl.transform.translation, dvl.transform.rotation
        upright = 1.0 - 2.0 * (q.x**2 + q.y**2)
        self._floor.measure((at.x, at.y, at.z), upright, message.range)

    def _on_props(self, message: PropArray) -> None:
        if time.monotonic() < self._settled:
            return
        places, mapped = {}, set()
        for prop in message.props:
            if prop.name in self._locator.tasks:
                at = prop.pose.pose.position
                place = Place(
                    np.array([at.x, at.y]), np.reshape(prop.pose.covariance, (6, 6))[:2, :2]
                )
                if np.isfinite(place.position).all() and np.isfinite(place.covariance).all():
                    places[prop.name] = place
                    if not prop.times_seen:
                        mapped.add(prop.name)
        # A prop that was seen may be lost from sight for a moment, but a map is only given up
        if gone := self._mapped - places.keys():
            self._locator.forget(gone)
        self._mapped = mapped
        self._locator.see(places)

    def _on_pose_reset(self, message: PoseReset) -> None:
        self._reset = ros.seconds(message.header.stamp)
        self._settled = time.monotonic() + SETTLE
        if message.new_run:
            self._locator.reset()
        elif self._reset > self._started:  # it is latched: nothing here is from before an older one
            self._locator.rezero(message.x, message.y, message.yaw)
        self._publish()

    def _on_ping(self, message: Ping) -> None:
        self._pending.append((Time.from_msg(message.header.stamp), message))
        self._process_pending()

    def _process_pending(self) -> None:
        while self._pending:
            stamp, message = self._pending[0]
            known = self._tf.can_transform(self._odom_frame, message.header.frame_id, stamp)
            if not known and abs(self._now - stamp.nanoseconds * 1e-9) < MAX_POSE_WAIT:
                return
            self._pending.popleft()
            if why_not := self._hear(message, stamp) if known else "no pose":
                self._ignored[why_not] += 1
            else:
                self._publish()

    def _hear(self, message: Ping, stamp: Time) -> str:
        """Takes in one ping, or says why it is of no use."""
        if ros.seconds(message.header.stamp) < self._reset + RESET_MARGIN:
            return "from before the pose reset"
        if not message.fit >= MIN_FIT:
            return "not one wave"
        pose = self._tf.lookup_transform(self._odom_frame, message.header.frame_id, stamp).transform
        position = np.array([pose.translation.x, pose.translation.y, pose.translation.z])
        if position[2] > -MIN_DEPTH:
            return "near the surface"
        direction = np.array([message.direction.x, message.direction.y, message.direction.z])
        covariance = np.reshape(message.covariance, (3, 3))
        length = np.linalg.norm(direction)
        if not (0.5 < length < 2.0 and np.isfinite(covariance).all()):
            return "not a direction"
        q = pose.rotation
        rotation = tft.quaternion_matrix([q.x, q.y, q.z, q.w])[:3, :3]
        heard = bearing(
            direction / length, covariance, position, rotation, self._floor_z + self._height
        )
        self._locator.hear(heard, message.frequency)
        self._last_ping, self._azimuth = ros.seconds(message.header.stamp), heard.azimuth
        return ""

    def _publish(self) -> None:
        """The whole set, as vision/props: empty until the pinger is found."""
        self._pinger = self._locator.estimate()
        message = PropArray()
        if self._pinger is not None:
            z = self._floor_z + self._height
            message.props = [ros.prop_message(self._pinger, z, self._last_ping, self._odom_frame)]
        self._props_pub.publish(message)
        self._published = self._now

    def _diagnose(self, stat: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
        pinger, locator = self._pinger, self._locator
        likely, peak = locator.probabilities(), locator.peak()
        if pinger is None:
            stat.summary(DiagnosticStatus.OK, f"not found yet, after {locator.times_heard} pings")
        elif pinger.at is not None:
            stat.summary(DiagnosticStatus.OK, f"at {pinger.at}")
        else:
            x, y = pinger.place.position
            stat.summary(DiagnosticStatus.OK, f"at x {x:.1f}, y {y:.1f}, not known at which task")
        if self._last_ping is None or self._now - self._last_ping > SILENCE:
            stat.mergeSummary(DiagnosticStatus.WARN, f"no ping for over {SILENCE:.0f} s")

        stat.add("pings", str(locator.times_heard))
        if self._last_ping is not None:
            stat.add("last_ping_age_s", f"{self._now - self._last_ping:.1f}")
            stat.add("azimuth_in_odom_deg", f"{np.degrees(self._azimuth):.0f}")
        stat.add(
            "tasks", " ".join(f"{task} {p:.2f}" for task, p in likely.items()) or "places unknown"
        )
        if peak is not None:
            place, mass = peak
            stat.add("grid", "x {:.1f}, y {:.1f}: {:.2f}".format(*place.position, mass))
        stat.add("floor_z", f"{self._floor_z:.2f}")
        stat.add("not_used", "; ".join(f"{n} {why}" for why, n in self._ignored.items()))
        return stat


def main(args=None):
    spin(PingerLocator, args)


if __name__ == "__main__":
    main()
