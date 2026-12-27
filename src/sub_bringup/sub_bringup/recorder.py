"""Records with `ros2 bag record` while the parameter `record` is true, a bag for each run.

    ros2 param set /marlin_v3/recorder record true

The kill that ends a run closes its bag, and the next one begins. An empty file `released` marks the
bags that hold a run, and not only a wait, for `bags fetch`. Recording ends when the disk is nearly
full: a full one would also stop the next launch.
"""

import os
import shutil
import signal
import subprocess
from datetime import datetime
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_path
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper, Updater
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from sub_bringup import version

WORKSPACE = Path(os.environ["PIXI_PROJECT_ROOT"])
BAGS = WORKSPACE / "bags"
STORAGE_CONFIG = get_package_share_path("sub_bringup") / "config" / "mcap_writer.yaml"
MIN_FREE_DISK = 5e9  # [bytes]
CLOSING_TIME = 8.0  # [s] for a bag's index; launch kills this node 10 s after a Ctrl-C


class Recorder(Node):
    def __init__(self):
        super().__init__("recorder")
        self.declare_parameter("record", False)
        BAGS.mkdir(exist_ok=True)
        self.exclude_regex = self.declare_parameter("exclude_regex", "").value
        self.process: subprocess.Popen | None = None
        self.bag = Path()
        self.changes = ""  # that are not in the commit
        self.killed = True

        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, "kill_switch", self._on_kill_switch, latched)
        self.create_timer(1.0, self._update)
        self.diagnostics = Updater(self, period=2.0)
        self.diagnostics.setHardwareID("disk")
        self.diagnostics.add("bag", self._diagnose)

    @property
    def is_recording(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @property
    def is_disk_full(self) -> bool:
        return shutil.disk_usage(BAGS).free < MIN_FREE_DISK

    def _on_kill_switch(self, msg: Bool) -> None:
        if msg.data and not self.killed:
            self.stop()  # _update() starts the next one
        self.killed = msg.data  # after stop(), which marks a bag that ends in a run

    def _update(self) -> None:
        should_record = self.get_parameter("record").value and not self.is_disk_full
        if should_record and not self.is_recording:
            self._start()
        elif not should_record and self.is_recording:
            self.stop()

    def _start(self) -> None:
        simulated = self.get_parameter("use_sim_time").value
        name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
        self.bag = BAGS / (f"{name}_sim" if simulated else name)
        self.changes = version.changes(WORKSPACE)
        self.get_logger().info(f"Recording to {self.bag}")
        # fmt: off
        self.process = subprocess.Popen([
            "setpriv", "--pdeathsig", "TERM",  # it must not outlive this node
            "ros2", "bag", "record", "--all-topics",
            "--exclude-regex", self.exclude_regex,
            "--output", str(self.bag),
            "--storage-config-file", str(STORAGE_CONFIG),
            "--custom-data", f"version={version.describe(WORKSPACE)}",
            "--disable-keyboard-controls",
            *(["--use-sim-time"] if simulated else []),
        ], start_new_session=True)  # so that a Ctrl-C reaches it once, from stop()
        # fmt: on

    def stop(self) -> None:
        if not self.is_recording:
            return
        self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(CLOSING_TIME)
        except subprocess.TimeoutExpired:  # ROS processes hang at their exit now and then
            self.get_logger().error(f"{self.bag} may need `ros2 bag reindex`")
            self.process.kill()
            self.process.wait()
        if self.bag.exists():  # else it was stopped before it had made its folder
            (self.bag / "changes.diff").write_text(self.changes)
            if not self.killed:
                (self.bag / "released").touch()

    def _diagnose(self, status: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
        if self.is_recording:
            status.summary(DiagnosticStatus.OK, f"recording to {self.bag.name}")
        elif self.is_disk_full:
            status.summary(DiagnosticStatus.ERROR, "the disk is nearly full")
        elif self.get_parameter("record").value:
            status.summary(DiagnosticStatus.ERROR, "ros2 bag record does not run")
        else:
            status.summary(DiagnosticStatus.WARN, "not recording: the parameter record is false")
        return status


def main() -> None:
    rclpy.init()
    recorder = Recorder()
    try:
        rclpy.spin(recorder)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # launch passes on a Ctrl-C that has reached this process already.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        recorder.stop()


if __name__ == "__main__":
    main()
