"""The file `released` marks a bag that holds a run, for `bags fetch`."""

import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper, Updater
from rclpy.node import Node
from std_msgs.msg import Bool

from sub_bringup import version
from sub_common.node import LATCHED, spin

WORKSPACE = Path(os.environ["PIXI_PROJECT_ROOT"])
BAGS = WORKSPACE / "bags"
RECORD_BAG = Path(get_package_prefix("sub_bringup")) / "lib/sub_bringup/record_bag"
MIN_FREE_DISK = 5e9  # [bytes]
CLOSING_TIME = 8.0  # [s], less than the 10 s after which launch kills this node


class Recorder(Node):
    def __init__(self):
        super().__init__("recorder")
        self.declare_parameter("record", False)
        BAGS.mkdir(exist_ok=True)
        self.exclude_regex = self.declare_parameter("exclude_regex", "").value
        self.process: subprocess.Popen | None = None
        self.bag = Path()
        self.uncommitted = ""
        self.killed = True

        self.create_subscription(Bool, "kill_switch", self._on_kill_switch, LATCHED)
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
            self.stop()
        self.killed = msg.data  # after stop(), which marks a bag that ends in a run

    def _update(self) -> None:
        should_record = self.get_parameter("record").value and not self.is_disk_full
        if should_record and not self.is_recording:
            self._start()
        elif not should_record:
            self.stop()

    def _start(self) -> None:
        simulated = self.get_parameter("use_sim_time").value
        name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
        self.bag = BAGS / (f"{name}_sim" if simulated else name)
        self.uncommitted = version.changes(WORKSPACE)
        self.get_logger().info(f"Recording to {self.bag}")
        command = [RECORD_BAG, self.bag, f"--version={version.describe(WORKSPACE)}"]
        command += [f"--exclude-regex={self.exclude_regex}"]
        command += ["--use-sim-time"] if simulated else []
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, start_new_session=True)

    def stop(self) -> None:
        if not self.is_recording:
            return
        self.process.stdin.close()
        try:
            self.process.wait(CLOSING_TIME)
        except subprocess.TimeoutExpired:
            self.get_logger().error(f"{self.bag} may need `ros2 bag reindex`")
            self.process.kill()
            self.process.wait()
        if self.bag.exists():
            (self.bag / "changes.diff").write_text(self.uncommitted)
            if not self.killed:
                (self.bag / "released").touch()

    def destroy_node(self) -> None:
        self.stop()
        super().destroy_node()

    def _diagnose(self, status: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
        if self.is_recording:
            status.summary(DiagnosticStatus.OK, f"recording to {self.bag.name}")
        elif self.is_disk_full:
            status.summary(DiagnosticStatus.ERROR, "the disk is nearly full")
        elif self.get_parameter("record").value:
            status.summary(DiagnosticStatus.ERROR, "record_bag does not run")
        else:
            status.summary(DiagnosticStatus.WARN, "not recording: the parameter record is false")
        return status


def main() -> None:
    spin(Recorder)


if __name__ == "__main__":
    main()
