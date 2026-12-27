"""Records the stack with `ros2 bag record`, one bag per run, and keeps it from filling the disk.

    ros2 run sub_bringup recorder --ros-args -r __ns:=/marlin_v3 -p bag_dir:=bags -p record:=true

It writes a bag while its parameter `record` is true, which can be set at any time. The kill that
ends a run finishes the bag, and the next one begins: a bag is one run with the wait before it. An
empty file `released` in it says that it holds a run, and not only a wait. Every new bag needs 10 GB
free, and recording ends at 5 GB: a full disk ends a bag without a word, and stops the next launch.
Nothing is ever deleted.
"""

import ctypes
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import rclpy
from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import DiagnosticStatusWrapper, Updater
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from sub_bringup import workspace

GB = 1e9
START_FREE, KEEP_FREE = 10.0 * GB, 5.0 * GB  # the disk's, to start a bag and to end one
# The rate is measured over this long [s]
RATE_WINDOW = 10.0
LIBC, PR_SET_PDEATHSIG = ctypes.CDLL(None), 1
LATCHED = QoSProfile(depth=10, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)


def new_folder(directory: Path, label: str, now: datetime) -> Path:
    """Not one that is there: without a battery for the clock, two boots can start at the same time."""
    base = directory / "_".join(filter(None, (f"{now:%Y-%m-%d_%H-%M-%S}", label)))
    folder, count = base, 1
    while folder.exists():
        count += 1
        folder = base.with_name(f"{base.name}_{count}")
    return folder


class Recorder(Node):
    def __init__(self):
        super().__init__("recorder")

        def fixed(name: str, default):
            return self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value

        self.directory = Path(fixed("bag_dir", "bags")).expanduser().absolute()
        self.label = fixed("label", "")
        # Regexes matched against topic name endings
        self.exclude = [topic for topic in fixed("exclude", [""]) if topic]
        self.custom_data = [pair for pair in fixed("custom_data", [""]) if pair]
        self.storage_config = fixed("storage_config", "")
        # Its bag is stamped by /clock. This node itself needs no clock, which at 100 Hz would
        # be most of its work.
        self.sim = fixed("sim", False)
        self.declare_parameter("record", False)
        self.declare_parameter("problem", "")

        self.process: subprocess.Popen | None = None
        self.bag: Path | None = None
        self.retry_at = 0.0
        self.changes = ""  # what was not committed, to go into the bag
        self.sizes: list[tuple[float, int]] = []  # of the bag, lately
        self.released = False  # by the kill switch

        self.create_subscription(Bool, "kill_switch", self._on_kill_switch, LATCHED)
        # The disk fills by the wall clock, also in the simulator.
        self.create_timer(1.0, self.step, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.diagnostics = Updater(self, period=2.0)
        self.diagnostics.setHardwareID(self.get_namespace().strip("/"))
        self.diagnostics.add("bag", self._diagnose)
        self.step()
        # Runs before whoever sets `record` is answered, so that `problem` is right by then
        self.add_post_set_parameters_callback(self._on_change)

    @property
    def problem(self) -> str:
        """Why it does not record although it should: a parameter, for whoever set `record`."""
        return self.get_parameter("problem").value

    @problem.setter
    def problem(self, why: str) -> None:
        if why != self.problem:
            self.set_parameters([Parameter("problem", value=why)])

    def _on_change(self, parameters: list[Parameter]) -> None:
        if any(parameter.name == "record" for parameter in parameters):
            self.problem, self.retry_at = "", 0.0
            self.step()

    def _on_kill_switch(self, msg: Bool) -> None:
        if self.released and msg.data and self.process is not None:
            self.get_logger().info(self.stop())
        self.released = not msg.data

    # The bag

    def step(self) -> None:
        now = time.monotonic()
        wanted = self.get_parameter("record").value
        if self.process is not None:
            if self.process.poll() is not None:
                self.problem = f"ros2 bag record ended by itself, with {self.process.returncode}"
                self.get_logger().error(f"{self.problem}: starting another bag")
                self.process = None
                self.retry_at = now + 5.0
            elif not wanted:
                self.get_logger().info(self.stop())
            elif self._free() < KEEP_FREE:
                self.problem = f"stopped with {self._free() / GB:.1f} GB free: delete old bags"
                self.get_logger().error(f"{self.problem}. {self.stop()}")
        elif wanted and now >= self.retry_at:
            self.start()
        if self.process is not None:
            self.sizes.append((now, self._size()))
            self.sizes = [s for s in self.sizes if s[0] >= now - RATE_WINDOW]
            if self.changes and self.bag.exists():  # which ros2 bag insists on making
                self._write("changes.diff", self.changes)
                self.changes = ""

    def start(self) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:  # no disk at bag_dir
            self._cannot(f"no bag folder: {error}")
            return
        if self._free() < START_FREE:
            problem = (
                f"not recording: {self._free() / GB:.1f} GB free, a bag needs {START_FREE / GB:.0f}"
            )
            if problem != self.problem:
                self.get_logger().error(
                    f"{problem}. Delete old ones: {workspace.task('bags prune')}"
                )
            self.problem = problem
            return
        self.bag = new_folder(self.directory, self.label, datetime.now())
        try:
            self.process = subprocess.Popen(
                self.command(self.bag),
                stdin=subprocess.DEVNULL,
                # So that a Ctrl-C reaches only this process, which then lets it finish the bag; but
                # if this one dies, it ends too. SIGTERM: a second SIGINT would break off its
                # finishing.
                start_new_session=True,
                preexec_fn=_end_with_parent,
            )
        except OSError as error:
            self._cannot(f"cannot start ros2 bag: {error}")
            return
        self.problem, self.sizes = "", []
        self.changes = workspace.changes(workspace.root())
        self.get_logger().info(f"Recording to {self.bag}")

    def command(self, bag: Path) -> list[str]:
        version = workspace.describe(workspace.root())
        custom_data = [*self.custom_data]
        if version:
            custom_data.append(f"commit={version}")
        # fmt: off
        command = [
            "ros2", "bag", "record", "--all-topics",
            "--exclude-regex", rf"/({'|'.join(('compressedDepth', 'theora', 'zstd', *self.exclude))})$",
            "--output", str(bag),
            "--storage", "mcap",
            "--disable-keyboard-controls",
            "--log-level", "warn",
        ]
        # fmt: on
        if self.storage_config:
            command += ["--storage-config-file", self.storage_config]
        if self.sim:
            command.append("--use-sim-time")
        if custom_data:
            command += ["--custom-data", *custom_data]
        return command

    def stop(self) -> str:
        """Waits until the bag is finished: its index and metadata are written last."""
        if self.process is None:
            return "Not recording"
        if self.released and self.bag.exists():
            self._write("released", "")
        self.process.terminate()
        try:
            self.process.wait(timeout=8.0)
            said = f"Finished {self.bag}"
        except subprocess.TimeoutExpired:
            self.process.kill()
            said = f"{self.bag} was not finished: ros2 bag reindex mends it"
        self.process, self.sizes = None, []
        return said

    def _cannot(self, problem: str) -> None:
        self.problem, self.retry_at = problem, time.monotonic() + 5.0
        self.get_logger().error(problem, throttle_duration_sec=60.0)

    def _write(self, name: str, text: str) -> None:
        """A file of the bag. Its failure is no reason to end the recording."""
        try:
            (self.bag / name).write_text(text)
        except OSError as error:
            self.get_logger().error(f"{name} is not in the bag: {error}")

    def _free(self) -> int:
        return shutil.disk_usage(self.directory).free

    def _size(self) -> int:
        try:
            return sum(file.stat().st_size for file in self.bag.iterdir())
        except OSError:  # not there yet
            return 0

    def _diagnose(self, stat: DiagnosticStatusWrapper) -> DiagnosticStatusWrapper:
        rate = 0.0
        if len(self.sizes) > 1:
            (before, small), (now, large) = self.sizes[0], self.sizes[-1]
            rate = max(0.0, (large - small) / (now - before))
        if self.process is not None:
            stat.summary(DiagnosticStatus.OK, f"recording to {self.bag.name}")
        elif self.get_parameter("record").value:
            stat.summary(DiagnosticStatus.ERROR, self.problem or "not recording yet")
        else:
            stat.summary(DiagnosticStatus.WARN, "not recording: record is false")
        stat.add("bytes", str(self._size() if self.bag else 0))
        stat.add("bytes_per_second", f"{rate:.0f}")
        return stat


def _end_with_parent() -> None:
    LIBC.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


def main(args=None) -> None:
    os.nice(5)  # the controller's nodes come first; `ros2 bag record` inherits it
    rclpy.init(args=args)
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # launch asks again after 5 s, while the bag may still be written.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print(node.stop(), flush=True)  # the logger went with the context
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
