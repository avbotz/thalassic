"""Records the stack with `ros2 bag record`, and keeps it from filling the disk.

    ros2 run sub_bringup recorder --ros-args -r __ns:=/marlin_v3 -p bag_dir:=bags

It starts and stops with its parameter `record`, which run_config sets, so a run can be recorded
without a restart of the stack. A new bag needs 10 GB free, and recording ends at 5 GB: a full disk
ends a bag without a word, and stops the next launch. Nothing is ever deleted.

The bag is split at each release and each kill, so that one run can be copied by itself
(scripts/bags.py), and every `split_minutes` in between. `runs.txt` in the bag says which files hold
which run. The latched topics that a file needs to be read alone, /tf_static and the robot's
description, are published again after each split.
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
from rosbag2_interfaces.msg import WriteSplitEvent
from rosbag2_interfaces.srv import SplitBagfile
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage

from sub_bringup import workspace
from sub_bringup.run_config import NODES
from sub_mission_interfaces.msg import MissionStatus

GB = 1e9
# The rate is measured over this long [s]
RATE_WINDOW = 10.0
# ros2 bag tells of a split within this [s]
SPLIT_TOLD = 5.0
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


class Runs:
    """What the kill switch does to a run: sub_control starts one at each release after a kill, and
    every kill ends it."""

    def __init__(self):
        self.killed: bool | None = None
        self.running = False

    def switched(self, killed: bool) -> str:
        """Says "released" when a run starts, and "killed" when it ends."""
        was_killed, self.killed = self.killed, killed
        if killed and self.running:
            self.running = False
            return "killed"
        if was_killed and not killed:
            self.running = True
            return "released"
        return ""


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
        # Its bag is one run, stamped by /clock. This node itself needs no clock, which at 100 Hz would
        # be most of its work.
        self.sim = fixed("sim", False)
        # 0: one file, whatever happens
        self.split_minutes = fixed("split_minutes", 0.0 if self.sim else 5.0)
        self.start_free = fixed("start_free_gb", 10.0) * GB
        self.keep_free = fixed("keep_free_gb", 5.0) * GB
        if self.keep_free >= self.start_free:
            raise ValueError("start_free_gb must be more than keep_free_gb, or bags start and stop")
        self.declare_parameter("record", True)
        self.declare_parameter("problem", "")

        self.process: subprocess.Popen | None = None
        self.bag: Path | None = None
        self.retry_at = 0.0
        self.changes = ""  # what was not committed, to go into the bag
        self.sizes: list[tuple[float, int]] = []  # of the bag, lately
        self.runs = Runs()
        # Splits asked for: what they mark, when, and that by time.monotonic()
        self.marks: list[tuple[str, datetime, float]] = []
        # The run's, and the next release's if somebody says so, by mission/status
        self.mission = self.next_mission = ""
        self.static_transforms = {}
        self.description: String | None = None

        namespace = self.get_namespace().strip("/")
        self.bag_node = f"{namespace or 'thalassic'}_bag"
        self.create_subscription(Bool, "kill_switch", self._on_kill_switch, LATCHED)
        self.create_subscription(MissionStatus, "mission/status", self._on_mission_status, LATCHED)
        if self.split_minutes > 0.0:
            self.splitter = self.create_client(SplitBagfile, f"/{self.bag_node}/split_bagfile")
            self.create_subscription(WriteSplitEvent, "/events/write_split", self._on_split, 10)
            self.create_subscription(TFMessage, "/tf_static", self._on_static_transforms, LATCHED)
            self.create_subscription(String, "robot_description", self._on_description, LATCHED)
            self.static_publisher = self.create_publisher(TFMessage, "/tf_static", LATCHED)
            self.description_publisher = self.create_publisher(String, "robot_description", LATCHED)
        # The disk fills by the wall clock, also in the simulator.
        self.create_timer(1.0, self.step, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.diagnostics = Updater(self, period=2.0)
        self.diagnostics.setHardwareID(namespace)
        self.diagnostics.add("bag", self._diagnose)
        self.step()
        # Before run_config gets its answer, and then asks how it went
        self.add_post_set_parameters_callback(self._on_change)

    @property
    def problem(self) -> str:
        """Why it does not record although it should: a parameter, for run_config to read."""
        return self.get_parameter("problem").value

    @problem.setter
    def problem(self, why: str) -> None:
        if why != self.problem:
            self.set_parameters([Parameter("problem", value=why)])

    def _on_change(self, parameters: list[Parameter]) -> None:
        if any(parameter.name == "record" for parameter in parameters):
            self.problem, self.retry_at = "", 0.0
            self.step()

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
            elif self._free() < self.keep_free:
                self.problem = f"stopped with {self._free() / GB:.1f} GB free: delete old bags"
                self.get_logger().error(f"{self.problem}. {self.stop()}")
        elif wanted and now >= self.retry_at:
            self.start()
        if self.process is not None:
            self.sizes.append((now, self._size()))
            self.sizes = [s for s in self.sizes if s[0] >= now - RATE_WINDOW]
            if self.marks:
                self._await_split(now - self.marks[0][2])
            if self.changes and self.bag.exists():  # which ros2 bag insists on making
                self._write("changes.diff", self.changes)
                self.changes = ""

    def start(self) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:  # no disk at bag_dir
            self._cannot(f"no bag folder: {error}")
            return
        if self._free() < self.start_free:
            problem = f"not recording: {self._free() / GB:.1f} GB free, a bag needs {self.start_free / GB:.0f}"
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
        self.problem, self.sizes, self.marks = "", [], []
        self.changes = workspace.changes(workspace.root())
        self.get_logger().info(f"Recording to {self.bag}")

    def command(self, bag: Path) -> list[str]:
        version = workspace.describe(workspace.root())
        # run_config changes these while a bag is written: runs.txt has what each run took.
        changing = {argument for takes in NODES.values() for argument in takes}
        custom_data = [
            f"launched_{pair}" if pair.partition("=")[0] in changing else pair
            for pair in self.custom_data
        ]
        if version:
            custom_data.append(f"commit={version}")
        # fmt: off
        command = [
            "ros2", "bag", "record", "--all-topics",
            "--exclude-regex", rf"/({'|'.join(('compressedDepth', 'theora', 'zstd', *self.exclude))})$",
            "--output", str(bag),
            "--storage", "mcap",
            "--node-name", self.bag_node,
            "--max-bag-duration", str(round(self.split_minutes * 60)),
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
        """At the end of a file of the bag. Its failure is no reason to end the recording."""
        try:
            with (self.bag / name).open("a") as file:
                file.write(text)
        except OSError as error:
            self.get_logger().error(f"{name} is not in the bag: {error}")

    def _free(self) -> int:
        return shutil.disk_usage(self.directory).free

    def _size(self) -> int:
        try:
            return sum(file.stat().st_size for file in self.bag.iterdir())
        except OSError:  # not there yet
            return 0

    # Its runs

    def _on_kill_switch(self, msg: Bool) -> None:
        if mark := self.runs.switched(msg.data):
            if mark == "released":
                self.mission = self.next_mission
            self._split(mark)

    def _on_mission_status(self, msg: MissionStatus) -> None:
        name = f"{msg.mission} {msg.role}" if msg.mission else "no mission"
        # sub_mission_restart waits for the next release also while a mission runs.
        if msg.state == MissionStatus.WAITING:
            self.next_mission = name
        else:
            self.mission, self.next_mission = name, ""

    def _split(self, mark: str) -> None:
        if self.split_minutes <= 0.0:
            return
        if self.process is None:
            if mark == "released":
                self.get_logger().warn("This run is not recorded")
            return
        self.marks.append((mark, datetime.now(), time.monotonic()))
        if self.splitter.service_is_ready():
            self.splitter.call_async(SplitBagfile.Request())
        else:
            self.get_logger().warn(f"The bag is not split where the vehicle was {mark}")

    def _await_split(self, waited: float) -> None:
        """`waited` [s] for the first of the marks."""
        if waited > SPLIT_TOLD:
            # It was not told, or there was none: the last file is the one that was opened.
            if files := sorted(self.bag.glob("*.mcap"), key=_number):
                self._mark(files[-1], files[-2:][0])
        elif waited > 1.0 and self.splitter.service_is_ready():
            # ros2 bag ignores it while it is still opening the bag.
            self.splitter.call_async(SplitBagfile.Request())

    def _mark(self, opened: Path, closed: Path) -> None:
        mark, when, _ = self.marks.pop(0)
        # At its release its mission may not be known yet: then the kill's line has it, or if the
        # mission never began, what it waited to be.
        mission = self.mission or (self.next_mission if mark == "killed" else "")
        # A run ends with the file that was closed for it.
        file = opened if mark == "released" else closed
        self._write("runs.txt", f"{mark}\t{when:%Y-%m-%d %H:%M:%S}\t{file.name}\t{mission}\n")

    def _on_split(self, event: WriteSplitEvent) -> None:
        opened, closed = Path(event.opened_file), Path(event.closed_file)
        if self.bag is None or opened.parent != self.bag:
            return  # another stack's
        if self.marks:
            self._mark(opened, closed)
        if self.static_transforms:
            self.static_publisher.publish(
                TFMessage(transforms=list(self.static_transforms.values()))
            )
        if self.description:
            self.description_publisher.publish(self.description)

    def _on_static_transforms(self, msg: TFMessage) -> None:
        self.static_transforms |= {
            transform.child_frame_id: transform for transform in msg.transforms
        }

    def _on_description(self, msg: String) -> None:
        self.description = msg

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


def _number(file: Path) -> int:
    """<bag>_12.mcap is the bag's 13th."""
    return int(file.stem.rpartition("_")[2])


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
