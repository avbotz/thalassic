"""A pretend vehicle for preflight and run_config, which look at it as they do at the real one: its
nodes' topics, parameters and services, its computer's files and commands, and its workspace. All is
well with it, some of it only just, until a test changes something."""

import hashlib
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistWithCovarianceStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import parameter_dict_from_yaml_file, parameter_value_to_python
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from sub_bringup import host
from sub_control_interfaces.msg import ControllerStatus, Error, ThrusterCommand
from sub_description.vehicle import load_vehicle
from sub_mission_interfaces.msg import MissionStatus
from sub_vision_interfaces.msg import PropArray

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
ROBOT = "/marlin_v3"
CAMERAS = ("front_camera", "down_camera")
LATCHED = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
HOUR = 3600.0
SIM_TIME = 100.0  # [s] of the simulator's clock when it is met

CHRONY = (
    "C0A80501,192.168.5.1,3,1797998697.6,{off},-0.003,0.002,-11.3,-0.1,1.6,0.1,0.006,64.4,Normal"
)


@dataclass
class Stream:
    """What a node sends. `late`: how far its stamps are behind the clock, `held`: for how long at
    the start of each second nothing is sent, and then all that was due [s]."""

    node: str
    kind: type
    rate: float  # [Hz], 0 for nothing
    late: float = 0.0
    held: float = 0.0

    def due(self, count: int) -> float:
        """The `count`th message, in seconds from the start."""
        t = count / self.rate + (0.002 if count % 2 else 0.0)
        return max(t, math.floor(t) + self.held)


@dataclass
class Lens:
    """What a camera's CameraInfo says."""

    focal: float  # [px]
    width: int
    height: int


def report(level=DiagnosticStatus.OK, message="", **values) -> DiagnosticStatus:
    pairs = [KeyValue(key=key, value=str(value)) for key, value in values.items()]
    return DiagnosticStatus(level=level, message=message, values=pairs)


def in_file(name: str) -> dict:
    """What one of sub_control's settings files has."""
    path = PACKAGE / "config" / "control" / name
    parameters = parameter_dict_from_yaml_file(str(path), use_wildcard=True)
    return {name: parameter_value_to_python(p.value) for name, p in parameters.items()}


@dataclass
class Topics:
    """What there is to hear of the vehicle's stack, or the simulator's."""

    streams: dict[str, Stream]
    parameters: dict[str, dict]  # by node
    lenses: dict[str, Lens] = field(default_factory=dict)
    flags: dict[str, bool] = field(
        default_factory=lambda: {"kill_switch": True, "control/armed": False}
    )
    diagnostics: dict[str, DiagnosticStatus] = field(default_factory=dict)
    services: list[str] = field(default_factory=lambda: ["launch_torpedo", "set_dropper"])
    control: ControllerStatus = field(
        default_factory=lambda: ControllerStatus(dvl_ok=True, depth_ok=True)
    )
    mission: int = MissionStatus.WAITING
    refuses: dict[str, str] = field(default_factory=dict)  # why, by the node that takes no change
    # A second one of these nodes, and what it sends if anything
    twins: dict[str, str] = field(default_factory=dict)


def of_vehicle() -> Topics:
    streams = {
        "imu/data": Stream("naviguider_imu_driver", Imu, 90.0),
        "odometry/depth": Stream("sub_low", Odometry, 9.0),
        "waterlinked_dvl_driver/dead_reckoning_report": Stream(
            "waterlinked_dvl_driver", PoseWithCovarianceStamped, 3.5, late=0.4
        ),
        "dvl/velocity": Stream("waterlinked_dvl_driver", TwistWithCovarianceStamped, 0.0),  # in air
        "odometry/filtered": Stream("ekf", Odometry, 50.0, late=0.1),
        "control/thrusters": Stream("sub_control", ThrusterCommand, 50.0),
        "vision/props": Stream("sub_vision", PropArray, 2.0),
    }
    parameters = {
        "sub_control": in_file("vehicle.yaml") | in_file("gains.yaml"),
        "sub_vision": {"course_map": "", "start_heading": 0.0},
        "sub_mission_restart": {
            "mission": "competition",
            "role": "SURVEY",
            "start_heading": 0.0,
            "left_role": "",
            "run_time": 900.0,
            "capabilities": ["torpedoes", "droppers"],
        },
        "recorder": {"record": True, "problem": ""},
    }
    diagnostics = {
        "Vision/sub_vision: gate_pose": report(provider="onnxruntime/cuda", p50_ms=11.0),
        "Vision/sub_vision: bins_fire": report(provider="onnxruntime/cuda", p50_ms=13.0),
        "Drivers/sub_low: board": report(),
        "Control/sub_control: arming": report(),
        "Recording/recorder: bag": report(message="recording to x", bytes_per_second=15_000_000),
        "Acoustics": report(DiagnosticStatus.STALE),  # no node is in it without hydrophones
    }
    lenses = {}
    for name in CAMERAS:
        described = load_vehicle("marlin_v3").devices[name].camera
        streams[f"{name}/camera_info"] = Stream(name, CameraInfo, 0.85 * described.rate, late=0.4)
        # As calibrated under water, behind a flat window
        focal = 1.33 * described.width / 2 / math.tan(math.radians(described.horizontal_fov / 2))
        lenses[name] = Lens(focal, described.width, described.height)
    return Topics(streams, parameters, lenses, diagnostics=diagnostics)


def of_simulator() -> Topics:
    """Headless: without cameras, and with nobody to recognise anything."""
    topics = of_vehicle()
    streams = topics.streams
    streams["imu/data"].rate, streams["odometry/depth"].rate = 50.0, 5.0
    del streams["waterlinked_dvl_driver/dead_reckoning_report"]
    streams["dvl/velocity"] = Stream("sim_dvl_remapper", TwistWithCovarianceStamped, 5.0, late=0.4)
    for camera in CAMERAS:
        del streams[f"{camera}/camera_info"]
    streams["vision/props"].node = "sim_perception"
    del topics.parameters["sub_vision"], topics.parameters["recorder"]
    topics.parameters["sub_control"] = in_file("vehicle.yaml") | in_file("gains_sim.yaml")
    topics.diagnostics = {"Control/sub_control: arming": report()}
    topics.diagnostics |= {name: report(DiagnosticStatus.STALE) for name in ("Vision", "Drivers")}
    return topics


class Vehicle:
    def __init__(self, folder: Path, patch: pytest.MonkeyPatch):
        self.topics = of_vehicle()
        self.computer, self.workspace = folder / "computer", folder / "thalassic"
        self.run_env = folder / "run.env"
        self.simulated = False
        self.free = 24e9  # [bytes] on its disk: for 21 minutes of bags
        self._folder = folder
        self._stopping: threading.Event | None = None
        self._nodes: dict[str, Node] = {}
        self._make_computer()
        self._make_workspace()
        self.runs({"mission": "competition", "start_heading": 0.0}, ago=2.9 * HOUR)

        commands = folder / "bin"
        self.says("chronyc", CHRONY.format(off=-0.4))
        self.says("busctl", "b false")
        patch.setenv("PATH", f"{commands}:{os.environ['PATH']}")
        patch.setenv("PIXI_PROJECT_ROOT", str(self.workspace))
        patch.setenv("GIT_CEILING_DIRECTORIES", str(folder))  # none of what is around it
        for look in (host.is_vehicle, host.jetson, host.launches, host.replaced):
            patch.setattr(look, "__defaults__", (self.computer,))
        patch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=self.free))

    # What is on it

    def says(self, command: str, text: str) -> None:
        path = write(self._folder / "bin" / command, f"#!/bin/sh\necho '{text}'\n")
        path.chmod(0o755)

    def runs(self, settings: dict, ago=0.0) -> None:
        """What run_config saved."""
        text = "".join(f"{name.upper()}={value}\n" for name, value in settings.items())
        write(self.run_env, text, ago)

    def _make_computer(self) -> None:
        files = {
            "etc/nv_tegra_release": "# R39 (release), REVISION: 2.0",
            "etc/nvpmodel.conf": "< POWER_MODEL ID=0 NAME=MAXN >\nCPU_ONLINE CORE_0 1\n"
            "< POWER_MODEL ID=2 NAME=MODE_30W >\n",
            "var/lib/nvpmodel/status": "pmode:0000 fmode:quiet",
            "sys/class/devfreq/17000000.gpu/cur_freq": "306000000",
            "sys/class/thermal/thermal_zone0/type": "cpu-thermal",
            "sys/class/thermal/thermal_zone0/temp": "51250",
            "sys/class/thermal/thermal_zone8/type": "tj-thermal",
            "sys/class/thermal/thermal_zone8/temp": "79000",
            "sys/class/thermal/cooling_device0/type": "cpufreq-cpu0",
            "sys/class/thermal/cooling_device0/cur_state": "0",
            "sys/class/thermal/cooling_device9/type": "pwm-fan",
            "sys/class/thermal/cooling_device9/cur_state": "3",
            "sys/class/hwmon/hwmon2/name": "pwmfan",
            "sys/class/hwmon/hwmon2/pwm1": "235",
            "sys/class/hwmon/hwmon4/oc3_event_cnt": "0",
            "proc/stat": f"cpu 1\nbtime {round(time.time() - 1.0 * HOUR)}\n",
        }
        for name, text in files.items():
            write(self.computer / name, text)
        # systemd's own, half an hour after the boot, which was an hour ago
        self.process(1, 0, "systemd", "/sbin/init")
        self.launch(13, 1)
        # And somebody who looks at a topic of that name
        self.process(14, 1, "python", "python", self.ros2, "topic", "echo", "launch")

    @property
    def ros2(self) -> str:
        return f"{self.workspace}/.pixi/envs/jetson/bin/ros2"

    def launch(self, pid: int, parent: int) -> None:
        self.process(pid, parent, "python", "python", self.ros2, "launch", "sub_bringup")

    def process(self, pid: int, parent: int, name: str, *command: str) -> None:
        started = round(0.5 * HOUR * os.sysconf("SC_CLK_TCK"))
        proc = self.computer / "proc" / str(pid)
        write(proc / "stat", f"{pid} ({name}) S {parent} {'0 ' * 17}{started} 0")
        write(proc / "cmdline", "\0".join(command))

    def _make_workspace(self) -> None:
        """Built four hours ago, of sources from the day before, and deployed."""
        script = "scripts/fetch_weights.py"
        write(self.workspace / script, (REPO / script).read_text())
        weights = {"gate.onnx": "gate's", "bins.onnx": "bins'"}
        manifest = ""
        for name, text in weights.items():
            write(self.workspace / "weights" / name, text)
            digest = hashlib.sha256(text.encode()).hexdigest()
            manifest += f'["{name}"]\nurl = "x"\nsha256 = "{digest}"\n'
        write(self.workspace / "weights" / "manifest.toml", manifest)
        self.source("sub_low/package.xml", "<package><name>sub_low</name></package>")
        self.source("sub_low/src/low.cpp")
        self.source("sub_low/config/low.yaml")
        self.source("sub_low/test/test_low.cpp", ago=0.0)  # no stack runs it
        self.source("sub_low/README.md", ago=0.0)
        self.source("sub_sim/package.xml", "<package><name>sub_sim</name></package>")  # nor this
        self.source("control/gains.yaml", ago=0.0)  # compared by what sub_control has
        self.built("sub_low", ago=4.0 * HOUR)
        # The laptop's clock when it was deployed; its commits are not known here
        deployed = {"version": "v1-5-gabc", "date": str(round(time.time() - 4.1 * HOUR))}
        for name, text in (deployed | {"vehicle_head": ""}).items():
            write(self.workspace / "install" / "deployed" / name, text)

    def source(self, name: str, text="", ago=30.0 * HOUR) -> None:
        write(self.workspace / "src" / name, text, ago)

    def built(self, package: str, ago: float, status=0) -> None:
        """Its build took a minute."""
        folder = self.workspace / "build" / package
        write(folder / "colcon_command_prefix_build.sh.env", "", ago + 60.0)
        write(folder / "colcon_build.rc", str(status), ago)

    # Its stack

    @property
    def nodes(self) -> dict[str, Node]:
        return self._nodes

    def has(self, node: str, name: str):
        return self._nodes[node].get_parameter(name).value

    def start(self) -> None:
        self._context = rclpy.Context()
        self._context.init(args=[])
        self._executor = SingleThreadedExecutor(context=self._context)
        topics = self.topics
        self._nodes = {}
        for name in topics.parameters:
            self.add(name)
        others = {stream.node for stream in topics.streams.values()} | {"sub_low"}
        for name in sorted(others - self._nodes.keys()):
            self._node(name)
        for name, topic in topics.twins.items():
            twin = self._node(name, start_parameter_services=False)
            if topic:
                twin.create_publisher(topics.streams[topic].kind, topic, 10)
        nodes = self._nodes
        for topic, value in topics.flags.items():
            nodes["sub_low"].create_publisher(Bool, topic, LATCHED).publish(Bool(data=value))
        self._mission = nodes["sub_low"].create_publisher(MissionStatus, "mission/status", LATCHED)
        self.mission_is(topics.mission)
        for service in topics.services:
            nodes["sub_low"].create_service(Trigger, service, lambda _, answer: answer)
        self._sends = {
            topic: nodes[stream.node].create_publisher(stream.kind, topic, 10)
            for topic, stream in topics.streams.items()
        }
        nodes["sub_low"].create_publisher(Error, "control/error", 1)
        self._status = nodes["sub_low"].create_publisher(ControllerStatus, "control/status", 1)
        self._clock = nodes["sub_low"].create_publisher(Clock, "/clock", 10)
        self._reports = nodes["sub_low"].create_publisher(DiagnosticArray, "/diagnostics_agg", 10)
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def mission_is(self, state: int) -> None:
        self._mission.publish(MissionStatus(state=state))

    def _node(self, name: str, **options) -> Node:
        node = Node(name, namespace=ROBOT, context=self._context, **options)
        self._executor.add_node(node)
        self._nodes.setdefault(name, node)
        return node

    def add(self, name: str) -> None:
        """One of those with parameters."""
        node = self._node(name)
        for parameter, value in self.topics.parameters[name].items():
            node.declare_parameter(parameter, value)
        if reason := self.topics.refuses.get(name):
            refusal = SetParametersResult(successful=False, reason=reason)
            node.add_on_set_parameters_callback(lambda _: refusal)

    def _run(self) -> None:
        """Whatever is due is sent, also when this thread had to wait for its turn."""
        streams = {topic: s for topic, s in self.topics.streams.items() if s.rate}
        sent, began, slow = dict.fromkeys(streams, 0), time.time(), 0
        while not self._stopping.is_set():
            passed = time.time() - began
            now = SIM_TIME + passed if self.simulated else began + passed
            if self.simulated:
                self._clock.publish(Clock(clock=stamp(now)))
            for topic, stream in streams.items():
                while (due := stream.due(sent[topic])) <= passed:
                    self._send(topic, stream.kind(), now - passed + due - stream.late)
                    sent[topic] += 1
            if passed > 0.2 * slow:
                slow += 1
                self._status.publish(self.topics.control)
                self._reports.publish(DiagnosticArray(status=self._groups()))
            self._executor.spin_once(timeout_sec=0.002)

    def _send(self, topic: str, msg, stamped: float) -> None:
        if hasattr(msg, "header"):
            msg.header.stamp = stamp(stamped)
        if isinstance(msg, CameraInfo):
            lens = self.topics.lenses[topic.partition("/")[0]]
            msg.k[0] = msg.k[4] = lens.focal
            msg.width, msg.height = lens.width, lens.height
        self._sends[topic].publish(msg)

    def _groups(self) -> list[DiagnosticStatus]:
        """As the aggregator has them: each item, and its group with the worst of its items."""
        found = {}
        for name, status in self.topics.diagnostics.items():
            status.name = f"/Vehicle/{name}"
            found[status.name] = status
            group = status.name.rpartition("/")[0]
            if group != "/Vehicle":
                worst = max(status.level, found[group].level if group in found else b"\0")
                found[group] = DiagnosticStatus(name=group, level=worst)
        return list(found.values())

    @property
    def is_up(self) -> bool:
        return self._stopping is not None

    def stop(self) -> None:
        if not self.is_up:
            return
        self._stopping.set()
        self._thread.join(timeout=5.0)
        for node in list(self._executor.get_nodes()):
            node.destroy_node()  # or it is still found for a while
        self._context.shutdown()
        self._stopping = None


def write(path: Path, text: str, ago=0.0) -> Path:
    """`ago` [s] is when it was last changed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (time.time() - ago,) * 2)
    return path


def stamp(seconds: float):
    return rclpy.time.Time(nanoseconds=round(seconds * 1e9)).to_msg()
