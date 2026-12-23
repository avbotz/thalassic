"""Checks the stack before it goes in the water: one screen, and exit status 1 if anything failed.

    pixi run -e jetson preflight          the vehicle, on the bench, killed
    pixi run -e jetson preflight --wet    in the water, killed: the DVL has to measure too
    pixi run preflight --sim              the simulator (pixi run up)

Listens for 5 s and changes nothing. Whatever is missing fails its own check, and the others still
run. See https://sw.avbotz.com/thalassic/deployment/.
"""

import argparse
import functools
import os
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import (
    Parameter,
    parameter_dict_from_yaml_file,
    parameter_value_to_python,
)
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import Bool

from sub_bringup import checks, host, workspace
from sub_bringup.checks import FAIL, OK, WARN, Result, Stream
from sub_bringup.run_config import RUN_ENV, Stack, ask_stack, from_text, load, read_parameters
from sub_control_interfaces.msg import ControllerStatus, ThrusterCommand
from sub_description.vehicle import Vehicle, load_vehicle
from sub_vision_interfaces.msg import PropArray

CAMERAS = ("front_camera", "down_camera")
TYPES = {
    "imu/data": Imu,
    "odometry/depth": Odometry,
    "waterlinked_dvl_driver/dead_reckoning_report": PoseWithCovarianceStamped,
    "dvl/velocity": TwistWithCovarianceStamped,
    "odometry/filtered": Odometry,
    "control/thrusters": ThrusterCommand,
    "vision/props": PropArray,
    **{f"{camera}/camera_info": CameraInfo for camera in CAMERAS},
}
RECORDER = "recorder: bag"  # its diagnostic
# Two publishers on one of these are two stacks. What only one node of a healthy stack may send.
CRITICAL = (
    "imu/data",
    "odometry/depth",
    "dvl/velocity",
    "odometry/filtered",
    "kill_switch",
    "control/thrusters",
    "control/error",
    "vision/props",
    *(f"{camera}/camera_info" for camera in CAMERAS),
)


def streams(vehicle: Vehicle, sim: bool) -> list[Stream]:
    """What a stack that is well publishes while killed, and how often."""
    # The gyro's rate, the board's, the DVL's; the simulator's from its scenario
    imu, depth = (50.0, 5.0) if sim else (100.0, 10.0)
    log = checks.LOGS

    def fix(plug: str) -> str:
        return log if sim else plug

    if sim:
        dvl = Stream("sensors", "dvl/velocity", 10.0, log, minimum=0.3, late=0.5)
    else:
        # Sent with or without a bottom lock, so in air too
        topic = "waterlinked_dvl_driver/dead_reckoning_report"
        ping = "is it on (it takes 30 s to start)? ping 192.168.5.250"
        dvl = Stream("sensors", topic, 5.0, ping, minimum=0.6, late=0.5)
    camera_fixes = {
        "front_camera": "plug it in again: ls -l /dev/front_camera",
        "down_camera": "ping 192.168.5.249, and its network cable",
    }
    naviguider = fix("plug the NaviGuider in again: ls -l /dev/naviguider_imu")
    board = fix("the board sends it: ls -l /dev/maritime, its power")
    return [
        Stream("sensors", "imu/data", imu, naviguider),
        Stream("sensors", "odometry/depth", depth, board),
        dvl,
        Stream("control", "odometry/filtered", 50.0, f"the EKF needs imu/data and depth; {log}"),
        Stream("control", "control/thrusters", 50.0, f"sub_control: {log}"),
        *(
            Stream(
                "cameras",
                f"{camera}/camera_info",
                vehicle.devices[camera].camera.rate,
                "it has none if it is headless" if sim else camera_fixes[camera],
                late=0.5,
                required=not sim,
            )
            for camera in CAMERAS
        ),
        # Without a camera too
        Stream("vision", "vision/props", 2.0, f"sub_vision: {log}", stamped=False),
    ]


class Listener(Node):
    def __init__(self, robot: str, sim: bool, streams: Sequence[Stream]):
        # Counts on the stack's clock.
        super().__init__(
            "preflight",
            namespace=f"/{robot}",
            parameter_overrides=[Parameter("use_sim_time", value=sim)],
        )
        self.streams = streams
        self.found: set[str] = set()
        self.counting = False
        for stream in streams:
            # Raw: counting needs no deserialising.
            self.create_subscription(
                TYPES[stream.topic],
                stream.topic,
                functools.partial(self._count, stream),
                qos_profile_sensor_data,
                raw=True,
            )
        self.killed: bool | None = None
        self.armed: bool | None = None
        self.status: ControllerStatus | None = None
        self.camera_info: dict[str, CameraInfo] = {}
        self.diagnostics: dict[str, DiagnosticStatus] = {}
        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        for topic in ("kill_switch", "control/armed"):
            name = "killed" if topic == "kill_switch" else "armed"
            self.create_subscription(Bool, topic, functools.partial(self._on_flag, name), latched)
        self.create_subscription(ControllerStatus, "control/status", self._on_status, 1)
        for camera in CAMERAS:
            self.create_subscription(
                CameraInfo,
                f"{camera}/camera_info",
                functools.partial(self.camera_info.__setitem__, camera),
                qos_profile_sensor_data,
            )
        self.create_subscription(DiagnosticArray, "/diagnostics_agg", self._on_diagnostics, 10)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _count(self, stream: Stream, msg: bytes) -> None:
        self.found.add(stream.topic)
        if not self.counting:
            return
        stream.count += 1
        if stream.stamped:
            # Its Header's stamp comes first, after the 4 bytes of the encapsulation.
            seconds, nanoseconds = struct.unpack_from("<iI" if msg[1] & 1 else ">iI", msg, 4)
            stamp = seconds + nanoseconds * 1e-9
            stream.stamps.append(stamp)
            stream.ages.append(self.now() - stamp)

    def _on_flag(self, name: str, msg: Bool) -> None:
        setattr(self, name, msg.data)

    def _on_status(self, msg: ControllerStatus) -> None:
        self.status = msg

    def _on_diagnostics(self, msg: DiagnosticArray) -> None:
        for status in msg.status:
            self.diagnostics[status.name] = status

    def listen(self, seconds: float) -> float:
        """For so long, once the topics are found. Returns how long that was by the stack's clock, 0
        if it was not heard."""
        # A simulator's clock is 0 before that.
        self._spin(5.0, until=self.now)
        # Discovery takes a moment, which is not the streams' fault.
        awaited = {stream.topic for stream in self.streams if stream.required}
        self._spin(2.0, until=lambda: awaited <= self.found)
        self.counting, began = True, self.now()
        self._spin(seconds)
        self.counting = False
        return self.now() - began if began else 0.0

    def _spin(self, seconds: float, until: Callable[[], object] = lambda: False) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            rclpy.spin_once(self, timeout_sec=0.05)

    def critical_publishers(self) -> dict[str, list[str]]:
        return {
            topic: [
                info.node_name
                for info in self.get_publishers_info_by_topic(self.resolve_topic_name(topic))
            ]
            for topic in CRITICAL
        }

    def offered_services(self) -> list[str]:
        prefix = self.get_namespace() + "/"
        return [name.removeprefix(prefix) for name, _ in self.get_service_names_and_types()]


def profiles() -> dict[str, dict]:
    """The gains files, by name."""
    folder = Path(get_package_share_directory("sub_bringup")) / "config" / "control"
    return {
        path.name: {
            name: parameter_value_to_python(parameter.value)
            for name, parameter in parameter_dict_from_yaml_file(
                str(path), use_wildcard=True
            ).items()
        }
        for path in sorted(folder.glob("gains*.yaml"))
    }


def written(root: Path) -> float | None:
    """When the code was, by the clock of the computer it was written on: it cannot be earlier now."""
    deployed = host.read(root / workspace.DEPLOYED / "date")
    committed = host.output("git", "-C", str(root), "log", "-1", "--format=%ct")
    times = [float(text) for text in (deployed, committed) if text and text.strip().isdigit()]
    return max(*times, workspace.last_build(root)) if times else None


def mission_error(mission: str) -> str:
    """Why its trees do not load as they are now, by its own last word; empty if they do, or if that
    is not to be found out. sub_mission_restart tells only its log what came of a later change."""
    if not mission:
        return ""
    try:
        program = Path(get_package_prefix("sub_mission")) / "lib" / "sub_mission" / "mission"
        parameters = (f"mission:={mission}", "check:=true", "groot_port:=0")
        words = [program, "--ros-args", *(w for p in parameters for w in ("-p", p))]
        # Heard by nobody: one built before it knew `check` would set out on the mission.
        alone = os.environ | {"ROS_AUTOMATIC_DISCOVERY_RANGE": "OFF"}
        run = subprocess.run(
            words, env=alone, capture_output=True, text=True, timeout=8, check=False
        )
    except (LookupError, OSError, subprocess.SubprocessError):
        return ""
    if run.returncode == 0:
        return ""
    errors = [line for line in run.stderr.splitlines() if "[ERROR]" in line or "[FATAL]" in line]
    if not errors:
        return f"it ends with {run.returncode}"
    return errors[-1].partition("]: ")[2].removesuffix(" Available:")


def recorder_report(diagnostics: dict[str, DiagnosticStatus]) -> dict[str, str] | None:
    """What it says and its values."""
    for name, status in diagnostics.items():
        if name.endswith("/" + RECORDER):
            return {"says": status.message} | {pair.key: pair.value for pair in status.values}
    return None


def host_checks(root: Path, sim: bool) -> list[Result]:
    """Of this computer. They take a second or two, while the node listens."""
    results = checks.check_code(
        workspace.describe(root),
        workspace.edited(root),
        workspace.unbuilt(root),
        (root / workspace.UNFINISHED).exists(),
        sim,
    )
    if sim:
        return results
    vehicle = host.jetson()
    results += checks.check_clock(host.clock(), time.time(), written(root), vehicle is not None)
    results += checks.check_jetson(vehicle, host.removes_shared_memory())
    if vehicle:
        launches = host.launches(root)
        results += checks.check_launch(launches)
        newer = workspace.newer(root, launches[0].started) if launches else []
        results += checks.check_running(host.replaced(root), newer)
        results += checks.check_adapters(host.ft232_adapters())
        results += checks.check_focus(host.focus())
    return results


def stack_checks(node: Listener, stack: Stack, seconds: float, error: Future, args) -> list[Result]:
    """`error`: the mission's, or empty."""
    vehicle = load_vehicle(args.robot)
    status = node.status
    supervisor = AsyncParameterClient(node, "sub_mission_restart")
    capabilities = vehicle.capabilities
    if supervisor.services_are_ready():
        told = read_parameters(node, supervisor, ["capabilities"])
        capabilities = told.get("capabilities", capabilities)
    results = [
        *checks.check_kill_switch(node.killed, node.armed, args.sim),
        *checks.check_publishers(node.critical_publishers(), stack.nodes),
        *checks.check_streams(node.streams, seconds),
    ]
    if not args.sim:  # whose clock ticks
        thrusters = next(s for s in node.streams if s.topic == "control/thrusters")
        results += checks.check_timing(thrusters)
    if args.wet:
        results += checks.check_wet(status and status.dvl_ok, status and status.depth_ok)
    for camera in CAMERAS:
        described = vehicle.devices[camera].camera
        size = (described.width, described.height)
        info = node.camera_info.get(camera)
        results += checks.check_calibration(camera, info, size, described.horizontal_fov)

    controller = AsyncParameterClient(node, "sub_control")
    if controller.wait_for_services(timeout_sec=1.0):
        files = profiles()
        names = sorted({name for profile in files.values() for name in profile})
        live = read_parameters(node, controller, names)
        results += checks.check_gains(live, files, args.sim)
    if needs_networks(stack, args.sim):
        results += checks.check_vision(node.diagnostics, on_gpu=host.jetson() is not None)
    results += checks.check_services(node.offered_services(), capabilities)
    # Groups of config/diagnostics.yaml; the recorder has a check of its own.
    apart = {"Recording", RECORDER} | ({"Drivers", "Vision"} if args.sim else set())
    if "hydrophones" not in capabilities:
        apart.add("Acoustics")
    results += checks.check_diagnostics(node.diagnostics, apart)

    saved, age = {}, 0.0
    if not args.sim:  # whose choices are its launch arguments
        path = args.file.expanduser()
        text = load(path)
        age = time.time() - path.stat().st_mtime if text else 0.0
        try:
            saved = {name: from_text(name, text[name]) for name in stack.values if name in text}
        except ValueError as wrong:
            results.append(Result(FAIL, "mission", f"{args.file}: {wrong}", checks.CHOOSE))
    mission = checks.check_mission(
        stack.values,
        saved,
        stack.running,
        capabilities,
        not args.no_mission,
        stack.disagreements,
        error.result(),
        age,
    )
    return [*mission, *results]


def needs_networks(stack: Stack, sim: bool) -> bool:
    """A simulator without cameras tells the props from its truth."""
    return not sim or "sub_vision" in stack.nodes


def check(node: Listener, args) -> list[Result]:
    with ThreadPoolExecutor(1) as pool:
        of_host = pool.submit(host_checks, args.root, args.sim)
        weights = pool.submit(checks.check_weights, args.root)
        seconds = node.listen(args.seconds)
        # By now it has found all there is.
        stack = ask_stack(node, args.robot, {}, discovery=0.0)
        stack.nodes = [name for name in stack.nodes if name != node.get_name()]
        if stack.nodes:
            saved = "" if args.sim else load(args.file.expanduser()).get("mission", "")
            error = pool.submit(mission_error, stack.values.get("mission") or saved)
            results = stack_checks(node, stack, seconds, error, args)
        else:
            what = "THE STACK DOES NOT ANSWER" if stack.launched else "NOTHING RUNS"
            text = f"{what} as /{args.robot}: only this computer was checked"
            fix = checks.LOGS if stack.launched else workspace.task("start")
            results = [Result(FAIL, "stack", text, fix)]
        results += of_host.result()
        if needs_networks(stack, args.sim):
            results += weights.result()
    if not args.sim:
        text = load(args.file.expanduser())
        disk = Path(text.get("bag_dir") or args.root / "bags").expanduser()
        disk = next(path for path in (disk, *disk.absolute().parents) if path.exists())
        results += checks.check_recording(
            recorder_report(node.diagnostics),
            stack.values.get("record"),
            shutil.disk_usage(disk).free,
            required=not args.no_record and bool(stack.nodes),
        )
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="preflight", description=(__doc__ or "").partition("\n\n")[0]
    )
    parser.add_argument("--sim", action="store_true", help="check the simulator's stack")
    parser.add_argument("--wet", action="store_true", help="the vehicle is in the water")
    parser.add_argument("--no-mission", action="store_true", help="a release may do nothing")
    parser.add_argument("--no-record", action="store_true", help="the run need not be recorded")
    parser.add_argument("--robot", default="marlin_v3", help="robot_name (the namespace)")
    parser.add_argument("--seconds", type=float, default=5.0, help="how long to listen")
    parser.add_argument("--root", type=Path, default=workspace.root(), help="the workspace")
    parser.add_argument("--file", type=Path, default=RUN_ENV, help=argparse.SUPPRESS)
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = Listener(args.robot, args.sim, streams(load_vehicle(args.robot), args.sim))
    try:
        results = check(node, args)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    print("\n".join(checks.render(results)))
    count = {level: sum(result.level == level for result in results) for level in (OK, WARN, FAIL)}
    verdict = "FAILED" if count[FAIL] else "PASSED"
    print(f"PREFLIGHT {verdict}: {count[FAIL]} failed, {count[WARN]} to look at, {count[OK]} good")
    return 1 if count[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
