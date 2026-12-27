"""Says what to mend before the vehicle goes into the water.

    pixi run -e jetson preflight

Lists what the nodes report on /diagnostics_agg; config/diagnostics.yaml names what has to be there.
Then it checks what no node knows: the next run, a second stack, the disk, and the Jetson's power mode
and heat. The exit status is 1 if anything failed.
"""

import argparse
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from rclpy.wait_for_message import wait_for_message

from sub_description.vehicle import DEFAULT_VEHICLE
from sub_mission_interfaces.msg import MissionStatus

ROOT = Path("/")
OK, WARN = DiagnosticStatus.OK, DiagnosticStatus.WARN
ERROR, STALE = DiagnosticStatus.ERROR, DiagnosticStatus.STALE
LABELS = {OK: "ok", WARN: "WARN", ERROR: "FAIL", STALE: "FAIL"}

DISCOVERY = 2.0  # [s] for DDS to find the nodes
TIMEOUT = 3.0  # [s] for a message
MIN_FREE_DISK = 20e9  # [bytes] what the bags of a time slot take
MAX_TEMPERATURE = 85.0  # [C] the Jetson slows down at 99

# What to do about an error, by a part of the item's name
HINTS = {
    "sub_low": "is the thruster board on? ls -l /dev/maritime",
    "naviguider_imu_driver": "plug the NaviGuider in again: ls -l /dev/naviguider_imu",
    "waterlinked_dvl_driver": "it takes 30 s to start: ping 192.168.5.250",
    "front_camera": "plug it in again: ls -l /dev/front_camera",
    "down_camera": "is its network cable in? ping 192.168.5.249",
    "nodes": "end every stack, then start one: pixi run -e jetson reset",
    "next run": f"ros2 param set /{DEFAULT_VEHICLE}/sub_mission_restart mission competition",
    "disk": "pixi run -e jetson bags prune --keep 5",
    "temperature": "let it cool, or put it into the water",
}
LOGS = "pixi run -e jetson logs"


def reported_items(node: Node) -> list[DiagnosticStatus]:
    _, report = wait_for_message(DiagnosticArray, node, "/diagnostics_agg", time_to_wait=TIMEOUT)
    if report is None:
        return [DiagnosticStatus(level=ERROR, name="stack", message="nothing on /diagnostics_agg")]
    # "<node>: <task>"; the others are the groups that these are in.
    items = [status for status in report.status if ": " in status.name]
    for item in items:
        if item.level == STALE:  # whose message is its last one
            item.message = "silent: its node died, or has not started"
    return items


def next_run(node: Node) -> DiagnosticStatus:
    latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    _, run = wait_for_message(
        MissionStatus, node, "mission/status", qos_profile=latched, time_to_wait=TIMEOUT
    )
    if run is None:
        level, message = STALE, "sub_mission_restart is silent"
    elif not run.mission:
        level, message = ERROR, "none: a release does nothing"
    elif math.isnan(run.start_heading):
        level, message = WARN, f"{run.mission} as {run.role}, start_heading is not known"
    else:
        bearing = math.degrees(run.start_heading)
        level = OK
        message = f"{run.mission} as {run.role}, the gate at {bearing:.0f} deg to the left"
    return DiagnosticStatus(level=level, name="next run", message=message)


def duplicate_nodes(node: Node) -> DiagnosticStatus:
    names = Counter(node.get_fully_qualified_node_names())
    twice = sorted(name for name, count in names.items() if count > 1)
    if twice:
        level, message = ERROR, f"a second stack runs: two of {', '.join(twice)}"
    else:
        level, message = OK, "one of each"
    return DiagnosticStatus(level=level, name="nodes", message=message)


def disk() -> DiagnosticStatus:
    free = shutil.disk_usage(".").free
    level = OK if free > MIN_FREE_DISK else ERROR
    return DiagnosticStatus(level=level, name="disk", message=f"{free / 1e9:.0f} GB free")


def power_mode() -> DiagnosticStatus:
    mode = (ROOT / "var/lib/nvpmodel/status").read_text().split()[0]
    if mode == "pmode:0000":
        level, message = OK, "MAXN"
    else:
        level, message = WARN, f"{mode}: sudo systemctl restart thalassic-power-mode sets MAXN"
    return DiagnosticStatus(level=level, name="power mode", message=message)


def temperature() -> DiagnosticStatus:
    zones = (ROOT / "sys/class/thermal").glob("thermal_zone*")
    [junction] = [zone for zone in zones if (zone / "type").read_text().strip() == "tj-thermal"]
    celsius = int((junction / "temp").read_text()) / 1000
    level = OK if celsius < MAX_TEMPERATURE else ERROR
    return DiagnosticStatus(level=level, name="temperature", message=f"{celsius:.0f} C")


def hint(status: DiagnosticStatus) -> str:
    if status.level == ERROR:
        return next((hint for part, hint in HINTS.items() if part in status.name), LOGS)
    return LOGS if status.level == STALE else ""


def print_report(report: list[DiagnosticStatus]) -> None:
    """The worst last, nearest to the prompt."""
    for status in sorted(report, key=lambda status: status.level):
        print(f"{LABELS[status.level]:<5}{status.name.removeprefix('/Vehicle/')}: {status.message}")
        if to_do := hint(status):
            print(f"{'':<5}-> {to_do}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("preflight", namespace=DEFAULT_VEHICLE)
    time.sleep(DISCOVERY)
    report = [*reported_items(node), next_run(node), duplicate_nodes(node)]
    report += [disk(), power_mode(), temperature()]
    rclpy.shutdown()

    print_report(report)
    failed = sum(LABELS[status.level] == "FAIL" for status in report)
    print(f"PREFLIGHT {'FAILED' if failed else 'PASSED'}: {failed} of {len(report)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
