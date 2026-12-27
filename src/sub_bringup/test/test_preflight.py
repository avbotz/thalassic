"""preflight, the whole command, in front of a pretend vehicle. Whatever is wrong with it is told with
what to do about it, however much there is, and nothing else is."""

import math
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

import pytest
from diagnostic_msgs.msg import DiagnosticStatus
from vehicle import CHRONY, HOUR, Vehicle, in_file, of_simulator, report, write

from sub_bringup import host, preflight, workspace
from sub_control_interfaces.msg import ControllerStatus
from sub_mission_interfaces.msg import MissionStatus

pytestmark = pytest.mark.usefixtures("own_domain")  # nor is a stack already running heard
ERROR, STALE = DiagnosticStatus.ERROR, DiagnosticStatus.STALE
Event = Callable[[Vehicle], object]


@dataclass(frozen=True)
class Fault:
    touches: str  # of two that touch the same, one would hide the other
    happens: Event
    says: dict[str, str]  # what to do, by the line that names it: regular expressions


def fault(touches: str, happens: Event, *says: str) -> Fault:
    """`says`: a line and what to do about it, and maybe more such pairs."""
    return Fault(touches, happens, dict(zip(says[::2], says[1::2], strict=True)))


def sends(topic: str, **changes) -> Event:
    return lambda v: v.topics.streams[topic].__dict__.update(changes)


def has(node: str, **parameters) -> Event:
    return lambda v: v.topics.parameters[node].update(parameters)


def on_disk(file: str, text: str) -> Event:
    return lambda v: write(v.computer / file, text)


def tells(name: str, *status, **values) -> Event:
    """/diagnostics_agg."""
    return lambda v: v.topics.diagnostics.update({name: report(*status, **values)})


def both(*happen: Event) -> Event:
    return lambda v: [each(v) for each in happen]


def looks_through(camera: str, **changes) -> Event:
    return lambda v: v.topics.lenses[camera].__dict__.update(changes)


def a_node_died(name: str) -> Event:
    return lambda v: v.topics.parameters.pop(name)


def an_old_map(v: Vehicle) -> None:
    """As a run wrote it, 30 hours ago."""
    name = f"{datetime.now() - timedelta(hours=30):%Y-%m-%d_%H-%M-%S}.yaml"
    path = write(v.workspace / "maps" / name, "sigma: 0.5\nprops: {slalom_1: {}, octagon: {}}\n")
    v.topics.parameters["sub_vision"]["course_map"] = str(path)


def a_mission_that_is_broken(v: Vehicle) -> None:
    tree = '<root BTCPP_format="4" main_tree_to_execute="M"><BehaviorTree ID="M"><Mvoe/></BehaviorTree></root>'
    path = write(v.workspace / "broken.xml", tree)
    v.topics.parameters["sub_mission_restart"]["mission"] = str(path)
    v.runs({"mission": path}, ago=HOUR)


def launched_over_ssh(v: Vehicle) -> None:
    v.process(10, 1, "sshd", "sshd: avbotz")
    v.process(11, 10, "bash", "-bash")
    v.launch(13, 11)


def wrong_weights(v: Vehicle) -> None:
    write(v.workspace / "weights/gate.onnx", "last year's")
    (v.workspace / "weights/bins.onnx").unlink()


def a_build_that_failed(v: Vehicle) -> None:
    v.built("sub_low", ago=4 * HOUR, status=2)
    v.source("new/package.xml", "<package><name>new_one</name></package>")


def runs_what_was_replaced(v: Vehicle) -> None:
    v.process(40, 13, "sub_low", f"{v.workspace}/install/sub_low/lib/sub_low")
    library = f"{v.workspace}/install/lib/liblow.so"
    maps = f"7f0 r-xp 0 08:01 1  {library} (deleted)\n7f1 r-xp 0 08:01 2  /lib/libc.so (deleted)\n"
    write(v.computer / "proc/40/maps", maps)


def everything_of(v: Vehicle, part: str) -> None:
    """Its diagnostics."""
    for name in [name for name in v.topics.diagnostics if part in name]:
        del v.topics.diagnostics[name]


UNKNOWN = {"start_heading": math.nan}
MISSION = "mission heading role age map running"
SUPERVISOR = "sub_mission_restart"
FLAGS = {"kill_switch": False, "control/armed": True}
BAG = "Recording/recorder: bag"
DVL = "waterlinked_dvl_driver/dead_reckoning_report"
BINS = "Vision/sub_vision: bins_fire"
GPU, HEAT, FAN = "sys/class/devfreq", "sys/class/thermal", "sys/class/hwmon"
LOW = "sub_low/src/low.cpp"
LOGS = "terminal|logs"

# fmt: off
FAILURES = [
    # What it hears of itself
    fault("imu", sends("imu/data", rate=0.0), "sensors no imu/data", "NaviGuider"),
    fault("depth", sends("odometry/depth", rate=6.0),
          r"sensors odometry/depth at [5-7]\.\d Hz, not 10", "/dev/maritime"),
    # A driver that took its clock's offset before chrony stepped it
    fault("dvl", sends(DVL, late=-2.0),
          r"sensors .*_report is stamped (2.0|1.9) s ahead of the clock", "clock moved"),
    fault("front", sends("front_camera/camera_info", late=3600.0),
          "cameras front_camera/camera_info is stamped 3600.0 s behind", "clock moved"),
    fault("down", sends("down_camera/camera_info", rate=0.0),
          "cameras no down_camera/camera_info", "ping 192.168.5.249"),
    fault("front", looks_through("front_camera", width=640, height=512),
          r"cameras front_camera is calibrated at 640x512, not 1920x1080", "another camera's"),
    fault("down", looks_through("down_camera", focal=600.0),
          "cameras down_camera's calibration has a focal length of 600 px", "another camera's"),
    fault("switch", lambda v: v.topics.flags.clear(), "switch no kill_switch", "/dev/maritime"),
    fault("switch", lambda v: v.topics.flags.update(FLAGS),
          "switch RELEASED AND ARMED", "engage it"),
    # Its nodes
    fault("twin", lambda v: v.topics.twins.update({"sub_control": "control/thrusters"}),
          "stack 2 publishers on control/thrusters: sub_control, sub_control", "another computer"),
    fault("twin", lambda v: v.topics.twins.update({"sub_vision": ""}),
          "stack more than one node called sub_vision", "reset"),
    fault("launch", launched_over_ssh, "stack it dies with the SSH session", "end it, then: .*start"),
    fault("launch", lambda v: v.launch(23, 1),
          "stack 2 launches: processes (13, 23|23, 13)", "reset.*start"),
    fault("board", tells("Drivers/sub_low: board", ERROR, "not connected"),
          "nodes sub_low: board: not connected", ""),
    fault("arming", tells("Control/sub_control: arming", STALE),
          "nodes sub_control: arming: silent. Its node died", LOGS),
    fault("other", tells("Other", STALE), "nodes Other: no node reports", LOGS),
    fault("board arming other networks bags", lambda v: v.topics.diagnostics.clear(),
          "nodes nothing on /diagnostics_agg", "diagnostic_aggregator died",
          "vision sub_vision reports no networks", LOGS,
          "bags nothing records", ""),
    fault("services", lambda v: v.topics.services.remove("set_dropper"),
          "nodes no service set_dropper$", "sub_low"),
    # What sees
    fault("networks", tells(BINS, provider="onnxruntime/cpu", p50_ms=600.0),
          "vision on the CPU, too slow to steer by: bins_fire$", "reboot"),
    fault("networks", lambda v: everything_of(v, "Vision"),
          "vision sub_vision reports no networks", LOGS),
    fault("weights", wrong_weights,
          "vision differs gate.onnx, missing bins.onnx", "fetch-weights"),
    fault("weights", lambda v: (v.workspace / "scripts/fetch_weights.py").unlink(),
          "vision cannot check the weights: .*fetch_weights.py", "fetch-weights"),
    fault("gains", has("sub_control", **in_file("gains_sim.yaml")),
          "control the simulator's gains, gains_sim.yaml", "GAINS out of"),
    # Its bags
    fault("bags", has("recorder", record=False),
          "bags recording is off; 24 GB free", "run_config record"),
    fault("bags", both(a_node_died("recorder"), lambda v: everything_of(v, BAG)),
          "bags nothing records; 24 GB free", "run_config record.*start"),
    fault("bags", tells(BAG, ERROR, "no bag folder", bytes_per_second=0),
          "bags recording is on, but no bag grows: no bag folder; 24 GB", LOGS),
    fault("bags", lambda v: setattr(v, "free", 22e9),
          "bags recording 15 MB/s, 22 GB free: 19 min", "prune"),
    # Its computer
    fault("gpu", lambda v: shutil.rmtree(v.computer / GPU), "Jetson the GPU did not start", "reboot"),
    fault("heat", on_disk(f"{HEAT}/thermal_zone8/temp", "93000"),
          "Jetson 93 C in tj-thermal", "let it cool"),
    fault("throttled", on_disk(f"{HEAT}/cooling_device0/cur_state", "4"),
          "Jetson held back for the heat: cpufreq-cpu0$", "let it cool"),
    fault("memory", lambda v: v.says("busctl", "b true"),
          "Jetson .* loses its shared memory when the last SSH session ends", "setup.sh"),
    # Its code
    fault("deploy", lambda v: write(v.workspace / "install/deployed/unfinished", ""),
          "code a deploy was cut off", "deploy again"),
    fault("build", lambda v: v.source(LOW, ago=4.01 * HOUR),
          f"code not built since it was changed: src/{LOW}$", "build, then"),
    fault("build", a_build_that_failed,
          "code not .*: (?=.*sub_low, whose build failed)(?=.*new_one, which was never)", "build, then"),
    fault("running", runs_what_was_replaced,
          "code the stack still runs what it was before the last build: liblow.so$", "start"),
    # What the next release runs
    fault(MISSION, both(has(SUPERVISOR, mission=""), lambda v: v.runs({})),
          "mission NONE: a release does nothing$", "run_config competition$"),
    fault(MISSION, both(a_node_died(SUPERVISOR), lambda v: v.runs({"mission": "gaet"})),
          "mission NONE: .*The saved one does not load: .*gaet.xml' does not exist",
          "run_config competition, then .*start"),
    fault("mission role", a_mission_that_is_broken,
          "mission .*broken.xml does not load: .*Mvoe", "sync-mission"),
    fault("heading", has("sub_vision", start_heading=math.pi),
          "mission but sub_vision has the gate BEHIND", "--apply"),
    fault("role age mission", lambda v: v.runs({"mission": "gate", "role": "serach"}, ago=HOUR),
          "mission .*run.env: role is SURVEY or SEARCH, not serach", "run_config"),
]
WARNINGS = [
    fault("thrusters", sends("control/thrusters", held=0.15),
          r"control commands every \d\d ms, 99% within \d+, all 1\d\d", "LimitRTPRIO"),
    fault("switch", lambda v: v.topics.flags.update({"kill_switch": False}),
          "switch released, but not armed", "engage it"),
    fault("down", looks_through("down_camera", focal=0.0),
          "cameras down_camera is not calibrated", "chessboard"),
    fault("board", tells("Drivers/sub_low: board", DiagnosticStatus.WARN, "a bad checksum"),
          "nodes sub_low: board: a bad checksum", ""),
    fault("gains", has("sub_control", **{"gains.x.kp": 9.0}),
          "control differs from control/gains.yaml in gains.x.kp$", "control/gains.yaml, or lose"),
    # Written into gains.yaml, a dead thruster would be well again with another profile
    fault("health", has("sub_control", **{"thrusters.fwd_port_vert.health": 0.0}),
          r"control differs from control/vehicle.yaml in \S+_vert.health$", "control/vehicle.yaml"),
    fault("chrony", lambda v: v.says("chronyc", "506 Cannot talk to daemon"),
          "clock chronyd does not answer", "systemctl status chrony"),
    fault("chrony", lambda v: v.says("chronyc", CHRONY.format(off=-7200.0)),
          "clock 7200 s off", "makestep"),
    # Booted with last week's time
    fault("date", lambda v: write(v.workspace / "install/deployed/date", "2000000000"),
          r"clock it is not \d{4}-\d\d-\d\d \d\d:\d\d: this code is newer", "sudo date"),
    fault("mode", on_disk("var/lib/nvpmodel/status", "pmode:0002"),
          "Jetson power mode MODE_30W, not MAXN", "power-mode"),
    fault("heat", on_disk(f"{HEAT}/thermal_zone8/temp", "81000"),
          "Jetson 81 C in tj-thermal", "let it cool"),
    fault("fan", on_disk(f"{FAN}/hwmon2/pwm1", "77"), "Jetson the fan is at 30%", "thalassic-fan"),
    fault("current", on_disk(f"{FAN}/hwmon4/oc3_event_cnt", "12"),
          "Jetson slowed itself 12 times", "battery"),
    fault("newer", lambda v: [v.source(f"low/{name}", ago=0.0) for name in ("a.py", "b.yaml")],
          "code changed since the stack was started: src/low/a.py, src/low/b.yaml$", "start"),
    fault("heading", both(has(SUPERVISOR, **UNKNOWN), has("sub_vision", **UNKNOWN)),
          "mission where the gate is at the release is not set", "run_config ahead"),
    fault("role age", lambda v: v.runs({"mission": "competition", "role": "SEARCH"}, ago=HOUR),
          "mission saved is something else: role SEARCH .*but the stack has SURVEY", "--apply"),
    fault("role age", lambda v: v.runs({"mission": "competition"}, ago=20 * HOUR),
          "mission chosen 20 h ago", "15:00"),
    fault("running now", lambda v: setattr(v.topics, "mission", MissionStatus.RUNNING),
          "mission a mission is running now", "wait for it, or kill"),
    fault("map", an_old_map,
          r"mission course map \S+, 30.0 h old, NOT FROM TODAY, 2 props", "map=none"),
]
# fmt: on


def dealt(faults: list[Fault]) -> list[list[Fault]]:
    """As many at once as do not hide each other."""
    hands: list[list[Fault]] = []
    for fault in faults:
        touched = set(fault.touches.split())
        free = (h for h in hands if not any(touched & set(f.touches.split()) for f in h))
        hand = next(free, None)
        if hand is None:
            hands.append(hand := [])
        hand.append(fault)
    return hands


@pytest.fixture
def vehicle(tmp_path, monkeypatch):
    vehicle = Vehicle(tmp_path, monkeypatch)
    yield vehicle
    vehicle.stop()


@pytest.fixture
def look(vehicle, capsys):
    """Has preflight look at the vehicle: its exit status, what it says by subject of what is good,
    and what is not, each as "LEVEL subject text", with what to do about it."""

    def look(*options: str, seconds=1.0) -> tuple[int, dict[str, str], dict[str, str]]:
        given = ("--seconds", seconds, "--root", vehicle.workspace, "--file", vehicle.run_env)
        status = preflight.main([*map(str, given), *options])
        *lines, verdict = capsys.readouterr().out.splitlines()
        good, bad, last = {}, {}, ""
        for line in lines:
            if line.lstrip().startswith("-> "):
                bad[last] = line.partition("-> ")[2]
                continue
            level, subject, text = line.split(maxsplit=2)
            assert level in ("ok", "WARN", "FAIL"), line
            if level == "ok":
                assert subject not in good and not bad
                good[subject] = text
            else:
                last = f"{level} {subject} {text}"
                assert last not in bad
                bad[last] = ""
        failed = sum(line.startswith("FAIL") for line in bad)
        # The worst last, nearest to the prompt
        assert [line[:4] for line in bad] == ["WARN"] * (len(bad) - failed) + ["FAIL"] * failed
        said = f"{failed} failed, {len(bad) - failed} to look at"
        assert said in verdict and ("FAILED" in verdict) == (status == 1) == (failed > 0)
        return status, good, bad

    return look


def test_a_vehicle_that_is_well_passes(vehicle, look):
    """Also if the camera is slow, the Jetson warm, the disk just large enough for a time slot."""
    vehicle.start()
    status, good, bad = look("--wet")
    assert bad == {} and status == 0
    for subject, text in {
        "mission": "competition, SURVEY & Repair, gate AHEAD of the vehicle, course map none, 15:00, "
        "with torpedoes, droppers",
        "switch": "killed",
        "stack": "one publisher on each of 10 topics",
        "vision": "vision/props [12] Hz, 2 networks on onnxruntime/cuda, 12 ms each, 2 weights match",
        "nodes": "actuator services up, 4 report they are well",
        "code": "v1-5-gabc",
        "clock": f"{datetime.now():%Y-%m-%d} ..:.., from 192.168.5.1",
        "Jetson": "GPU up, MAXN, 79 C",
        "bags": "recording 15 MB/s, 24 GB free: 21 min",
    }.items():
        assert re.fullmatch(text, good[subject]), subject
    for topic in ("imu/data", "odometry/depth", "x/y and depth are measured"):
        assert topic in good["sensors"]
    assert re.search(r"control/thrusters [45]\d Hz, commands .*, gains.yaml$", good["control"])
    assert "front_camera calibrated, down_camera calibrated" in good["cameras"]


@pytest.mark.parametrize(
    "level, faults",
    [
        *(("FAIL", hand) for hand in dealt(FAILURES)),
        *(("WARN", hand) for hand in dealt(WARNINGS)),
    ],
    ids=lambda value: value if isinstance(value, str) else str(len(value)),
)
def test_all_that_is_wrong_is_told_with_what_to_do(vehicle, look, level, faults):
    expected = {}
    for fault in faults:
        fault.happens(vehicle)
        expected |= {f"^{level} {said}": remedy for said, remedy in fault.says.items()}
    vehicle.start()
    status, _, bad = look()
    assert status == (level == "FAIL")
    for said, remedy in expected.items():
        [found] = [line for line in bad if re.search(said, line)] or [None]
        assert found, f"nothing says {said!r}:\n" + "\n".join(bad)
        assert re.search(remedy, bad.pop(found)), found
    assert bad == {}, "nothing is wrong with these"


def test_in_the_water_it_must_know_where_it_is(vehicle, look):
    """Which it cannot in air: only --wet asks."""
    vehicle.topics.control = ControllerStatus(dvl_ok=False, depth_ok=False)
    vehicle.start()
    assert look()[0] == 0
    status, _, bad = look("--wet")
    assert status == 1 and [*bad] == [
        "FAIL sensors x and y are not measured: no DVL bottom lock",
        "FAIL sensors depth is not measured",
    ]


def test_a_flood_of_reports_stays_on_the_screen(vehicle, look):
    """The worst of them, and how many more there are."""
    for i in range(30):
        vehicle.topics.diagnostics[f"Other/node: {i}"] = report(DiagnosticStatus.WARN, "odd")
    vehicle.topics.diagnostics["Other/z"] = report(ERROR, "broken")
    vehicle.start()
    _, _, bad = look()
    assert len(bad) == 9 and "WARN nodes and 23 more on /diagnostics_agg" in bad
    assert [*bad][-1] == "FAIL nodes z: broken"


def test_a_headless_simulator_passes(vehicle, look):
    """On a laptop. It has no cameras, no networks to have weights for, and need not record; its
    rates are by its own clock."""
    vehicle.topics, vehicle.simulated = of_simulator(), True
    vehicle.topics.flags = {"kill_switch": False, "control/armed": True}
    (vehicle.workspace / "weights/gate.onnx").unlink()
    shutil.rmtree(vehicle.computer / "etc")
    vehicle.start()
    status, good, bad = look("--sim")
    assert status == 0
    assert "headless" in bad.pop("WARN cameras no front_camera/camera_info")
    assert "headless" in bad.pop("WARN cameras no down_camera/camera_info")
    assert [*bad] == ["WARN switch RELEASED AND ARMED: the thrusters obey"]
    assert "gains_sim.yaml" in good["control"]
    assert not {"bags", "clock", "Jetson"} & good.keys()
    assert re.fullmatch("vision/props [12] Hz", good["vision"])


@pytest.mark.parametrize(
    "is_vehicle, launched, says, remedy",
    [
        (True, False, "NOTHING RUNS as /marlin_v3", "run -e jetson start"),
        (True, True, "THE STACK DOES NOT ANSWER", "logs|terminal"),
        (False, False, "NOTHING RUNS", "this is not the vehicle. There: ssh avbotz@"),
    ],
)
def test_without_a_stack_only_the_computer_is_checked(
    vehicle, look, is_vehicle, launched, says, remedy
):
    if not launched:
        shutil.rmtree(vehicle.computer / "proc")
    if not is_vehicle:
        shutil.rmtree(vehicle.computer / "etc")
    status, good, bad = look(seconds=0.1)
    [(line, what_to_do)] = [item for item in bad.items() if item[0].startswith("FAIL")]
    assert status == 1 and f"FAIL stack {says}" in line and re.search(remedy, what_to_do)
    assert good["vision"] == "2 weights match" and good["code"] == "v1-5-gabc"
    assert good["bags"] == "recording is off, as asked; 24 GB free"
    assert ("Jetson" in good) == is_vehicle


# What the pretend vehicle cannot stand in for


def test_a_program_that_was_replaced_while_it_runs_is_found(vehicle, monkeypatch):
    """By this kernel's own files."""
    monkeypatch.setattr(host.replaced, "__defaults__", (host.ROOT,))
    program = vehicle.workspace / "install/lib/sub_low/sub_low"
    program.parent.mkdir(parents=True)
    shutil.copy("/bin/bash", program)
    with subprocess.Popen([program, "-c", "read"], stdin=subprocess.PIPE) as running:
        try:
            assert host.replaced(vehicle.workspace) == []
            shutil.copy("/bin/bash", vehicle.workspace / "new")
            (vehicle.workspace / "new").replace(program)
            assert host.replaced(vehicle.workspace) == ["sub_low"]
        finally:
            running.kill()


def test_looking_at_a_mission_cannot_start_it(tmp_path, monkeypatch):
    """Python is not built, sub_mission is: it may be from before it could be asked for a check."""
    program = write(
        tmp_path / "lib/sub_mission/mission", f"#!/bin/bash\nenv >{tmp_path}/env\nexit 3\n"
    )
    program.chmod(0o755)
    monkeypatch.setattr(workspace, "get_package_prefix", lambda _: str(tmp_path))
    assert workspace.mission_error("gate") == "it ends with 3"
    assert "ROS_AUTOMATIC_DISCOVERY_RANGE=OFF\n" in (tmp_path / "env").read_text()
