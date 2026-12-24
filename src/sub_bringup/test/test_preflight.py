"""preflight's checks on made-up measurements, and all of it against a stand-in for the stack."""

import hashlib
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from types import SimpleNamespace

import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool

from sub_bringup import checks, host, preflight, run_config, workspace
from sub_bringup.checks import FAIL, OK, WARN, Stream
from sub_control_interfaces.msg import ControllerStatus
from sub_description.vehicle import load_vehicle
from sub_driver_interfaces.srv import LaunchTorpedo, SetDropper

pytestmark = pytest.mark.usefixtures("own_domain")  # nor is a stack already running changed


def worst(results) -> str:
    levels = {result.level for result in results}
    return FAIL if FAIL in levels else WARN if WARN in levels else OK


def said(results) -> str:
    return "\n".join(checks.render(results))


def test_everything_wrong_says_what_to_do():
    """On one screen: what is good in a line per subject, and the failures nearest to the prompt."""
    results = [
        checks.Result(FAIL, "sensors", "no imu/data", "plug it in"),
        checks.Result(OK, "sensors", "odometry/depth 10 Hz"),
        checks.Result(OK, "sensors", "dvl 5 Hz"),
        checks.Result(WARN, "clock", "3 s off", "wait"),
    ]
    lines = checks.render(results)
    assert lines[0].split(maxsplit=2) == ["ok", "sensors", "odometry/depth 10 Hz, dvl 5 Hz"]
    assert (
        "3 s off" in lines[1] and "no imu/data" in lines[3] and lines[4].endswith("-> plug it in")
    )


# Streams


def stream(rate=50.0, count=250, age=0.01, **options):
    s = Stream("control", "odometry/filtered", rate, "look at its log", **options)
    s.count = count
    s.stamps = [i / rate for i in range(count)]
    s.ages = [age] * count
    return s


@pytest.mark.parametrize(
    "s, level, words",
    [
        (stream(), OK, "50 Hz"),
        (stream(count=150), FAIL, "at 30.0 Hz, not 50"),
        (stream(rate=2.0, count=7), OK, "1 Hz"),  # of a slow one it is chance how many come
        (stream(rate=2.0, count=6), FAIL, "at 1.2 Hz, not 2"),
        (stream(count=0), FAIL, "no odometry/filtered"),
        (stream(rate=0.1, count=0), FAIL, "no odometry/filtered"),
        (stream(count=0, required=False), WARN, "no odometry/filtered"),
        # A camera whose driver took its clock's offset before chrony stepped it
        (stream(age=3600.0), FAIL, "3600.0 s behind the clock"),
        (stream(age=-2.0), FAIL, "2.0 s ahead of the clock"),
    ],
)
def test_streams(s, level, words):
    results = checks.check_streams([s], 5.0)
    assert worst(results) == level and words in said(results)


def test_without_a_clock_no_rate_is_made_up():
    results = checks.check_streams([stream(), stream(count=0)], 0.0)
    assert len(results) == 1 and worst(results) == FAIL and "/clock" in said(results)


def test_a_control_loop_that_is_held_up_is_seen():
    assert worst(checks.check_timing(stream())) == OK
    slow = stream()
    slow.stamps = [t + (0.15 if i > 100 else 0.0) for i, t in enumerate(slow.stamps)]
    assert worst(checks.check_timing(slow)) == WARN
    assert checks.check_timing(stream(count=3)) == []


def test_two_stacks_are_seen():
    one = {"imu/data": ["naviguider_imu_driver"], "control/thrusters": ["sub_control"]}
    assert worst(checks.check_publishers(one, ["sub_control", "sub_vision"])) == OK
    two = one | {"control/thrusters": ["sub_control", "sub_control"]}
    results = checks.check_publishers(two, ["sub_control"])
    assert worst(results) == FAIL and "2 publishers on control/thrusters" in said(results)
    assert "another computer on the network" in said(results)
    assert worst(checks.check_publishers(one, ["sub_vision", "sub_vision"])) == FAIL
    # A topic that nobody publishes is not one that is well.
    assert "each of 2 topics" in said(checks.check_publishers(one | {"dvl/velocity": []}, []))


# What the next release runs

RUN = {"mission": "competition", "role": "SEARCH", "start_heading": math.pi, "run_time": 900.0}


def test_the_mission_is_read_out():
    results = checks.check_mission(RUN, {}, False, ["torpedoes", "droppers"])
    assert worst(results) == OK
    for words in ("competition", "SEARCH & Rescue", "BEHIND", "15:00", "with torpedoes, droppers"):
        assert words in said(results)


@pytest.mark.parametrize(
    "values, saved, running, level, words",
    [
        ({}, {}, False, FAIL, "a release does nothing"),
        (RUN | {"mission": ""}, {}, False, FAIL, "a release does nothing"),
        (RUN | {"start_heading": math.nan}, {}, False, WARN, "search all around"),
        (
            RUN,
            {"role": "SURVEY"},
            False,
            WARN,
            "SURVEY & Repair, but the stack has SEARCH & Rescue",
        ),
        (RUN, {}, True, WARN, "a mission is running"),
    ],
)
def test_a_mission_to_look_at(values, saved, running, level, words):
    results = checks.check_mission(values, saved, running, [])
    assert worst(results) == level and words in said(results)


def test_nodes_that_disagree_fail():
    results = checks.check_mission(
        RUN, {}, False, [], disagreements=["sub_vision has the gate AHEAD"]
    )
    assert worst(results) == FAIL and "but sub_vision has the gate AHEAD" in said(results)


def test_a_mission_that_no_longer_loads_fails():
    """Its files were changed since sub_mission_restart looked at them."""
    results = checks.check_mission(RUN, {}, False, [], error="Error at line 7")
    assert worst(results) == FAIL and "competition does not load: Error at line 7" in said(results)
    # Or when the stack was started: then sub_mission_restart is not there to ask.
    results = checks.check_mission(
        {}, {}, False, [], error="Mission file 'gaet.xml' does not exist."
    )
    assert "a release does nothing. The saved one does not load: Mission file 'gaet" in said(
        results
    )


@pytest.mark.parametrize(
    "ago, level, words",
    [(600.0, OK, "10 min old, 2 props"), (30 * 3600.0, WARN, "30 h OLD, NOT FROM TODAY, 2 props")],
)
def test_a_course_map_of_another_day_is_looked_at_again(tmp_path, ago, level, words):
    """map=last is the last that a run wrote, which need not be the last run."""
    path = tmp_path / f"{datetime.fromtimestamp(time.time() - ago):%Y-%m-%d_%H-%M-%S}.yaml"
    path.write_text("sigma: 0.5\nprops: {slalom_1: {}, octagon: {}}\n")
    results = checks.check_mission(RUN | {"course_map": str(path)}, {}, False, [])
    assert worst(results) == level and words in said(results)
    assert ("map=none" in said(results)) == (level == WARN)


def test_yesterdays_choices_are_looked_at_again():
    assert worst(checks.check_mission(RUN, {}, False, [], age=600.0)) == OK
    results = checks.check_mission(RUN, {}, False, [], age=20 * 3600.0)
    assert worst(results) == WARN and "chosen 20 h ago" in said(results)


def test_no_mission_can_be_wanted():
    assert worst(checks.check_mission({}, {}, False, [], required=False)) == OK
    # sub_mission_restart takes one at the next release, if it is there.
    assert "restart" not in said(checks.check_mission({"mission": ""}, {}, False, []))
    assert "restart" in said(checks.check_mission({}, {}, False, []))


def test_what_the_crew_said_of_the_gate_is_read_out():
    results = checks.check_mission(RUN | {"left_role": "SURVEY"}, {}, False, [])
    assert "SEARCH & Rescue, SURVEY & Repair on the left, gate BEHIND" in said(results)


@pytest.mark.parametrize(
    "killed, armed, level",
    [(None, None, FAIL), (True, False, OK), (False, True, FAIL), (False, False, WARN)],
)
def test_kill_switch(killed, armed, level):
    assert worst(checks.check_kill_switch(killed, armed)) == level
    assert worst(checks.check_kill_switch(False, True, sim=True)) == WARN


def test_in_the_water_the_dvl_must_measure():
    assert worst(checks.check_wet(True, True)) == OK
    assert "bottom lock" in said(checks.check_wet(False, True))
    assert worst(checks.check_wet(None, None)) == FAIL


# Cameras and vision


def camera_info(focal, width=1920, height=1080):
    return SimpleNamespace(k=[focal, 0, 0, 0, focal, 0, 0, 0, 1], width=width, height=height)


@pytest.mark.parametrize(
    "info, level, words",
    [
        (camera_info(1361.0), OK, "calibrated"),
        (camera_info(1361.0 * 1.33), OK, "calibrated"),  # behind a flat window, in water
        (camera_info(0.0), WARN, "not calibrated"),
        (camera_info(907.0, 1280, 720), FAIL, "calibrated at 1280x720, not 1920x1080"),
        (camera_info(600.0), FAIL, "focal length of 600 px"),
    ],
)
def test_calibration(info, level, words):
    results = checks.check_calibration("front_camera", info, (1920, 1080), 70.4)
    assert worst(results) == level and words in said(results)


@pytest.mark.parametrize("focus, level", [(None, WARN), ((True, 0), WARN), ((False, 60), OK)])
def test_focus(focus, level):
    assert worst(checks.check_focus(focus)) == level


def status(name, level=DiagnosticStatus.OK, message="", **values):
    pairs = [KeyValue(key=key, value=str(value)) for key, value in values.items()]
    return {name: DiagnosticStatus(name=name, level=level, message=message, values=pairs)}


def test_what_runs_the_networks_not_what_could():
    vision = "/Vehicle/Vision/sub_vision: "
    gpu = status(vision + "gate_pose", provider="onnxruntime/cuda", p50_ms=12.0)
    cpu = status(vision + "bins_fire", provider="onnxruntime/cpu", p50_ms=600.0)
    assert worst(checks.check_vision(gpu, on_gpu=True)) == OK
    results = checks.check_vision(gpu | cpu, on_gpu=True)
    assert (
        worst(results) == FAIL and "bins_fire" in said(results) and "gate_pose" not in said(results)
    )
    # On a laptop that is all there is.
    assert worst(checks.check_vision(cpu, on_gpu=False)) == OK
    assert worst(checks.check_vision(status(vision + "props"), on_gpu=True)) == FAIL


def test_weights_are_the_manifests(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "gate.onnx").write_bytes(b"this year's")
    good = hashlib.sha256(b"this year's").hexdigest()
    (weights / "manifest.toml").write_text(f'["gate.onnx"]\nurl = "x"\nsha256 = "{good}"\n')
    assert worst(checks.check_weights(tmp_path)) == OK
    (weights / "gate.onnx").write_bytes(b"last year's")
    assert "gate.onnx is not the manifest's" in said(checks.check_weights(tmp_path))
    (weights / "gate.onnx").unlink()
    assert "gate.onnx is missing" in said(checks.check_weights(tmp_path))
    assert worst(checks.check_weights(tmp_path / "nowhere")) == FAIL


# Nodes


def test_diagnostics_count_items_not_groups():
    reports = (
        status("/Vehicle/Drivers", DiagnosticStatus.ERROR)
        | status("/Vehicle/Drivers/sub_low: board", DiagnosticStatus.ERROR, "not connected")
        | status("/Vehicle/Control/sub_control: arming")
        | status("/Vehicle/Vision/sub_vision: props", DiagnosticStatus.STALE)
    )
    results = checks.check_diagnostics(reports)
    assert [r.level for r in results] == [OK, FAIL, FAIL]
    assert "sub_low: board: not connected" in said(results) and "Its node died" in said(results)
    assert worst(checks.check_diagnostics({})) == FAIL


def test_a_group_without_nodes_is_stale_unless_it_is_not_here():
    reports = status("/Vehicle/Acoustics", DiagnosticStatus.STALE) | status("/Vehicle/A/a: b")
    assert "Acoustics: no node reports" in said(checks.check_diagnostics(reports))
    assert worst(checks.check_diagnostics(reports, {"Acoustics"})) == OK


def test_a_flood_of_diagnostics_stays_on_the_screen():
    reports = {}
    for i in range(30):
        reports |= status(f"/Vehicle/Other/node: {i}", DiagnosticStatus.WARN, "odd")
    reports |= status("/Vehicle/Other/z", DiagnosticStatus.ERROR, "broken")
    results = checks.check_diagnostics(reports)
    assert len(results) < 12 and "broken" in said(results) and "and 23 more" in said(results)


def test_services_of_what_is_fitted():
    assert (
        worst(checks.check_services(["launch_torpedo", "set_dropper"], ["torpedoes", "droppers"]))
        == OK
    )
    assert "launch_torpedo" in said(
        checks.check_services(["set_dropper"], ["torpedoes", "droppers"])
    )
    assert checks.check_services([], ["hydrophones"]) == []


def test_gains():
    files = {
        "gains.yaml": {"gains.x.kp": 1.08, "model.mass": [70.0, 75.0, 110.0]},
        "gains_sim.yaml": {"gains.x.kp": 2.0, "model.mass": [50.0, 60.0, 70.0], "lead": 0.25},
        "vehicle.yaml": {"thrusters.fwd.health": 1.0, "lead": 0.05},
    }
    live = {"gains.x.kp": 1.08, "model.mass": [70.0, 75.0, 110.0], "other": True}
    live |= {"thrusters.fwd.health": 1, "lead": 0.05}
    assert worst(checks.check_gains(live, files, sim=False)) == OK
    tuned = checks.check_gains(live | {"gains.x.kp": 1.2}, files, sim=False)
    assert worst(tuned) == WARN and "differs from control/gains.yaml in gains.x.kp" in said(tuned)
    assert "control/vehicle.yaml" not in said(tuned)
    # Written into gains.yaml, a dead thruster would be well again with another profile.
    dead = said(checks.check_gains(live | {"thrusters.fwd.health": 0.0}, files, sim=False))
    assert "differs from control/vehicle.yaml in thrusters.fwd.health" in dead
    assert (
        "write that into config/control/vehicle.yaml" in dead and "from control/gains" not in dead
    )
    # Nor is it to go there by habit
    dead = {"thrusters.fwd.health": 0.0}
    habit = files | {"gains.yaml": files["gains.yaml"] | dead}
    warned = said(checks.check_gains(live | dead, habit, sim=False))
    assert "control/gains.yaml has thrusters.fwd.health, which another profile would not" in warned
    assert "move that into config/control/vehicle.yaml" in warned
    simulated = files["vehicle.yaml"] | files["gains_sim.yaml"]
    assert worst(checks.check_gains(simulated, files, sim=False)) == FAIL
    assert worst(checks.check_gains(simulated, files, sim=True)) == OK
    assert worst(checks.check_gains({}, files, sim=False)) == FAIL


# The computer

GB = 1e9


@pytest.mark.parametrize(
    "recorder, on, free, required, level, words",
    [
        (
            {"bytes_per_second": "15000000"},
            True,
            60 * GB,
            True,
            OK,
            "recording 15 MB/s, 60 GB free: 61 min",
        ),
        ({"bytes_per_second": "15000000"}, True, 20 * GB, True, FAIL, "17 min"),
        ({"bytes_per_second": "0"}, True, 60 * GB, True, FAIL, "no bag grows"),
        ({"bytes_per_second": "0"}, False, 60 * GB, True, FAIL, "recording is off"),
        ({"bytes_per_second": "0"}, False, 60 * GB, False, OK, "as asked"),
        (None, None, 60 * GB, True, FAIL, "nothing records"),
        (None, None, 9 * GB, False, FAIL, "only 9 GB free"),
    ],
)
def test_recording(recorder, on, free, required, level, words):
    results = checks.check_recording(recorder, on, free, required)
    assert worst(results) == level and words in said(results)


# `chronyc -n -c tracking`: synchronised to a router, to nothing but itself, and not at all
TRACKING = "C0A80501,192.168.5.1,3,1797998697.6,{offset},-0.0032,0.0019,-11.3,-0.1,1.6,0.1,0.006,64.4,Normal\n"
LOCAL = "7F7F0101,127.127.1.1,10,1797998697.6,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,Normal\n"


def test_clock():
    now, written = 1_800_000_000.0, 1_790_000_000.0
    good = host.clock(TRACKING.format(offset=0.0007))
    assert worst(checks.check_clock(good, now, written, vehicle=True)) == OK
    alone = host.clock(LOCAL)
    results = checks.check_clock(alone, now, written, vehicle=True)
    # The date is there to be compared with a watch.
    assert alone.local and worst(results) == OK and "2027-01-1" in said(results)
    behind = host.clock(TRACKING.format(offset=-7200.0))
    assert "7200 s off" in said(checks.check_clock(behind, now, written, vehicle=True))
    # Booted with last week's time: before the code it runs was written
    assert "newer than that" in said(
        checks.check_clock(alone, written - 1e6, written, vehicle=True)
    )
    assert host.clock("506 Cannot talk to daemon\n") is None
    assert "chronyd does not answer" in said(checks.check_clock(None, now, written, vehicle=True))


def fill(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


JETSON = {
    "etc/nv_tegra_release": "# R39 (release), REVISION: 2.0",
    "etc/nvpmodel.conf": "< POWER_MODEL ID=0 NAME=MAXN >\nCPU_ONLINE CORE_0 1\n< POWER_MODEL ID=2 NAME=MODE_30W >\n",
    "var/lib/nvpmodel/status": "pmode:0000 fmode:quiet",
    "sys/class/devfreq/17000000.gpu/cur_freq": "306000000",
    "sys/class/thermal/thermal_zone0/type": "cpu-thermal",
    "sys/class/thermal/thermal_zone0/temp": "51250",
    "sys/class/thermal/thermal_zone8/type": "tj-thermal",
    "sys/class/thermal/thermal_zone8/temp": "54500",
    "sys/class/thermal/cooling_device0/type": "cpufreq-cpu0",
    "sys/class/thermal/cooling_device0/cur_state": "0",
    "sys/class/thermal/cooling_device9/type": "pwm-fan",
    "sys/class/thermal/cooling_device9/cur_state": "3",
    "sys/class/hwmon/hwmon2/name": "pwmfan",
    "sys/class/hwmon/hwmon2/pwm1": "255",
    "sys/class/hwmon/hwmon4/oc3_event_cnt": "0",
}


@pytest.mark.parametrize(
    "changes, level, words",
    [
        ({}, OK, "GPU up, MAXN, 54 C"),
        ({"var/lib/nvpmodel/status": "pmode:0002"}, WARN, "power mode MODE_30W, not MAXN"),
        ({"sys/class/thermal/thermal_zone8/temp": "95000"}, FAIL, "95 C in tj-thermal"),
        ({"sys/class/thermal/cooling_device0/cur_state": "4"}, FAIL, "for the heat: cpufreq-cpu0"),
        ({"sys/class/hwmon/hwmon2/pwm1": "77"}, WARN, "the fan is at 30%"),
        ({"sys/class/hwmon/hwmon4/oc3_event_cnt": "12"}, WARN, "slowed itself 12 times"),
    ],
)
def test_jetson(tmp_path, changes, level, words):
    fill(tmp_path, JETSON | changes)
    results = checks.check_jetson(host.jetson(tmp_path), removes_shared_memory=False)
    assert worst(results) == level and words in said(results)


def test_a_jetson_without_its_gpu(tmp_path):
    fill(tmp_path, {k: v for k, v in JETSON.items() if "devfreq" not in k})
    assert "reboot" in said(checks.check_jetson(host.jetson(tmp_path), False))
    assert host.jetson(tmp_path / "elsewhere") is None
    assert worst(checks.check_jetson(None, None)) == WARN


def test_logind_must_not_delete_the_stacks_shared_memory(tmp_path):
    fill(tmp_path, JETSON)
    results = checks.check_jetson(host.jetson(tmp_path), removes_shared_memory=True)
    assert worst(results) == FAIL and "last SSH session" in said(results)


def test_a_second_ft232_may_have_the_imus_name(tmp_path):
    ids = {"1-1": ("0403", "6001"), "1-2": ("0403", "6001"), "1-3": ("046d", "085c")}
    for device, (vendor, product) in ids.items():
        folder = f"sys/bus/usb/devices/{device}"
        fill(tmp_path, {f"{folder}/idVendor": vendor, f"{folder}/idProduct": product})
    assert host.ft232_adapters(tmp_path) == 2
    assert worst(checks.check_adapters(2)) == WARN and checks.check_adapters(1) == []


def process(root, pid, parent, name, *command):
    fill(
        root / "proc" / str(pid),
        {"stat": f"{pid} ({name}) S {parent} 1 1", "cmdline": "\0".join(command)},
    )


def test_a_launch_that_dies_with_its_ssh_session(tmp_path):
    ros2 = f"{tmp_path}/.pixi/envs/jetson/bin/ros2"
    launch = ("python", ros2, "launch", "sub_bringup", "pool_test_launch.py")
    process(tmp_path, 1, 0, "systemd", "/sbin/init")
    process(tmp_path, 10, 1, "sshd", "sshd: avbotz")
    process(tmp_path, 11, 10, "bash", "-bash")
    process(tmp_path, 12, 11, "pixi", "pixi", "run", "up")
    process(tmp_path, 13, 12, "python", *launch)
    process(tmp_path, 14, 11, "python", "python", ros2, "topic", "echo", "launch")
    assert host.launches(tmp_path, tmp_path) == [host.Launch(13, over_ssh=True)]
    assert worst(checks.check_launch(host.launches(tmp_path, tmp_path))) == FAIL
    # In tmux it stays.
    process(tmp_path, 11, 15, "bash", "-bash")
    process(tmp_path, 15, 10, "tmux: server", "tmux")
    assert host.launches(tmp_path, tmp_path) == [host.Launch(13, over_ssh=False)]
    # 1000 s after the boot, in the kernel's hundredths
    fields = "15 " + "0 " * 17 + f"{1000 * os.sysconf('SC_CLK_TCK')} 0"
    fill(tmp_path / "proc", {"stat": "cpu 1\nbtime 1700000000\n", "13/stat": f"13 (py) S {fields}"})
    assert host.launches(tmp_path, tmp_path)[0].started == 1700001000.0
    # Another checkout's is not ours.
    assert host.launches(tmp_path / "other", tmp_path) == []


def package(root, name, *sources, built=None, status="0"):
    """In src/, with these files, and its build that began at `built`."""
    fill(root / "src" / name, {"package.xml": f"<package><name>{name}</name></package>"})
    fill(root / "src" / name, dict.fromkeys(sources, ""))
    for file in (root / "src" / name).rglob("*"):
        os.utime(file, (1e9, 1e9))
    if built:
        build = root / "build" / name
        fill(build, {"colcon_command_prefix_build.sh.env": "", "colcon_build.rc": status})
        os.utime(build / "colcon_command_prefix_build.sh.env", (built, built))
        os.utime(build / "colcon_build.rc", (built + 60, built + 60))


def test_what_was_not_built(tmp_path):
    package(tmp_path, "sub_control", "src/a.cpp", "test/test_a.cpp", "scripts/b.py", built=2e9)
    package(tmp_path, "sub_low", "src/c.cpp", built=2e9)
    package(tmp_path, "sub_sim", "src/d.cpp")  # not on the vehicle
    assert workspace.unbuilt(tmp_path) == []
    for file in (
        "sub_control/src/a.cpp",
        "sub_control/test/test_a.cpp",
        "sub_control/scripts/b.py",
    ):
        os.utime(tmp_path / "src" / file, (2e9 + 9, 2e9 + 9))
    # Python needs no build, and no stack runs a test.
    assert workspace.unbuilt(tmp_path) == ["src/sub_control/src/a.cpp"]
    # Another package's build, as sync-mission does one, is no help.
    package(tmp_path, "sub_low", "src/c.cpp", built=2.1e9)
    assert workspace.unbuilt(tmp_path) == ["src/sub_control/src/a.cpp"]

    package(tmp_path, "sub_control", "src/a.cpp", built=2.1e9, status="2")
    package(tmp_path, "sub_new", "src/e.cpp")
    failed, never = workspace.unbuilt(tmp_path)
    assert failed.startswith("sub_control, whose build failed") and never.startswith("sub_new,")
    results = checks.check_code("abc", [], [failed, never])
    assert worst(results) == FAIL and "sub_control" in said(results)
    # On a laptop somebody may be at work on it.
    assert worst(checks.check_code("abc", [], [failed], sim=True)) == WARN


def test_what_the_stack_runs_is_older(tmp_path):
    """Built, and not restarted."""
    fill(tmp_path / "src", {"a/a.py": "", "a/b.yaml": "", "a/test/c.py": "", "a/README.md": ""})
    os.utime(tmp_path / "src/a/a.py", (1e9, 1e9))
    assert workspace.newer(tmp_path, 1.5e9) == ["src/a/b.yaml"]

    program = tmp_path / "install/lib/sub_low/sub_low"
    program.parent.mkdir(parents=True)
    shutil.copy("/bin/bash", program)
    with subprocess.Popen([program, "-c", "read"], stdin=subprocess.PIPE) as running:
        try:
            assert host.replaced(tmp_path) == []
            shutil.copy("/bin/bash", tmp_path / "new")
            (tmp_path / "new").replace(program)
            assert host.replaced(tmp_path) == ["sub_low"]
        finally:
            running.kill()
    results = checks.check_running(["sub_low"], ["src/a/b.yaml"])
    assert [r.level for r in results] == [FAIL, WARN] and "restart" in said(results)


def test_the_code_that_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert workspace.describe(tmp_path) is None
    deployed = tmp_path / workspace.DEPLOYED
    fill(tmp_path / "src", {"a.cpp": "", "b.py": ""})
    nothing = hashlib.sha256(b"").hexdigest()
    files = f"{nothing}  src/a.cpp\n{nothing}  src/b.py\n"
    fill(deployed, {"version": "pool-1-gabc-dirty\n", "head": "", "changes.diff": "+fix\n"})
    fill(deployed, {"files": files})
    assert workspace.describe(tmp_path) == "pool-1-gabc-dirty"
    assert workspace.changes(tmp_path) == "+fix\n"
    fill(tmp_path / "src", {"b.py": "tuned", "new.yaml": ""})
    os.utime(tmp_path / "src" / "b.py", (1e9, 1e9))  # by a clock that went back
    assert workspace.edited(tmp_path) == ["src/b.py", "src/new.yaml"]
    assert workspace.describe(tmp_path) == "pool-1-gabc-dirty+edited"
    results = checks.check_code("abc", ["src/b.py"], [])
    assert worst(results) == WARN and "src/b.py" in said(results)

    results = checks.check_code("abc", [], [], unfinished=True)
    assert worst(results) == FAIL and "rollback" in said(results)


# All of it


class FakeStack:
    """The vehicle's topics, parameters and services, from one process, in a context of its own."""

    def __init__(self, without=(), sim=False):
        """`sim`: a headless simulator, without cameras."""
        if sim:
            without = (*without, "sub_vision", *(f"{c}/camera_info" for c in preflight.CAMERAS))
        self.context = rclpy.Context()
        rclpy.init(args=[], context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        nodes = ("sub_control", "sub_vision", "sub_mission_restart", "recorder", "sub_low")
        nodes += ("sim_kill_switch",) if sim else ()  # the referee may come seconds later
        self.nodes = {name: self._node(name) for name in nodes if name not in without}
        everything = preflight.streams(load_vehicle("marlin_v3"), sim)
        self.sent = [s.topic for s in everything if s.topic not in without]
        any_node = self.nodes["sub_control"]
        for s in everything:
            if s.topic in self.sent:
                kind = preflight.TYPES[s.topic]
                publisher = any_node.create_publisher(kind, s.topic, 10)
                any_node.create_timer(1.0 / s.rate, lambda k=kind, p=publisher: self._send(k, p))
        files = preflight.control_files()
        for name, value in (files["vehicle.yaml"] | files["gains.yaml"]).items():
            any_node.declare_parameter(name, value)
        if vision := self.nodes.get("sub_vision"):
            vision.declare_parameter("course_map", "")
            vision.declare_parameter("start_heading", math.nan)
        if recorder := self.nodes.get("recorder"):
            recorder.declare_parameter("record", True)
            recorder.declare_parameter("problem", "")
        if supervisor := self.nodes.get("sub_mission_restart"):
            values = {
                "mission": "competition",
                "role": "SURVEY",
                "start_heading": 0.0,
                "left_role": "",
                "run_time": 900.0,
            }
            for name, value in (values | {"capabilities": ["torpedoes", "droppers"]}).items():
                supervisor.declare_parameter(name, value)
        for topic, value in (("kill_switch", True), ("control/armed", False)):
            any_node.create_publisher(Bool, topic, latched).publish(Bool(data=value))
        any_node.create_publisher(ControllerStatus, "control/status", 1)
        any_node.create_service(LaunchTorpedo, "launch_torpedo", lambda _, answer: answer)
        any_node.create_service(SetDropper, "set_dropper", lambda _, answer: answer)
        if sim:
            clock = any_node.create_publisher(Clock, "/clock", 10)
            now = any_node.get_clock().now
            any_node.create_timer(0.02, lambda: clock.publish(Clock(clock=now().to_msg())))
        reports = any_node.create_publisher(DiagnosticArray, "/diagnostics_agg", 10)
        any_node.create_timer(0.5, lambda: reports.publish(DiagnosticArray(status=self._reports())))
        self.closing = threading.Event()
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        while not self.closing.is_set():
            self.executor.spin_once(timeout_sec=0.05)

    def _node(self, name):
        node = Node(name, namespace="/marlin_v3", context=self.context)
        self.executor.add_node(node)
        return node

    def _send(self, kind, publisher):
        msg = kind()
        if hasattr(msg, "header"):
            msg.header.stamp = self.nodes["sub_control"].get_clock().now().to_msg()
        publisher.publish(msg)

    def _reports(self):
        gate = status(
            "/Vehicle/Vision/sub_vision: gate_pose", provider="onnxruntime/cpu", p50_ms=600
        )
        bag = status(
            f"/Vehicle/Recording/{preflight.RECORDER}", DiagnosticStatus.WARN, bytes_per_second=1000
        )
        reports = gate | bag if "sub_vision" in self.nodes else bag
        return list(reports.values())

    def close(self):
        self.closing.set()
        self.thread.join(timeout=5.0)
        for node in self.nodes.values():
            node.destroy_node()  # or it is still found for a while
        rclpy.shutdown(context=self.context)


def run_preflight(tmp_path, capsys, *options):
    (tmp_path / "weights").mkdir(exist_ok=True)
    (tmp_path / "weights" / "manifest.toml").write_text("")
    code = preflight.main(
        ["--seconds", "2", "--root", str(tmp_path), "--file", str(tmp_path / "run.env"), *options]
    )
    out = capsys.readouterr().out
    print(out, file=sys.stderr)
    return code, out


def test_a_stack_with_holes(tmp_path, capsys):
    stack = FakeStack(without=("imu/data", "recorder"))
    try:
        code, out = run_preflight(tmp_path, capsys)
    finally:
        stack.close()
    assert code == 1
    assert "FAIL  sensors  no imu/data" in out and "FAIL  bags" in out
    # sub_vision was never told where the gate is, which the mission was.
    assert "sub_vision has the gate UNKNOWN" in out
    # And what is there was checked.
    assert "competition, SURVEY & Repair, gate AHEAD" in out
    assert "gains.yaml" in out and "1 network on onnxruntime/cpu" in out
    assert "actuator services up" in out and "switch   killed" in out
    assert len(out.splitlines()) < 50


def test_a_headless_simulator_passes(tmp_path, capsys):
    """It has no cameras, no networks to have weights for, and need not record."""
    stack = FakeStack(sim=True)
    try:
        code, out = run_preflight(tmp_path, capsys, "--sim")
    finally:
        stack.close()
    assert code == 0, out
    assert "WARN  cameras  no front_camera/camera_info" in out and "headless" in out
    assert "weights" not in out and "recorder" not in out


def test_a_mission_whose_file_was_broken(tmp_path):
    """With sub_mission's own program, which knows its nodes."""
    if not os.path.exists(f"{get_package_prefix('sub_mission')}/lib/sub_mission/mission"):
        pytest.skip("sub_mission is not built")
    good = '<root BTCPP_format="4" main_tree_to_execute="M"><BehaviorTree ID="M">{}</BehaviorTree></root>'
    fill(tmp_path, {"good.xml": good.format("<AlwaysSuccess/>"), "bad.xml": good.format("<Mvoe/>")})
    assert workspace.mission_error(str(tmp_path / "good.xml")) == ""
    assert "Mvoe" in workspace.mission_error(str(tmp_path / "bad.xml"))
    assert workspace.mission_error("gaet").endswith("gaet.xml' does not exist.")
    assert workspace.mission_error("") == ""


def test_looking_at_a_mission_cannot_start_it(tmp_path, monkeypatch):
    """Python is not built, sub_mission is: it may be from before it could be asked for a check."""
    program = tmp_path / "lib/sub_mission/mission"
    fill(tmp_path, {"lib/sub_mission/mission": f"#!/bin/bash\nenv >{tmp_path}/env\nexit 3\n"})
    program.chmod(0o755)
    monkeypatch.setattr(workspace, "get_package_prefix", lambda _: str(tmp_path))
    assert workspace.mission_error("gate") == "it ends with 3"
    assert "ROS_AUTOMATIC_DISCOVERY_RANGE=OFF\n" in (tmp_path / "env").read_text()


def test_nothing_runs(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(host, "launches", lambda _: [])  # another's here, on another ROS domain
    code, out = run_preflight(tmp_path, capsys)
    assert code == 1
    # A laptop does not hear the vehicle.
    assert "NOTHING RUNS as /marlin_v3" in out and "this is not the vehicle. There: ssh " in out
    assert "0 weights match" in out
    assert "start" in said(checks.check_nothing("marlin_v3", False, vehicle=True, sim=False))
    assert "DOES NOT ANSWER" in said(checks.check_nothing("marlin_v3", True, True, False))


def test_run_config_sets_the_running_stack(tmp_path, capsys):
    path = tmp_path / "run.env"
    stack = FakeStack()
    try:
        assert run_config.main(["search", "tails", "12:30", "no-record", "--file", str(path)]) == 0
        supervisor = stack.nodes["sub_mission_restart"]
        assert supervisor.get_parameter("role").value == "SEARCH"
        assert supervisor.get_parameter("start_heading").value == pytest.approx(math.pi)
        assert supervisor.get_parameter("run_time").value == 750.0
        heading = stack.nodes["sub_vision"].get_parameter("start_heading").value
        assert heading == pytest.approx(math.pi)
        assert stack.nodes["recorder"].get_parameter("record").value is False
        out = capsys.readouterr().out
        assert "SEARCH & Rescue" in out and "BEHIND" in out and "competition" in out
        # The file's mission is not the one it runs: nobody chose that one here.
        assert "SAVED FOR ITS NEXT START is something else" in out

        assert run_config.main(["competition", "ahead", "--file", str(path)]) == 0
        supervisor.set_parameters([rclpy.Parameter("role", value="SURVEY")])
        # Without hydrophones no node takes "no pinger", nor needs to.
        assert run_config.main(["--apply", "--file", str(path)]) == 0, capsys.readouterr().out
        assert supervisor.get_parameter("role").value == "SEARCH"
        assert "RESTART" not in capsys.readouterr().out
    finally:
        stack.close()
    assert run_config.load(path)["role"] == "SEARCH"


def test_run_config_leaves_the_simulators_vehicle_as_it_lies(tmp_path, capsys):
    path = tmp_path / "run.env"
    stack = FakeStack(sim=True)
    try:
        code = run_config.main(["search", "tails", "--file", str(path)])
        supervisor = stack.nodes["sub_mission_restart"]
        assert code == 1 and supervisor.get_parameter("role").value == "SEARCH"
        assert supervisor.get_parameter("start_heading").value == 0.0
        assert "ONLY AFTER A RESTART: gate" in capsys.readouterr().out
    finally:
        stack.close()
    assert run_config.load(path)["start_heading"] == "3.14159"  # which stack.sh makes a coin of


@pytest.mark.parametrize("launches", [[], [host.Launch(13, over_ssh=False)]])
def test_run_config_on_a_laptop_does_not_change_the_vehicles_next_run(
    tmp_path, capsys, monkeypatch, launches
):
    """In a shell that was opened to its network, also with a simulator in another one. The vehicle's
    next start would not know of it."""
    monkeypatch.setattr(host, "hears_others", lambda: True)
    monkeypatch.setattr(host, "launches", lambda _: launches)
    path = tmp_path / "run.env"
    stack = FakeStack()
    try:
        assert run_config.main(["search", "tails", "--file", str(path)]) == 2
        assert stack.nodes["sub_mission_restart"].get_parameter("role").value == "SURVEY"
        out, err = capsys.readouterr()
        assert "runs on another computer" in out and "SURVEY & Repair" in out
        assert "ssh avbotz@" in out and "run -e jetson run_config search tails" in out
        assert "nothing was changed" in err and not path.exists()
    finally:
        stack.close()


def test_run_config_sends_nobody_to_the_vehicle_for_a_simulator(tmp_path, capsys, monkeypatch):
    """Found from a shell that is open to the vehicle's network."""
    monkeypatch.setattr(host, "hears_others", lambda: True)
    stack = FakeStack(sim=True)
    try:
        assert run_config.main(["search", "--file", str(tmp_path / "run.env")]) == 2
        assert stack.nodes["sub_mission_restart"].get_parameter("role").value == "SURVEY"
        out = capsys.readouterr().out
        assert "a shell without THALASSIC_DISCOVERY" in out and "ssh" not in out
    finally:
        stack.close()


def test_a_mission_that_is_refused_says_why(tmp_path, capsys, monkeypatch):
    """Not only that some log does."""
    monkeypatch.setattr(workspace, "mission_error", lambda _: "Error at line 7")
    path = tmp_path / "run.env"
    stack = FakeStack()
    refusal = SetParametersResult(successful=False, reason="its log says why")
    stack.nodes["sub_mission_restart"].add_on_set_parameters_callback(lambda _: refusal)
    try:
        assert run_config.main(["gate", "search", "no-record", "--file", str(path)]) == 1
    finally:
        stack.close()
    out = capsys.readouterr().out
    assert "REFUSED, and not changed: mission gate does not load: Error at line 7" in out
    assert "its log" not in out and out.count("REFUSED") == 1
    saved = run_config.load(path)
    assert (saved["mission"], saved["role"], saved["record"]) == ("none", "SURVEY", "false")


def test_a_node_that_is_found_late_takes_the_change_too(tmp_path, capsys):
    """On a busy computer the last ones turn up seconds after the others."""
    stack = FakeStack(without=("recorder",))

    def appear():
        recorder = stack.nodes["recorder"] = stack._node("recorder")
        recorder.declare_parameter("record", True)

    late = threading.Timer(run_config.SETTLE + 1.0, appear)
    late.start()
    try:
        # "ahead", as its sub_vision was not told where the gate is
        assert run_config.main(["ahead", "no-record", "--file", str(tmp_path / "run.env")]) == 0
        assert stack.nodes["recorder"].get_parameter("record").value is False
        assert "ONLY AFTER A RESTART" not in capsys.readouterr().out
    finally:
        late.join()
        stack.close()
