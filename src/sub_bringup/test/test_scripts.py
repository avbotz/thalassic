"""scripts/ and deploy/jetson/setup.sh against a checkout, a vehicle and an operating system made of
temporary folders, with stand-ins for ssh, pixi, systemctl and the like. Only processes started from
those folders are ever signalled."""

import importlib.util
import os
import pty
import shutil
import signal
import subprocess
import time
import tomllib
from pathlib import Path

import pytest
import rclpy
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from sub_bringup import run_config, workspace

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("bags", REPO / "scripts" / "bags.py")
bags = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bags)

needs_rsync = pytest.mark.skipif(not shutil.which("rsync"), reason="no rsync")


def program(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def fill(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def run(*command, env=None, cwd=None, stdin=None) -> subprocess.CompletedProcess:
    """Both outputs as one, in stdout."""
    return subprocess.run(
        [str(word) for word in command],
        env=env,
        cwd=cwd,
        input=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
        check=False,
    )


def test_every_script_has_help_and_refuses_nonsense(tmp_path):
    """From any directory. scripts/setup.sh and vehicle.sh are not run but sourced."""
    # Copies, without pixi and colcon: one that took nonsense for a host once built this workspace.
    root = tmp_path / "thalassic"
    for folder in ("scripts", "deploy"):
        shutil.copytree(REPO / folder, root / folder)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    scripts = [
        p for p in (root / "scripts").glob("*.sh") if p.name not in ("setup.sh", "vehicle.sh")
    ]
    for script in [*scripts, root / "deploy/jetson/setup.sh", root / "deploy/udev/reload.sh"]:
        help = run(script, "--help", cwd=tmp_path, env=env)
        assert help.returncode == 0 and help.stdout.startswith("usage: "), script
        assert "set -euo pipefail" in script.read_text(), script
        nonsense = run(script, "--nonsense", cwd=tmp_path, env=env)
        assert nonsense.returncode != 0 and nonsense.stdout.startswith("usage: "), script


@pytest.mark.parametrize(
    "environment, given, found",
    [
        ("dev", {}, ("LOCALHOST", "0")),  # not empty: the ros2 command takes only a number
        ("dev", {"THALASSIC_DISCOVERY": "SUBNET"}, ("SUBNET", "1")),
        # Typed in a pixi shell, which has set the one above
        ("dev", {"THALASSIC_DISCOVERY": "SUBNET", "ROS_DOMAIN_ID": "0"}, ("SUBNET", "1")),
        ("dev", {"ROS_DOMAIN_ID": "215"}, ("LOCALHOST", "215")),  # a test's, or a batch's
        ("jetson", {}, ("SUBNET", "1")),
    ],
)
def test_a_laptop_is_not_heard_by_the_vehicle_unasked(environment, given, found):
    """A simulator's kill switch would start its mission. Nor may one with an old checkout, which
    looks all over the network in domain 0."""
    feature = tomllib.loads((REPO / "pixi.toml").read_text())["feature"][environment]
    names = ("ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_DOMAIN_ID")
    values = [feature["activation"]["env"][name] for name in names]
    # What ROS's own activation leaves, which comes before ours
    env = {"PATH": "/usr/bin:/bin", names[0]: "SUBNET"} | given
    printed = run("bash", "-c", "\n".join(f'echo "{value}"' for value in values), env=env).stdout
    assert tuple(printed.split("\n")[:-1]) == found


# scripts/stack.sh

# Ends its nodes at SIGINT, like the real one, and leaves them at SIGTERM.
ROS2 = """#!/usr/bin/env python3
import os, signal, subprocess, sys, time
root = os.environ["CHECKOUT"]
with open(f"{root}/launched", "a") as log:
    print(*sys.argv[1:], file=log)
if "fail:=true" in sys.argv:
    sys.exit("there is no launch argument fail")
nodes = [f"{root}/install/lib/sub_control/sub_control", f"{root}/.pixi/envs/default/lib/robot_localization/ekf_node"]
children = [subprocess.Popen([node, "--ros-args"]) for node in nodes]
def interrupted(*_):
    for child in children:
        child.terminate()
        child.wait()
    sys.exit(0)
if signal.getsignal(signal.SIGINT) != signal.SIG_IGN:  # else launch is deaf to it, too
    signal.signal(signal.SIGINT, interrupted)
if "gains:=nope.yaml" in sys.argv:
    print("[ERROR] [launch]: Caught exception in launch (see debug for traceback): there is no nope.yaml")
    print("Traceback (most recent call last):\\n" + "  of something else\\n" * 30, flush=True)
    time.sleep(2.0)
    interrupted()
while True:
    time.sleep(0.05)
"""
NODE = "#!/bin/bash\nwhile :; do sleep 0.1; done\n"
STUBBORN = "#!/bin/bash\ntrap '' INT TERM\nwhile :; do sleep 0.1; done\n"
# Answers `systemctl show`, runs what the unit would, and records the rest.
SYSTEMCTL = """#!/bin/bash
if [ "$1" = show ]; then
  case "$3" in
  WorkingDirectory) echo "$UNIT_FOLDER" ;;
  ActiveState) cat "$CHECKOUT/state" ;;
  SubState) kill -0 "$(cat "$CHECKOUT/pid")" 2>/dev/null && echo running || echo auto-restart ;;
  esac
  exit
fi
echo "$*" >>"$CHECKOUT/systemctl"
case "$1" in
start)
  echo active >"$CHECKOUT/state"
  setsid "$CHECKOUT/scripts/stack.sh" run >>"$CHECKOUT/log" 2>&1 </dev/null &
  echo $! >"$CHECKOUT/pid"
  ;;
stop)
  echo inactive >"$CHECKOUT/state"
  kill -INT "$(cat "$CHECKOUT/pid")" 2>/dev/null
  while kill -0 "$(cat "$CHECKOUT/pid")" 2>/dev/null; do sleep 0.1; done
  ;;
esac
"""


class Checkout:
    """The scripts in a folder of their own, and processes that look like its stack's."""

    def __init__(self, root: Path):
        self.root = root
        shutil.copytree(REPO / "scripts", root / "scripts")
        shutil.copytree(REPO / "deploy", root / "deploy")
        environment = root / ".pixi/envs/default"
        self.node = program(root / "install/lib/sub_control/sub_control", NODE)
        self.ekf = program(environment / "lib/robot_localization/ekf_node", NODE)
        self.ros2 = program(environment / "bin/ros2", ROS2)
        bin = root / "bin"
        program(bin / "systemctl", SYSTEMCTL)
        program(bin / "systemd-cat", '#!/bin/bash\nshift\nexec "$@" >>"$CHECKOUT/log" 2>&1\n')
        program(bin / "journalctl", '#!/bin/bash\ncat "$CHECKOUT/log"\n')
        self.shm = root / "shm"
        self.shm.mkdir()
        fill(root, {"state": "inactive", "log": ""})
        self.env = os.environ | {
            "PATH": f"{bin}:{environment / 'bin'}:{os.environ['PATH']}",
            "HOME": str(root),
            "CHECKOUT": str(root),
            "UNIT_FOLDER": "",
            "THALASSIC_SHM": str(self.shm),
            # As in a pixi task
            "PIXI_PROJECT_ROOT": str(root),
            "CONDA_PREFIX": str(environment),
        }
        self.started: list[subprocess.Popen] = []

    def start(self, *command) -> subprocess.Popen:
        words = [str(word) for word in command]
        self.started.append(subprocess.Popen(words, env=self.env, start_new_session=True))
        return self.started[-1]

    def stack(self, *words) -> subprocess.CompletedProcess:
        return run(self.root / "scripts/stack.sh", *words, env=self.env)

    def processes(self) -> list[int]:
        found = []
        for entry in Path("/proc").glob("[0-9]*"):
            try:
                command = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if any(word.startswith(str(self.root).encode()) for word in command[:2]):
                found.append(int(entry.name))
        return found

    def close(self):
        for pid in self.processes():
            os.kill(pid, signal.SIGKILL)
        for process in self.started:
            process.kill()
            process.wait(timeout=5)


@pytest.fixture
def checkout(tmp_path):
    made = Checkout(tmp_path / "thalassic")
    yield made
    made.close()


def wait_until(condition, timeout=15.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.05)


def alive(process: subprocess.Popen) -> bool:
    return process.poll() is None


def test_start_and_stop_without_the_service(checkout):
    fill(
        checkout.root,
        {
            ".config/thalassic/run.env": "# comment\nMISSION=gate\nROLE=SEARCH\nCOURSE_MAP=/gone.yaml\nGAINS=\nRUN_TIME=750"
        },
    )
    assert checkout.stack("status").returncode == 3
    started = checkout.stack("start", "sim", "seed:=3")
    assert started.returncode == 0, started.stdout
    launched = (checkout.root / "launched").read_text()
    assert (
        launched
        == "launch sub_bringup sim_launch.py mission:=gate role:=SEARCH course_map:=none run_time:=750"
        " seed:=3\n"
    )

    status = checkout.stack("status")
    assert status.returncode == 0 and "2 node processes" in status.stdout
    again = checkout.stack("start")
    assert again.returncode == 1 and "already running" in again.stdout

    stopped = checkout.stack("stop")
    assert stopped.returncode == 0, stopped.stdout
    assert checkout.processes() == []


def test_run_config_and_the_next_start_read_the_same(checkout):
    """Also what people wrote in there by hand. What one skips, the other does not promise."""
    path = checkout.root / ".config/thalassic/run.env"
    text = "# MISSION=bins\n Role = SEARCH \ngains=control/x.yaml\r\nBAG_DIR=/a disk/b=c\nRECORD=\ntodo: ask"
    fill(checkout.root, {".config/thalassic/run.env": text})
    found = {name: value for name, value in run_config.load(path).items() if value}
    assert found == {"role": "SEARCH", "gains": "control/x.yaml", "bag_dir": "/a disk/b=c"}
    starts = " ".join(f"{name}:={value}" for name, value in found.items())
    assert f"runs: sim {starts} \n" in checkout.stack("status").stdout


@pytest.mark.parametrize(
    "heading, simulated",
    [
        ("3.14159", "coin_flip:=tails"),
        ("1.5708", "coin_flip:=heads"),
        ("-1.309", "coin_flip:=heads"),
        ("0", "coin_flip:=none"),
        ("nan", "start_heading:=nan"),  # not known: then nobody tells the mission
    ],
)
def test_the_simulator_turns_the_vehicle_as_the_coin_fell(checkout, heading, simulated):
    """Told only where the gate is, the mission turns its back on it: nobody has turned the vehicle."""
    fill(checkout.root, {".config/thalassic/run.env": f"MISSION=gate\nSTART_HEADING={heading}\n"})
    assert f"runs: sim mission:=gate {simulated} \n" in checkout.stack("status").stdout
    checkout.env["TEGRA_RELEASE"] = str(checkout.root / "log")  # any file: this is the vehicle
    status = checkout.stack("status").stdout
    assert f"runs: pool_test mission:=gate start_heading:={heading} \n" in status


def test_stop_interrupts_a_launch_in_a_terminal_as_ctrl_c_does(checkout):
    """Such a launch does not pass a SIGINT on: the terminal sends it to the nodes as well."""
    program(checkout.ros2, ROS2.replace("child.terminate()", "pass"))
    nodes = "#!/bin/bash\ntrap 'exit 0' INT\nwhile :; do sleep 0.1; done\n"
    program(checkout.node, nodes)
    program(checkout.ekf, nodes)
    terminal, side = pty.openpty()
    words = [str(checkout.ros2), "launch", "sub_bringup", "sim_launch.py"]
    checkout.started.append(
        subprocess.Popen(words, env=checkout.env, stdin=side, start_new_session=True)
    )
    wait_until(lambda: len(checkout.processes()) == 3)
    began = time.monotonic()
    assert checkout.stack("stop").returncode == 0
    assert time.monotonic() - began < 5.0 and checkout.processes() == []
    os.close(terminal)
    os.close(side)


def test_stop_ends_a_stack_that_a_script_started_in_the_background(checkout):
    """Such jobs ignore SIGINT, and hand that on."""

    def as_a_shell_does():
        signal.signal(signal.SIGINT, signal.SIG_IGN)

    words = [str(checkout.root / "scripts/stack.sh"), "run", "sim"]
    checkout.started.append(
        subprocess.Popen(
            words,
            env=checkout.env,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            preexec_fn=as_a_shell_does,
        )
    )
    wait_until(lambda: len(checkout.processes()) == 3)
    stopped = checkout.stack("stop")
    assert stopped.returncode == 0 and checkout.processes() == [], stopped.stdout


def test_a_start_that_fails_says_why(checkout):
    failed = checkout.stack("start", "sim", "fail:=true")
    assert failed.returncode == 1 and "there is no launch argument fail" in failed.stdout
    # Also when launch has started some nodes before it sees that, and has more to say after it.
    failed = checkout.stack("start", "sim", "gains:=nope.yaml")
    assert failed.returncode == 1 and "there is no nope.yaml" in failed.stdout, failed.stdout
    assert "started" not in failed.stdout and checkout.processes() == []


def test_half_a_deploy_does_not_start(checkout):
    fill(checkout.root, {"install/deployed/unfinished": ""})
    for command in ("start", "run"):
        refused = checkout.stack(command)
        assert refused.returncode == 1 and "rollback" in refused.stdout
    assert not (checkout.root / "launched").exists()
    status = checkout.stack("status")
    assert status.returncode == 3 and "a deploy was cut off" in status.stdout


def test_the_vehicles_stack_runs_in_its_own_environment(checkout):
    """Not in the one that `pixi run start` has there: on another ROS domain nobody would hear it."""
    checkout.env |= {
        "TEGRA_RELEASE": str(checkout.root / "log"),  # any file
        "PIXI_ENVIRONMENT_NAME": "default",
    }
    for command in ("start", "restart", "run"):
        refused = checkout.stack(command)
        assert refused.returncode == 1 and f"Say: pixi run -e jetson {command}\n" in refused.stdout
    assert not (checkout.root / "launched").exists()
    checkout.env["PIXI_ENVIRONMENT_NAME"] = "jetson"
    assert checkout.stack("start").returncode == 0
    assert "pool_test_launch.py" in (checkout.root / "launched").read_text()


def test_a_service_that_only_tries_again_and_again_is_stopped(checkout):
    checkout.env["UNIT_FOLDER"] = str(checkout.root)
    fill(checkout.root, {".config/thalassic/run.env": "FAIL=true\n"})
    began = time.monotonic()
    failed = checkout.stack("start")
    assert failed.returncode == 1 and "there is no launch argument fail" in failed.stdout
    assert (checkout.root / "systemctl").read_text().endswith("stop thalassic.service\n")
    assert time.monotonic() - began < 30.0


def test_the_service_is_used_where_it_is_installed(checkout):
    checkout.env["UNIT_FOLDER"] = str(checkout.root)
    refused = checkout.stack("start", "mission:=gate")
    assert refused.returncode == 1 and "run.env" in refused.stdout
    started = checkout.stack("start")
    assert started.returncode == 0, started.stdout
    status = checkout.stack("status").stdout
    assert "thalassic.service is active" in status and "2 node processes" in status
    assert checkout.stack("stop").returncode == 0
    assert (
        checkout.root / "systemctl"
    ).read_text() == "start thalassic.service\nstop thalassic.service\n"
    # Another checkout's service is left alone.
    checkout.env["UNIT_FOLDER"] = "/home/avbotz/other"
    fill(checkout.root, {"state": "active"})
    checkout.stack("stop")
    assert (checkout.root / "systemctl").read_text().count("stop") == 1


def test_what_a_crashed_launch_left_is_not_killed_but_named(checkout):
    orphan = checkout.start(checkout.node, "--ros-args")
    # start neither takes it for its own nor adds a second controller.
    for command, code in (("stop", 1), ("start", 1), ("status", 3)):
        answer = checkout.stack(command)
        assert answer.returncode == code, answer.stdout
        assert str(orphan.pid) in answer.stdout and "reset" in answer.stdout
    assert alive(orphan) and checkout.processes() == [orphan.pid]


def test_a_vehicle_that_could_move_is_not_still(checkout, own_domain):
    """By what the stack itself publishes."""
    assert checkout.stack("still").returncode == 0  # nothing runs
    checkout.env["ROS_DOMAIN_ID"] = own_domain
    checkout.start(checkout.node, "--ros-args")
    unknown = checkout.stack("still")
    assert unknown.returncode == 1 and "does not say" in unknown.stdout

    rclpy.init()
    stack = rclpy.create_node("sub_low", namespace="/marlin_v3")
    latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    switch = stack.create_publisher(Bool, "kill_switch", latched)
    armed = stack.create_publisher(Bool, "control/armed", latched)
    try:
        for killed, driving, code in ((True, False, 0), (False, False, 1), (True, True, 1)):
            switch.publish(Bool(data=killed))
            armed.publish(Bool(data=driving))
            answer = checkout.stack("still")
            assert answer.returncode == code, answer.stdout
    finally:
        stack.destroy_node()
        rclpy.shutdown()


def test_a_checkout_behind_a_link_is_the_same(checkout, tmp_path):
    """~/thalassic may lead to another disk; processes are known by the path they were started from."""
    link = tmp_path / "link"
    link.symlink_to(checkout.root)
    checkout.start(checkout.node, "--ros-args")
    checkout.env["THALASSIC_ROOT"] = str(link)  # as deploy.sh names it
    answer = checkout.stack("status")
    assert str(checkout.node) in answer.stdout


def test_reset_ends_this_checkouts_stack_and_nothing_else(checkout, tmp_path):
    other = Checkout(tmp_path / "thalassic2")  # begins with the same path
    try:
        stubborn = program(checkout.root / "install/lib/sub_vision/sub_vision", STUBBORN)
        launch = checkout.start(checkout.ros2, "launch", "sub_bringup", "sim_launch.py")
        wait_until(lambda: len(checkout.processes()) == 3)
        ours = [
            launch,
            checkout.start(checkout.node, "--ros-args"),
            checkout.start(checkout.ekf, "--ros-args"),
            checkout.start(stubborn, "--ros-args"),
            # Python nodes, and the daemon of the ros2 command
            checkout.start("python3", "-c", "import time; time.sleep(60)"),
        ]
        environment = checkout.root / ".pixi/envs/default"
        compiler = program(environment / "lib/gcc/cc1plus", NODE)
        others = [
            checkout.start(compiler, "-quiet"),
            ours.pop(),  # some python, not from here
            other.start(other.node, "--ros-args"),
            other.start(other.ros2, "launch", "sub_bringup", "sim_launch.py"),
        ]
        wait_until(lambda: len(other.processes()) == 4)

        reset = checkout.stack("reset")
        assert reset.returncode == 0, reset.stdout
        assert "SIGKILL to:" in reset.stdout and "sub_vision" in reset.stdout
        for process in ours:
            process.wait(timeout=5)
        assert all(alive(process) for process in others)
        assert len(other.processes()) == 4
        assert checkout.stack("reset").returncode == 0  # with nothing to do
    finally:
        other.close()


def test_reset_keeps_shared_memory_that_is_in_use(checkout):
    names = (
        "fastrtps_dead",
        "sem.fastrtps_dead",
        "fastrtps_mapped",
        "fastrtps_open_el",
        "marlin_v3-stack.1000.0",
    )
    for name in names:
        (checkout.shm / name).write_bytes(b"\0" * 4096)
    user = checkout.start(
        "python3",
        "-c",
        "import mmap, sys, time\n"
        "mapped = open(sys.argv[1], 'r+b'); view = mmap.mmap(mapped.fileno(), 4096); mapped.close()\n"
        "opened = open(sys.argv[2]); open(sys.argv[3], 'w').close(); time.sleep(60)",
        checkout.shm / "fastrtps_mapped",
        checkout.shm / "fastrtps_open_el",
        checkout.root / "ready",
    )
    wait_until((checkout.root / "ready").exists)
    reset = checkout.stack("reset")
    assert "2 files removed, 2 in use and kept" in reset.stdout
    left = sorted(path.name for path in checkout.shm.iterdir())
    assert left == ["fastrtps_mapped", "fastrtps_open_el", "marlin_v3-stack.1000.0"]
    user.kill()
    user.wait()
    assert "2 files removed, 0 in use" in checkout.stack("reset").stdout


# scripts/deploy.sh and bags.py fetch: an ssh that runs the command in another home

SSH = """#!/bin/bash
while [[ $1 == -* ]]; do
  [ "$1 $2" != "-O exit" ] || exit 0
  shift 2
done
shift # the host
cd "$VEHICLE_HOME"
if [ -e unplugged ]; then
  echo "ssh: connect to host vehicle port 22: No route to host" >&2
  exit 255
fi
unset PIXI_PROJECT_ROOT CONDA_PREFIX
HOME=$VEHICLE_HOME CHECKOUT=$VEHICLE_HOME/thalassic PATH=$VEHICLE_HOME/bin:$PATH exec bash -c "$*"
"""
# "Builds" by copying a source; a broken one fails.
PIXI = """#!/bin/bash
echo "$* cache=${PIXI_CACHE_DIR:-} offline=${PIXI_OFFLINE:-}" >>"$HOME/pixi"
case "$*" in
  --version) echo "pixi 0.83.0" ;;
  *build) mkdir -p build install && ! grep broken src/a.cpp && cp src/a.cpp build/program ;;
esac
"""
# On the vehicle: breaks off in the middle of what has the words in $HOME/cut on its command line.
RSYNC = """#!/bin/bash
if [ -e "$HOME/cut" ] && [[ "$*" == *$(cat "$HOME/cut")* ]]; then
  rm "$HOME/cut"
  case "$*" in
    *--server*) touch "$HOME/unplugged" ;;
    *) /usr/bin/rsync --exclude=/src "$@" ;;
  esac
  exit 20
fi
exec /usr/bin/rsync "$@"
"""
LOCK = """version: 7
environments:
  default:
    packages:
      linux-64:
      - conda: https://prefix.dev/ruff-{dev}.conda
  jetson:
    packages:
      jetson:
      - conda: https://prefix.dev/onnxruntime-{jetson}.conda
packages:
- conda: https://prefix.dev/onnxruntime-{jetson}.conda
"""


def git(folder: Path, *words) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "protocol.file.allow=always")
    done = run("git", *identity, *words, cwd=folder)
    assert done.returncode == 0, done.stdout
    return done.stdout.strip()


class Laptop:
    """A checkout with a submodule and a model, and a vehicle that has an older one."""

    def __init__(self, tmp_path: Path):
        library = fill(tmp_path / "dvl", {"driver.cpp": "dvl\n", ".gitignore": "ignored\n"})
        git(library, "init", "-q")
        git(library, "add", ".")
        git(library, "commit", "-qm", "dvl")
        self.root = tmp_path / "laptop"
        shutil.copytree(REPO / "scripts", self.root / "scripts")
        sha256 = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"  # of "test"
        fill(
            self.root,
            {
                ".gitignore": "weights/*\n!weights/manifest.toml\n**/build/\n**/install/\nbags/*\n"
                "__pycache__/\n*.log\ntrain_imgs/\n",
                "pixi.toml": 'requires-pixi = ">=0.83"\n',
                "pixi.lock": LOCK.format(dev=1, jetson=1),
                "src/a.cpp": "one\n",
                "src/gone.cpp": "old\n",
                "weights/manifest.toml": f'["gate.onnx"]\nurl = "x"\nsha256 = "{sha256}"\n',
                "weights/gate.onnx": "test",
            },
        )
        git(self.root, "init", "-q")
        git(self.root, "add", ".")
        git(self.root, "submodule", "--quiet", "add", str(library), "src/dvl")
        git(self.root, "commit", "-qm", "one")

        self.home = tmp_path / "vehicle"
        self.vehicle = self.home / "thalassic"
        git(tmp_path, "clone", "-q", "--recurse-submodules", self.root, self.vehicle)
        fill(self.vehicle, {"build/program": "one\n", "bags/run/x_0.mcap": "bag"})
        program(self.home / "bin/pixi", PIXI)
        program(self.home / "bin/rsync", RSYNC)
        program(self.home / "bin/sync", "#!/bin/bash\n")
        program(self.home / "bin/systemctl", SYSTEMCTL)
        # For stack.sh, whose question to the running stack needs one
        program(
            self.home / "bin/python",
            '#!/bin/bash\ncat >/dev/null\nexit "$(cat "$HOME/released")"\n',
        )
        tegra = fill(self.home, {"tegra": "", "released": "0"}) / "tegra"

        bin = tmp_path / "bin"
        program(bin / "ssh", SSH)
        self.pixi = program(bin / "pixi", "#!/bin/bash\necho no internet\nexit 1\n")
        self.env = os.environ | {
            "PATH": f"{bin}:{os.environ['PATH']}",
            "VEHICLE_HOME": str(self.home),
            "THALASSIC_VEHICLE": "avbotz@vehicle",
            "TEGRA_RELEASE": str(tegra),
            "UNIT_FOLDER": "",
        }
        # The next version: a change, a new file, one less, a change in the submodule, and rubbish
        fill(
            self.root,
            {"src/a.cpp": "two\n", "src/dvl/driver.cpp": "dvl two\n", "src/dvl/ignored": ""},
        )
        fill(self.root, {"src/new.cpp": "new\n", "src/x.log": "rubbish", "build/laptops": "x86"})
        (self.root / "src/gone.cpp").unlink()

    def deploy(self, *words) -> subprocess.CompletedProcess:
        return run(self.root / "scripts/deploy.sh", *words, env=self.env)

    def there(self, name: str) -> str | None:
        path = self.vehicle / name
        return path.read_text() if path.exists() else None

    def on_vehicle(self, *command) -> subprocess.CompletedProcess:
        """As somebody logged in there."""
        env = self.env | {"HOME": str(self.home), "CHECKOUT": str(self.vehicle)}
        env["PATH"] = f"{self.home / 'bin'}:{env['PATH']}"
        return run(*command, env=env, cwd=self.vehicle)

    def rollback_there(self) -> subprocess.CompletedProcess:
        return self.on_vehicle(self.vehicle / "scripts/deploy-vehicle.sh", "rollback")

    def saved_there(self, name: str) -> list[str]:
        """What was edited there and kept, oldest first."""
        kept = sorted((self.home / "thalassic.edited").glob(f"*/{name}"))
        return [path.read_text() for path in kept]


@pytest.fixture
def laptop(tmp_path):
    return Laptop(tmp_path)


@needs_rsync
def test_deploy_and_rollback(laptop):
    deployed = laptop.deploy()
    assert deployed.returncode == 0, deployed.stdout
    assert laptop.there("src/a.cpp") == "two\n" and laptop.there("build/program") == "two\n"
    assert laptop.there("src/new.cpp") and laptop.there("src/dvl/driver.cpp") == "dvl two\n"
    assert laptop.there("weights/gate.onnx") == "test"
    for absent in ("src/gone.cpp", "src/x.log", "src/dvl/ignored", "build/laptops"):
        assert laptop.there(absent) is None, absent
    assert laptop.there("bags/run/x_0.mcap") == "bag"
    # What the bags say they were recorded with
    version = laptop.there("install/deployed/version").strip()
    assert version.startswith(git(laptop.root, "describe", "--always", "--dirty") + ".")
    changes = laptop.there("install/deployed/changes.diff")
    assert "+two" in changes and "+new" in changes and "+dvl two" in changes
    assert laptop.there("install/deployed/unfinished") is None
    pixi = (laptop.home / "pixi").read_text()
    assert "run --frozen -e jetson build cache= offline=true" in pixi

    # Again, with nothing to do
    assert "0 files changed" in laptop.deploy().stdout

    fill(laptop.root, {"src/a.cpp": "three\n", "maps/yesterday.yaml": "props: {}\n"})
    assert laptop.deploy().returncode == 0
    assert laptop.there("install/deployed/version").strip() != version  # though of the same commit
    assert "yesterday" not in laptop.there("install/deployed/changes.diff")
    assert laptop.there("maps/yesterday.yaml") is None
    back = laptop.deploy("--rollback")
    assert back.returncode == 0, back.stdout
    assert laptop.there("src/a.cpp") == "two\n" and laptop.there("build/program") == "two\n"


@needs_rsync
def test_a_build_that_fails_leaves_the_vehicle_as_it_was(laptop):
    fill(laptop.root, {"src/a.cpp": "broken\n"})
    failed = laptop.deploy()
    assert failed.returncode == 1 and "the vehicle has what it had" in failed.stdout
    assert laptop.there("src/a.cpp") == "one\n" and laptop.there("src/gone.cpp") == "old\n"
    assert laptop.there("build/program") == "one\n"
    # And a deploy that was cut off does not become what a rollback goes back to.
    fill(
        laptop.vehicle,
        {"install/deployed/unfinished": "", "src/a.cpp": "half\n", "pixi.lock": "half"},
    )
    fill(laptop.root, {"src/a.cpp": "two\n"})
    again = laptop.deploy()
    assert again.returncode == 0, again.stdout
    assert laptop.there("src/a.cpp") == "two\n"
    assert (laptop.home / "thalassic.previous/src/a.cpp").read_text() == "one\n"
    # Its name goes back with it, however quick that was.
    version = laptop.there("install/deployed/version")
    fill(laptop.root, {"src/a.cpp": "broken\n"})
    assert laptop.deploy().returncode == 1
    assert laptop.there("install/deployed/version") == version


@needs_rsync
def test_a_clock_that_went_back_does_not_keep_the_old_program(laptop):
    """make builds what is newer than the last program, by the vehicle's clock."""
    program(
        laptop.home / "bin/pixi",
        PIXI.replace(
            "cp src/a.cpp build/program",
            "[ src/a.cpp -nt build/program ] && cp src/a.cpp build/program",
        ),
    )
    next_week = time.time() + 7 * 86400
    os.utime(laptop.vehicle / "build/program", (next_week, next_week))
    checked = run(laptop.vehicle / "scripts/check-clock.sh", env={"PATH": "/usr/bin:/bin"})
    assert checked.returncode == 1 and "build/program was built on" in checked.stdout
    deployed = laptop.deploy()
    assert deployed.returncode == 0, deployed.stdout
    assert laptop.there("build/program") == "two\n"
    assert (
        run(laptop.vehicle / "scripts/check-clock.sh", env={"PATH": "/usr/bin:/bin"}).returncode
        == 0
    )


@needs_rsync
def test_deploy_refuses_under_a_released_vehicle(laptop):
    node = program(laptop.vehicle / "install/lib/sub_low/sub_low", NODE)
    running = subprocess.Popen([node, "--ros-args"])
    try:
        fill(laptop.home, {"released": "1"})
        refused = laptop.deploy()
        assert refused.returncode == 1 and "nothing was changed" in refused.stdout
        assert laptop.there("src/a.cpp") == "one\n"
    finally:
        running.kill()
        running.wait()


@needs_rsync
def test_deploy_does_not_throw_away_what_was_tuned_on_the_vehicle(laptop):
    assert laptop.deploy().returncode == 0
    tuned = laptop.vehicle / "src/a.cpp"
    tuned.write_text("tuned at the pool\n")
    os.utime(tuned, (1e9, 1e9))  # its clock had gone back
    # What sync-mission copied from here is nothing to lose.
    fill(laptop.root, {"src/tree.xml": "<root/>"})
    fill(laptop.vehicle, {"src/tree.xml": "<root/>"})
    refused = laptop.deploy()
    assert refused.returncode == 1, refused.stdout
    assert "src/a.cpp" in refused.stdout and "--overwrite" in refused.stdout
    assert "tree.xml" not in refused.stdout and "new.cpp" not in refused.stdout
    assert tuned.read_text() == "tuned at the pool\n"

    program(
        laptop.home / "bin/date",
        '#!/bin/bash\n[ "$1" != +%Y-%m-%d_%H-%M-%S ] || set -- +once\nexec /bin/date "$@"\n',
    )
    assert laptop.deploy("--overwrite").returncode == 0
    assert laptop.there("src/a.cpp") == "two\n"
    assert laptop.saved_there("src/a.cpp") == ["tuned at the pool\n"]
    # Nor does a rollback, which says where it is, also when its clock has gone back to that second.
    tuned.write_text("tuned again\n")
    back = laptop.deploy("--rollback")
    assert back.returncode == 0 and "thalassic.edited" in back.stdout, back.stdout
    assert laptop.saved_there("src/a.cpp") == ["tuned at the pool\n", "tuned again\n"]


@needs_rsync
def test_the_first_deploy_sees_what_was_done_in_the_vehicles_checkout(laptop):
    fill(laptop.vehicle, {"src/mission.xml": "<root/>", "src/dvl/driver.cpp": "dvl tuned\n"})
    refused = laptop.deploy()
    assert refused.returncode == 1 and "src/mission.xml" in refused.stdout, refused.stdout
    assert "src/dvl/driver.cpp" in refused.stdout and "src/a.cpp" not in refused.stdout
    # A commit makes the files look untouched.
    (laptop.vehicle / "src/mission.xml").unlink()
    git(laptop.vehicle / "src/dvl", "checkout", "-q", "driver.cpp")
    fill(laptop.vehicle, {"src/a.cpp": "tuned\n"})
    git(laptop.vehicle, "commit", "-qam", "tuned at the pool")
    refused = laptop.deploy()
    assert refused.returncode == 1 and "commit " in refused.stdout, refused.stdout
    assert laptop.there("src/a.cpp") == "tuned\n"
    # Here too now, it is not lost.
    git(laptop.root, "fetch", "-q", laptop.vehicle, "HEAD")
    git(laptop.root, "merge", "-q", "--strategy=ours", "--autostash", "-m", "his", "FETCH_HEAD")
    assert laptop.deploy().returncode == 0


@needs_rsync
def test_two_laptops_do_not_undo_each_others_work(laptop):
    assert laptop.deploy().returncode == 0  # with changes that are not committed
    other = program(Path(laptop.env["VEHICLE_HOME"]).parent / "bin/uname", "#!/bin/bash\necho b\n")
    fill(laptop.root, {"src/a.cpp": "one\n"})  # which never had them
    refused = laptop.deploy()
    assert refused.returncode == 1 and "changes.diff: what " in refused.stdout, refused.stdout
    assert laptop.there("src/a.cpp") == "two\n"
    assert laptop.deploy("--overwrite").returncode == 0
    other.unlink()
    # Committed, and pulled by the other, it is no quarrel.
    git(laptop.root, "add", "src/a.cpp", "src/new.cpp", "src/gone.cpp")
    git(laptop.root / "src/dvl", "checkout", "-q", "driver.cpp")
    git(laptop.root, "commit", "-qm", "all of it")
    assert laptop.deploy("--overwrite").returncode == 0
    program(other, "#!/bin/bash\necho b\n")
    fill(laptop.root, {"src/a.cpp": "four\n"})
    deployed = laptop.deploy()
    assert deployed.returncode == 0, deployed.stdout


@needs_rsync
def test_a_submodule_without_its_files_is_not_deployed(laptop):
    """As a fetch leaves it that failed, or that somebody interrupted. git calls it up to date."""
    dvl = laptop.root / "src/dvl"
    git(dvl, "checkout", "-q", "driver.cpp")
    (dvl / "driver.cpp").unlink()
    git(dvl, "read-tree", "--empty")  # there is not even an index
    refused = laptop.deploy()
    assert refused.returncode == 1 and "missing in the submodules src/dvl" in refused.stdout
    assert laptop.there("src/dvl/driver.cpp") == "dvl\n" and laptop.there("src/a.cpp") == "one\n"
    # What it says to do
    git(laptop.root, "submodule", "--quiet", "update", "--init", "--recursive", "--force")
    deployed = laptop.deploy()
    assert deployed.returncode == 0, deployed.stdout
    assert "not at the commit" not in deployed.stdout
    # After a git pull that left it where it was
    git(dvl, "commit", "-q", "--allow-empty", "-m", "another")
    assert "but as they are: src/dvl\n" in laptop.deploy().stdout


@needs_rsync
def test_deploy_leaves_what_only_the_vehicle_has(laptop):
    only_there = {
        "train_imgs/dive.png": "png",
        "weights/candidate.onnx": "tried at the pool",
        "notes.txt": "lane 3 is shallow",
    }
    fill(laptop.vehicle, only_there)
    for text in ("two\n", "three\n"):  # and not only until the second
        fill(laptop.root, {"src/a.cpp": text})
        deployed = laptop.deploy()
        assert deployed.returncode == 0, deployed.stdout
    assert not (laptop.home / "thalassic.previous/train_imgs").exists()  # which may be large
    late = {"train_imgs/late.png": "png", "weights/late.onnx": "new", "late.txt": "lane 4 too"}
    fill(laptop.vehicle, late)
    assert laptop.deploy("--rollback").returncode == 0
    assert laptop.there("src/a.cpp") == "two\n"
    for name, text in (only_there | late).items():
        assert laptop.there(name) == text


@needs_rsync
def test_the_tether_is_pulled_while_deploying(laptop):
    fill(laptop.home, {"cut": "--server"})
    cut = laptop.deploy()
    assert cut.returncode == 1 and "deploy.sh: the vehicle may have half of it" in cut.stdout
    # Nothing starts half of it, and preflight says why.
    refused = laptop.on_vehicle(laptop.vehicle / "scripts/stack.sh", "start")
    assert refused.returncode == 1 and "a deploy was cut off" in refused.stdout, refused.stdout
    # Without a laptop
    back = laptop.rollback_there()
    assert back.returncode == 0, back.stdout
    assert laptop.there("src/a.cpp") == "one\n" and laptop.there("build/program") == "one\n"
    assert laptop.there("install/deployed/unfinished") is None
    # Or with one that can connect again
    fill(laptop.home, {"cut": "--server"})
    (laptop.home / "unplugged").unlink()
    assert laptop.deploy().returncode == 1
    (laptop.home / "unplugged").unlink()
    again = laptop.deploy()
    assert again.returncode == 0 and "did not finish" in again.stdout, again.stdout
    assert laptop.there("src/a.cpp") == "two\n"
    assert laptop.deploy("--rollback").returncode == 0
    assert laptop.there("src/a.cpp") == "one\n"


@needs_rsync
def test_a_battery_that_dies_while_the_vehicle_copies(laptop):
    """What a rollback goes back to is whole, or it does not go."""
    assert laptop.deploy().returncode == 0
    fill(laptop.root, {"src/a.cpp": "three\n"})
    fill(laptop.home, {"cut": "./ "})  # the copy of what is there
    cut = laptop.deploy()
    assert cut.returncode == 1 and "nothing was changed" in cut.stdout, cut.stdout
    refused = laptop.rollback_there()
    assert refused.returncode == 1 and "only a part" in refused.stdout, refused.stdout
    assert laptop.there("src/a.cpp") == "two\n"

    assert laptop.deploy().returncode == 0
    fill(laptop.home, {"cut": "thalassic.previous/ ./"})  # the way back
    assert laptop.rollback_there().returncode != 0
    assert laptop.there("src/a.cpp") == "three\n"  # with the rest of the one before: half of each
    fill(laptop.root, {"src/a.cpp": "broken\n"})
    failed = laptop.deploy()
    assert "did not finish" in failed.stdout and "has what it had" in failed.stdout, failed.stdout
    assert laptop.there("src/a.cpp") == "two\n" and laptop.there("build/program") == "two\n"


@needs_rsync
def test_a_rollback_on_the_vehicle_does_not_touch_a_running_stack(laptop):
    assert laptop.deploy().returncode == 0
    node = program(laptop.vehicle / "install/lib/sub_low/sub_low", NODE)
    running = subprocess.Popen([node, "--ros-args"])
    try:
        refused = laptop.rollback_there()
        assert refused.returncode == 1 and "a stack or a build runs here" in refused.stdout
        assert laptop.there("src/a.cpp") == "two\n"
    finally:
        running.kill()
        running.wait()
    assert laptop.rollback_there().returncode == 0
    assert laptop.there("src/a.cpp") == "one\n"


@needs_rsync
def test_a_lock_file_for_the_vehicle_needs_its_packages(laptop):
    # Another ruff is none of the vehicle's business.
    fill(laptop.root, {"pixi.lock": LOCK.format(dev=2, jetson=1)})
    assert laptop.deploy().returncode == 0
    fill(laptop.root, {"pixi.lock": LOCK.format(dev=2, jetson=2)})
    refused = laptop.deploy()
    assert refused.returncode == 1 and "--pack" in refused.stdout
    assert "onnxruntime-1" in laptop.there("pixi.lock")
    # At home, where there is internet
    offline = laptop.pixi.read_text()
    program(
        laptop.pixi,
        '#!/bin/bash\nmkdir -p "$PIXI_CACHE_DIR/pkgs"\necho "$*" >"$PIXI_CACHE_DIR/pkgs/onnxruntime-2"\n',
    )
    assert laptop.deploy("--pack").returncode == 0
    program(laptop.pixi, offline)
    deployed = laptop.deploy()
    assert deployed.returncode == 0, deployed.stdout
    assert "--platform jetson" in laptop.there(".cache/jetson/pkgs/onnxruntime-2")
    assert (
        f"cache={laptop.vehicle}/.cache/jetson offline=true" in (laptop.home / "pixi").read_text()
    )


@needs_rsync
def test_sync_mission_loses_nothing(laptop):
    program(Path(laptop.env["VEHICLE_HOME"]).parent / "bin/colcon", "#!/bin/bash\n")  # tests pass
    trees = "src/sub_mission/resources/trees"
    fill(laptop.root, {f"{trees}/gate.xml": "one", f"{trees}/old.xml": "old"})
    fill(laptop.root, {"src/sub_mission/src/main.cpp": "", "src/sub_mission/include/a.hpp": ""})
    assert laptop.deploy().returncode == 0
    fill(laptop.vehicle, {f"{trees}/gate.xml": "tuned at the pool"})

    fill(laptop.root, {f"{trees}/gate.xml": "two"})
    (laptop.root / trees / "old.xml").unlink()
    synced = run(laptop.root / "scripts/sync-mission.sh", env=laptop.env)
    assert synced.returncode == 0, synced.stdout
    assert laptop.there(f"{trees}/gate.xml") == "two" and not laptop.there(f"{trees}/old.xml")
    assert laptop.saved_there(f"{trees}/gate.xml") == ["tuned at the pool"]
    assert laptop.saved_there(f"{trees}/old.xml") == ["old"]
    # The bags say so.
    assert "+missions." in laptop.there("install/deployed/version")
    changes = laptop.there("install/deployed/changes.diff")
    assert "+one" in changes and "+two" in changes.partition("sync-mission brought")[2]
    # What it brought is not somebody's work there, also once it is changed here again.
    assert workspace.edited(laptop.vehicle) == []
    fill(laptop.root, {f"{trees}/gate.xml": "three"})
    assert laptop.deploy().returncode == 0

    # Python's idea of what was edited is the script's.
    fill(laptop.vehicle, {"src/a.cpp": "tuned", "deploy/new": "", "notes.txt": "", "pixi.toml": ""})
    look = laptop.on_vehicle(laptop.vehicle / "scripts/deploy-vehicle.sh", "look").stdout
    edited = [line.split()[-1] for line in look.splitlines() if line.startswith("edited ")]
    assert sorted(edited) == ["deploy/new", "pixi.toml", "src/a.cpp"], look
    assert sorted(workspace.edited(laptop.vehicle)) == sorted(edited)


@needs_rsync
def test_a_laptop_does_not_undo_what_another_one_synced(laptop):
    bin = Path(laptop.env["VEHICLE_HOME"]).parent / "bin"
    program(bin / "colcon", "#!/bin/bash\n")  # tests pass
    trees = "src/sub_mission/resources/trees"
    fill(laptop.root, {f"{trees}/gate.xml": "one", f"{trees}/bins.xml": "one"})
    fill(laptop.root, {"src/sub_mission/src/main.cpp": "", "src/sub_mission/include/a.hpp": ""})
    assert laptop.deploy().returncode == 0
    # Bob, whose checkout is this one with another tree
    program(bin / "uname", "#!/bin/bash\necho bob\n")
    fill(laptop.root, {f"{trees}/bins.xml": "tuned by bob"})
    assert run(laptop.root / "scripts/sync-mission.sh", env=laptop.env).returncode == 0
    (bin / "uname").unlink()
    fill(laptop.root, {f"{trees}/bins.xml": "one", "src/a.cpp": "three\n"})
    refused = laptop.deploy()
    assert refused.returncode == 1 and f"{trees}/bins.xml, as " in refused.stdout, refused.stdout
    assert "@bob synced it" in refused.stdout and "gate.xml" not in refused.stdout
    fill(laptop.root, {f"{trees}/gate.xml": "tuned by us"})
    refused = run(laptop.root / "scripts/sync-mission.sh", env=laptop.env)
    assert refused.returncode == 1 and "nothing copied" in refused.stdout, refused.stdout
    assert f"\n  {trees}/bins.xml, as " in refused.stdout and "gate.xml" not in refused.stdout
    assert laptop.there(f"{trees}/bins.xml") == "tuned by bob"

    assert laptop.deploy("--overwrite").returncode == 0
    assert laptop.there(f"{trees}/bins.xml") == "one"
    assert "tuned by bob" in laptop.saved_there(f"{trees}/bins.xml")
    # Then it is ours again, to change and deploy as we like.
    fill(laptop.root, {f"{trees}/bins.xml": "two"})
    assert laptop.deploy().returncode == 0

    # Committed, and pulled by us, it is no quarrel, also with a change of ours on top.
    program(bin / "uname", "#!/bin/bash\necho bob\n")
    fill(laptop.root, {f"{trees}/bins.xml": "tuned again"})
    assert run(laptop.root / "scripts/sync-mission.sh", env=laptop.env).returncode == 0
    git(laptop.root, "add", trees)
    git(laptop.root, "commit", "-qm", "bins")
    (bin / "uname").unlink()
    fill(laptop.root, {f"{trees}/bins.xml": "and mine"})
    deployed = laptop.deploy()
    assert deployed.returncode == 0, deployed.stdout
    program(bin / "uname", "#!/bin/bash\necho bob\n")
    fill(laptop.root, {f"{trees}/bins.xml": "for the last run"})
    assert run(laptop.root / "scripts/sync-mission.sh", env=laptop.env).returncode == 0
    (bin / "uname").unlink()
    fill(laptop.root, {f"{trees}/bins.xml": "for this one"})
    synced = run(laptop.root / "scripts/sync-mission.sh", "--overwrite", env=laptop.env)
    assert synced.returncode == 0 and laptop.there(f"{trees}/bins.xml") == "for this one"
    assert "for the last run" in laptop.saved_there(f"{trees}/bins.xml")


@needs_rsync
def test_a_clean_build_at_the_pool(laptop):
    """There is no internet to get the camera's SDK again."""
    assert laptop.deploy().returncode == 0
    made = ("build/spinnaker_camera_driver/sdk", "build/sub_low/a.o", "install/lib/x", "log/y")
    fill(laptop.vehicle, dict.fromkeys(made, ""))
    clean = laptop.on_vehicle(laptop.vehicle / "scripts/deploy-vehicle.sh", "clean")
    assert clean.returncode == 0, clean.stdout
    left = [name for name in made if laptop.there(name) is not None]
    assert left == ["build/spinnaker_camera_driver/sdk"]
    assert laptop.there("install/deployed/version") and laptop.there("src/a.cpp") == "two\n"


def test_deploy_only_goes_to_a_jetson(laptop):
    laptop.env["TEGRA_RELEASE"] = "/nowhere"
    refused = laptop.deploy("friend@laptop")
    assert refused.returncode == 1 and "friend@laptop is not a Jetson" in refused.stdout


# scripts/bags.py

MARKS = (
    "released\t2027-08-01 10:00:00\tb_1.mcap\tgate SURVEY\n"
    "killed\t2027-08-01 10:06:00\tb_2.mcap\tgate SURVEY\n"
    "released\t2027-08-01 10:20:00\tb_9.mcap\tcompetition SEARCH\n"
)
FILES = [f"b_{i}.mcap" for i in range(12)]


def test_which_files_hold_which_run():
    first, last = bags.runs(MARKS, [*reversed(FILES), "metadata.yaml", "runs.txt"])
    assert first.files == ("b_1.mcap", "b_2.mcap") and first.killed == "2027-08-01 10:06:00"
    # By number, not by name; and not over yet
    assert last.files == ("b_9.mcap", "b_10.mcap", "b_11.mcap") and last.killed == ""
    assert last.mission == "competition SEARCH"
    assert bags.runs("", FILES) == [] and bags.runs("nonsense\n\n", FILES) == []


@needs_rsync
def test_fetch_copies_the_last_run(tmp_path, monkeypatch, capfd):
    vehicle = tmp_path / "vehicle"
    fill(vehicle / "thalassic/bags/older", {"a_0.mcap": "a"})
    os.utime(vehicle / "thalassic/bags/older", (1e9, 1e9))
    fill(vehicle / "thalassic/bags/b", {name: name for name in FILES} | {"runs.txt": MARKS})
    program(tmp_path / "bin/ssh", SSH)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")  # without ros2
    monkeypatch.setenv("VEHICLE_HOME", str(vehicle))
    here = tmp_path / "bags"
    assert bags.main(["--dir", str(here), "fetch", "avbotz@vehicle"]) == 0
    [run_folder] = here.iterdir()
    assert run_folder.name == "2027-08-01-10-20-00-competition-SEARCH"
    assert sorted(p.name for p in run_folder.iterdir()) == [
        "b_10.mcap",
        "b_11.mcap",
        "b_9.mcap",
        "runs.txt",
    ]
    assert "not over" in capfd.readouterr().out

    # What ros2 bag reindex makes here of half a bag gives way to the vehicle's own.
    index = '#!/bin/bash\necho "of the files there are, at length" >"$3/metadata.yaml"\n'
    program(tmp_path / "bin/ros2", index)
    whole = ["--dir", str(here), "fetch", "avbotz@vehicle", "--whole"]
    assert bags.main(whole) == 0
    assert (here / "b" / "b_0.mcap").exists()
    assert "at length" in (here / "b/metadata.yaml").read_text()
    fill(vehicle / "thalassic/bags/b", {"metadata.yaml": "of all\n"})
    assert bags.main(whole) == 0
    assert (here / "b/metadata.yaml").read_text() == "of all\n"


def test_prune_never_deletes_unasked(tmp_path, monkeypatch, capsys):
    for i in range(4):
        fill(tmp_path / f"bag{i}", {"x_0.mcap": "x" * 100})
        os.utime(tmp_path / f"bag{i}/x_0.mcap", (1e9 + i, 1e9 + i))

    def names():
        return sorted(path.name for path in tmp_path.iterdir())

    def prune(*words):
        return bags.main(["--dir", str(tmp_path), "prune", *words])

    assert prune() == 2 and prune("bag9") == 2 and len(names()) == 4
    assert prune("--keep", "2") == 1 and len(names()) == 4  # nobody there to answer
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda _: True})())
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert prune("--keep", "2") == 1 and len(names()) == 4
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert prune("--keep", "2") == 0 and names() == ["bag2", "bag3"]
    # One that was just finished may go, one that is being written may not.
    for name in ("bag2", "bag3"):
        os.utime(tmp_path / name / "x_0.mcap")
    fill(tmp_path / "bag3", {"metadata.yaml": ""})
    assert prune("bag2", "bag3", "--yes") == 0 and names() == ["bag2"]
    assert "being recorded: bag2" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        prune("--keep", "-1")


# deploy/jetson/setup.sh

LOG = '#!/bin/bash\necho "$(basename "$0") $*" >>"$SETUP_ROOT/log"\n'
FAKES = {
    "id": 'case "$1" in -u) echo 0 ;; -nG) cat "$SETUP_ROOT/groups" 2>/dev/null ;; esac',
    "usermod": 'echo -n " $2 " >>"$SETUP_ROOT/groups"',
    "getent": '[ "$2" != render ]',
    "dpkg-query": 'grep -qxF "${@: -1}" "$SETUP_ROOT/installed" && echo -n installed',
    "apt-get": '[ "$1" != install ] || printf "%s\\n" "${@:3}" >>"$SETUP_ROOT/installed"',
    "systemctl": 'case "$1" in is-active | is-enabled) ;; stop) exit 5 ;; esac',
    "busctl": "echo b false",
    "nvpmodel": 'echo "NV Power Mode: MAXN"',
    "ip": 'echo "3: end0    inet 192.168.5.245/24 brd 192.168.5.255 scope global end0"',
    "netplan": '[ "$1" != generate ] || [ -e "$3/etc/netplan/60-thalassic-vehicle.yaml" ]',
    **dict.fromkeys(("udevadm", "sysctl", "v4l2-ctl"), ""),
}


@pytest.fixture
def jetson(tmp_path):
    """A root file system as Ubuntu on a Jetson has it, and a checkout on it."""
    root, home = tmp_path / "root", tmp_path / "home/thalassic"
    shutil.copytree(REPO / "deploy", home / "deploy")
    shutil.copytree(REPO / "scripts", home / "scripts")
    fill(
        root,
        {
            "etc/nv_tegra_release": "# R39",
            "etc/chrony/chrony.conf": "confdir /etc/chrony/conf.d\npool ntp.ubuntu.com iburst\nmakestep 1 3\n",
            "etc/netplan/01-network-manager-all.yaml": "network: {version: 2}\n",
            "dev/maritime": "",
            "dev/naviguider_imu": "",
            "sys/class/devfreq/17000000.gpu/cur_freq": "",
            "installed": "git\nrsync\n",
        },
    )
    for name, body in FAKES.items():
        program(tmp_path / "bin" / name, f"{LOG}{body}\n")
    env = os.environ | {
        "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "SETUP_ROOT": str(root),
        "SUDO_USER": "marlin",
        "USER": "root",
        "HOME": str(tmp_path),
    }
    return root, home, env


def test_setup_configures_the_vehicles_user_and_can_run_again(jetson):
    root, home, env = jetson
    for _ in range(2):
        done = run(home / "deploy/jetson/setup.sh", env=env)
        assert done.returncode == 0, done.stdout
        assert "not there: /dev/front_camera" in done.stdout  # and only that
        assert "makestep" not in (root / "etc/chrony/chrony.conf").read_text().splitlines()[2][:8]
    log = (root / "log").read_text()
    assert "usermod -aG dialout marlin" in log and "render" not in log.replace(
        "getent group render", ""
    )
    assert log.count("apt-get install -y chrony v4l-utils lsb-release") == 1
    assert "enable thalassic.service" not in log
    assert log.index("apt-get install") < log.index("udevadm trigger")  # whose rule runs v4l2-ctl

    unit = (root / "etc/systemd/system/thalassic.service").read_text()
    assert "\nUser=marlin\n" in unit and f"\nExecStart={home}/scripts/stack.sh run\n" in unit
    assert "/home/avbotz" not in unit
    assert '"marlin"' in (root / "etc/polkit-1/rules.d/50-thalassic.rules").read_text()
    assert "makestep 1 0" in (root / "etc/chrony/conf.d/thalassic.conf").read_text()
    assert "RemoveIPC=no" in (root / "etc/systemd/logind.conf.d/thalassic.conf").read_text()
    assert (root / "etc/environment").read_text() == "PIXI_FROZEN=true\n"
    assert "enable thalassic-power-mode.service" in log and "thalassic-clock-save.timer" in log
    network = root / "etc/netplan/60-thalassic-vehicle.yaml"
    assert "nameservers" in network.read_text() and network.stat().st_mode & 0o777 == 0o600


def test_an_edited_udev_rule_takes_effect(jetson, tmp_path):
    """The crew measures the front camera's focus in the water, and writes it where the file says."""
    root, home, env = jetson
    program(tmp_path / "bin/sudo", '#!/bin/bash\nexec "$@"\n')
    camera = "99-logitech-front-camera.rules"
    installed = root / "etc/udev/rules.d" / camera
    assert run(home / "deploy/udev/reload.sh", env=env).returncode == 0
    assert 'ENV{.focus}=""' in installed.read_text()
    rules = home / "deploy/udev" / camera
    rules.write_text(rules.read_text().replace('ENV{.focus}=""', 'ENV{.focus}="60"'))
    said = run(home / "deploy/udev/reload.sh", env=env).stdout
    assert said.count("installed") == 1 and f"installed  {installed}\n" in said, said
    assert 'ENV{.focus}="60"' in installed.read_text()
    assert (root / "log").read_text().endswith("control --reload-rules\nudevadm trigger\n")


def test_setup_names_what_is_missing(jetson, tmp_path):
    _, home, env = jetson
    program(tmp_path / "bin/busctl", "#!/bin/bash\necho b true\n")
    program(tmp_path / "bin/usermod", "#!/bin/bash\n")
    done = run(home / "deploy/jetson/setup.sh", env=env)
    assert done.returncode == 1
    assert "marlin is not in the group dialout" in done.stdout
    assert "logind still deletes" in done.stdout and "Not done: 3 problems" in done.stdout


@pytest.mark.parametrize("user", ["", "root"])
def test_setup_wants_to_know_whose_vehicle_it_is(jetson, user):
    _, home, env = jetson
    done = run(home / "deploy/jetson/setup.sh", env=env | {"SUDO_USER": user})
    assert done.returncode == 1 and "from the vehicle's user" in done.stdout


def test_setup_leaves_a_running_stack_alone(jetson):
    root, home, env = jetson
    ros2 = program(
        home / ".pixi/envs/jetson/bin/ros2", "#!/bin/bash\nwhile :; do sleep 0.1; done\n"
    )
    launch = subprocess.Popen([ros2, "launch", "sub_bringup", "pool_test_launch.py"])
    try:
        done = run(home / "deploy/jetson/setup.sh", env=env)
        assert done.returncode == 1 and "a stack is running" in done.stdout
        assert not (root / "etc/udev").exists()
    finally:
        launch.kill()
        launch.wait()


# What it sets and asks goes to $HOME/said; a server answers after $HOME/server says so.
CLOCK_TOOLS = {
    "date": '[ "$1" != -s ] || { echo "date $*" >>"$HOME/said"; exit; }\nexec /usr/bin/date "$@"\n',
    "ip": 'cat "$HOME/route"\n',
    "ping": "exit 0\n",
    "sleep": "exit 0\n",
    "chronyc": """echo "chronyc $*" >>"$HOME/said"
case "$*" in
waitsync*) [ -s "$HOME/server" ] ;;
*tracking) echo "C0A80501,$(cat "$HOME/server"),3,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,Normal" ;;
esac
""",
}


@pytest.mark.parametrize(
    "ahead, route, server, said, steps",
    [
        # At home, or at a pool with a router: the clock is right before the stack starts.
        (-60, "default via 192.168.5.1 dev end0\n", "192.168.5.1", "set to 192.168.5.1's", 1),
        # The router is not on the internet: chrony must not step it later either.
        (-60, "default via 192.168.5.1 dev end0\n", "", "no time server answered", 0),
        # The tether is out, and the clock went back at the power cut.
        (86400, "", "", "set to when it last ran", 0),
        (-60, "", "", "no router: it stays", 0),
    ],
)
def test_the_clock_is_set_once_at_boot(tmp_path, ahead, route, server, said, steps):
    for name, text in CLOCK_TOOLS.items():
        program(tmp_path / "bin" / name, f"#!/bin/bash\n{text}")
    fill(tmp_path, {"route": route, "server": server, "said": "", "clock": ""})
    saved = int(time.time()) + ahead
    os.utime(tmp_path / "clock", (saved, saved))
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path)}
    env["CLOCK_FILE"] = str(tmp_path / "clock")
    boot = run(REPO / "deploy/jetson/files/thalassic-clock", env=env)
    assert boot.returncode == 0 and said in boot.stdout, boot.stdout
    calls = (tmp_path / "said").read_text()
    assert calls.count("makestep") == steps
    # Never back: only to a later time than it has.
    assert (f"date -s @{saved}" in calls) == (ahead > 0)
