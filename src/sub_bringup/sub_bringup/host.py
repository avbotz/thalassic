"""The computer the stack runs on, as preflight sees it: read from /sys, /proc and a few commands.
Nothing here needs root, and what cannot be read is None."""

import fcntl
import os
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path("/")
# linux/v4l2-controls.h and videodev2.h. By number: Linux 6 renamed the controls that v4l2-ctl knows
# by name.
VIDIOC_G_CTRL = 0xC008561B
FOCUS_AUTO, FOCUS_ABSOLUTE = 0x009A090C, 0x009A090A
# What outlives the SSH session it was started from
SURVIVORS = ("tmux", "screen", "mosh-server", "systemd")


def read(path: Path) -> str | None:
    """Also None for a sensor that is switched off, whose file then gives an error."""
    try:
        return path.read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None


def output(*command: str, timeout: float = 3.0) -> str | None:
    try:
        run = subprocess.run(command, capture_output=True, text=True, check=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return run.stdout


def is_vehicle(root: Path = ROOT) -> bool:
    """And not a laptop."""
    return (root / "etc/nv_tegra_release").exists()


def hears_others() -> bool:
    """Whether ROS looks for nodes beyond this computer."""
    return os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE") not in ("LOCALHOST", "OFF")


@dataclass(frozen=True)
class Jetson:
    """Its power and heat."""

    gpu: bool  # it started; some boots of JetPack 7.2 leave it out
    mode: str | None  # nvpmodel's name for the power mode
    temperatures: dict[str, float]  # [C], by zone
    throttled: list[str] = field(default_factory=list)  # what is held back for the heat, now
    current_events: int = 0  # times since the boot that it was held back for the current it drew
    fan: float | None = None  # 0 to 1


def jetson(root: Path = ROOT) -> Jetson | None:
    """None on any other computer."""
    if not is_vehicle(root):
        return None
    sys = root / "sys/class"
    zones = {read(z / "type"): read(z / "temp") for z in sys.glob("thermal/thermal_zone*")}
    cooling = {read(d / "type"): read(d / "cur_state") for d in sys.glob("thermal/cooling_device*")}
    fans = [
        int(pwm) / 255
        for hwmon in sys.glob("hwmon/hwmon*")
        if "fan" in (read(hwmon / "name") or "") and (pwm := read(hwmon / "pwm1"))
    ]
    return Jetson(
        gpu=any(sys.glob("devfreq/*gpu*")),
        mode=power_mode(root),
        temperatures={zone: int(t) / 1000 for zone, t in zones.items() if zone and t},
        # The fan's state is above 0 whenever it turns.
        throttled=sorted(
            d for d, state in cooling.items() if d and "fan" not in d and state not in (None, "0")
        ),
        current_events=sum(int(read(p) or 0) for p in sys.glob("hwmon/hwmon*/oc*_event_cnt")),
        fan=max(fans, default=None),
    )


def power_mode(root: Path = ROOT) -> str | None:
    """`nvpmodel -q` prints "NV Power Mode: MAXN" and its number, here from the files it reads."""
    status = (read(root / "var/lib/nvpmodel/status") or "").split()
    number = next((w.removeprefix("pmode:") for w in status if w.startswith("pmode:")), "")
    if number.isdigit():
        for line in (read(root / "etc/nvpmodel.conf") or "").splitlines():
            words = line.strip("<> ").split()
            if words[:1] == ["POWER_MODEL"] and f"ID={int(number)}" in words:
                return next((w.removeprefix("NAME=") for w in words if w.startswith("NAME=")), None)
    said = output("nvpmodel", "-q") if root == ROOT else None
    return (said or "").partition("NV Power Mode:")[2].partition("\n")[0].strip() or None


@dataclass(frozen=True)
class Clock:
    source: str  # an address, or chrony's own clock (127.127.1.1)
    offset: float  # [s] that chrony is still slewing away
    synchronised: bool

    @property
    def local(self) -> bool:
        return self.source.startswith("127.127.")


def clock(tracking: str | None = None) -> Clock | None:
    """From `chronyc -c tracking`; None if chronyd does not answer."""
    tracking = tracking or output("chronyc", "-n", "-c", "tracking")
    fields = (tracking or "").strip().split(",")
    if len(fields) != 14:
        return None
    return Clock(fields[1], abs(float(fields[4])), fields[13] != "Not synchronised")


def focus(device: str = "/dev/front_camera") -> tuple[bool, int] | None:
    """Whether the camera focuses by itself, and where it is focused. Also while usb_cam streams."""

    def control(file, number: int) -> int:
        answer = fcntl.ioctl(file, VIDIOC_G_CTRL, struct.pack("Ii", number, 0))
        return struct.unpack("Ii", answer)[1]

    try:
        with open(device, "rb", buffering=0) as file:
            return bool(control(file, FOCUS_AUTO)), control(file, FOCUS_ABSOLUTE)
    except OSError:
        return None


def ft232_adapters(root: Path = ROOT) -> int:
    """How many are plugged in: the NaviGuider's cable is one, and nothing else tells them apart."""
    devices = (root / "sys/bus/usb/devices").glob("*/idProduct")
    return sum(
        read(product) == "6001" and read(product.with_name("idVendor")) == "0403"
        for product in devices
    )


@dataclass(frozen=True)
class Launch:
    pid: int
    over_ssh: bool  # it dies with the SSH session it was started from
    started: float = 0.0  # [s] since 1970


def launches(workspace: Path, root: Path = ROOT) -> list[Launch]:
    """This workspace's running `ros2 launch`es."""
    environments = str(workspace.resolve() / ".pixi" / "envs") + "/"
    booted = (read(root / "proc/stat") or "").partition("btime ")[2].split()
    found = []
    for process in (root / "proc").glob("[0-9]*"):
        # python <environments>/<name>/bin/ros2 launch ...
        words = (read(process / "cmdline") or "").split("\0")
        if words[2:3] == ["launch"] and words[1].startswith(environments):
            since_boot = (read(process / "stat") or "").rpartition(")")[2].split()[19:20]
            ticks = int(since_boot[0]) / os.sysconf("SC_CLK_TCK") if since_boot else 0.0
            started = int(booted[0]) + ticks if booted else 0.0
            found.append(Launch(int(process.name), _over_ssh(process), started))
    return found


def replaced(workspace: Path, root: Path = ROOT) -> list[str]:
    """This workspace's programs and libraries that still run as they were before a build or a
    rollback put others in their place."""
    prefix, gone = f"{workspace.resolve()}/", " (deleted)"
    found = set()
    for process in (root / "proc").glob("[0-9]*"):
        if prefix not in (read(process / "cmdline") or ""):
            continue
        for line in (read(process / "maps") or "").splitlines():
            path = "/" + line.partition("/")[2]
            if path.startswith(prefix) and path.endswith(gone):
                found.add(Path(path.removesuffix(gone)).name)
    return sorted(found)


def _over_ssh(process: Path) -> bool:
    while stat := read(process / "stat"):
        name, _, rest = stat.partition("(")[2].rpartition(")")
        if name.startswith("sshd"):
            return True
        if name.startswith(SURVIVORS):
            return False
        process = process.with_name(rest.split()[1])
    return False


def removes_shared_memory() -> bool | None:
    """Whether logind deletes a user's files in /dev/shm, Fast DDS's among them, when the last of
    their sessions ends."""
    manager = (
        "org.freedesktop.login1",
        "/org/freedesktop/login1",
        "org.freedesktop.login1.Manager",
    )
    answer = output("busctl", "get-property", *manager, "RemoveIPC")
    return None if answer is None else answer.split() == ["b", "true"]
