"""This workspace: where it is, how to run its tasks, and which code it holds."""

import hashlib
import os
import re
import shlex
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

from ament_index_python.packages import get_package_prefix

from sub_bringup import host

# As scripts/vehicle.sh has it
VEHICLE = os.environ.get("THALASSIC_VEHICLE", "avbotz@192.168.5.245")
# scripts/deploy.sh leaves these on the vehicle, whose git knows nothing of the laptop's commits:
# `version`, as git describe had it on the laptop, `changes.diff`, what was not committed there,
# `commit`, `by` and `date`. deploy-vehicle.sh adds `head`, the vehicle's own commit at that time,
# `files`, the sources with their checksums, and until all of it is in place `unfinished`; after a
# sync-mission `missions_by`, whose trees are there since, and `trees`, those that the deploy brought.
DEPLOYED = Path("install", "deployed")
UNFINISHED = DEPLOYED / "unfinished"
# What a deploy brings, and people then edit on the vehicle
SOURCES = ("src", "scripts", "deploy")
SOURCES += ("pixi.toml", "pixi.lock", "colcon_defaults.yaml", "weights/manifest.toml")
# What takes a build to have an effect
COMPILED = re.compile(r"\.(cpp|hpp|h|msg|srv)$|_parameters\.yaml$|^CMakeLists\.txt$")


def root() -> Path:
    return Path(os.environ.get("PIXI_PROJECT_ROOT", "."))


def task(name: str) -> str:
    """How to run a pixi task on this computer: the vehicle's environment is not the default one."""
    return f"pixi run {'-e jetson ' if host.is_vehicle() else ''}{name}"


def wrong_environment(name: str, words: Iterable[str]) -> str:
    """What to type instead, on the vehicle in the laptops' environment: that looks for nodes on
    another ROS domain than the stack is on. Else empty."""
    if not host.is_vehicle() or os.environ.get("PIXI_ENVIRONMENT_NAME", "jetson") == "jetson":
        return ""
    command = shlex.join([*task(name).split(), *words])
    return f"this is not the vehicle's environment. Say: {command}"


def _output(root: Path, *command: str) -> str | None:
    try:
        run = subprocess.run(command, cwd=root, capture_output=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return run.stdout.decode(errors="replace").strip()


def _files(folder: Path, *skip: str) -> Iterator[Path]:
    """All below, but for what Python makes, and what is in a folder with one of the names `skip`."""
    skip += ("__pycache__", ".pytest_cache")
    for path, folders, names in os.walk(folder):
        folders[:] = sorted(f for f in folders if f not in skip and not f.endswith(".egg-info"))
        yield from (Path(path, name) for name in sorted(names))


def _deployed(root: Path) -> str | None:
    """The version deploy.sh left, unless something else was checked out or pulled since."""
    try:
        version, head = (
            (root / DEPLOYED / name).read_text().strip() for name in ("version", "head")
        )
    except OSError:
        return None
    return version if head == (_output(root, "git", "rev-parse", "HEAD") or "") else None


def edited(root: Path) -> list[str]:
    """The files changed or made on this computer since the deploy. Not by their times: its clock
    may go back."""
    try:
        deployed = set((root / DEPLOYED / "files").read_text().splitlines())
    except OSError:
        return []
    found = []
    for source in SOURCES:
        path = root / source
        for file in _files(path) if path.is_dir() else [path]:
            if file.is_symlink() or not file.is_file():
                continue
            with file.open("rb") as content:
                digest = hashlib.file_digest(content, "sha256").hexdigest()
            name = str(file.relative_to(root))
            if f"{digest}  {name}" not in deployed:
                found.append(name)
    return found


def last_build(root: Path) -> float:
    """When it ended, by the time of its last package [s]."""
    ends = (rc.stat().st_mtime for rc in (root / "build").glob("*/colcon_build.rc"))
    return max(ends, default=0.0)


def unbuilt(root: Path) -> list[str]:
    """Sources that take a build to have an effect and have not had it, and packages without a good
    one. By package: `pixi run build --packages-select` builds only some."""
    found = []
    # The vehicle does not build the simulator, and no stack runs the tests.
    for file in _files(root / "src", "sub_sim", "test"):
        if file.name != "package.xml":
            continue
        package = file.parent
        name = re.search(r"<name>\s*(\S+?)\s*</name>", file.read_text(errors="replace"))
        build = root / "build" / (name[1] if name else package.name)
        # Its exit status, once it has ended; and written as the compiling began
        ended, began = build / "colcon_build.rc", build / "colcon_command_prefix_build.sh.env"
        try:
            good, end = ended.read_text().strip() == "0", ended.stat().st_mtime
        except OSError:
            found.append(f"{build.name}, which was never built")
            continue
        since = began.stat().st_mtime if began.exists() else end
        if not good or end < since - 1.0:
            found.append(f"{build.name}, whose build failed or was cut off")
            continue
        found += [
            str(source.relative_to(root))
            for source in _files(package, "test")
            if COMPILED.search(source.name) and source.stat().st_mtime > since
        ]
    return found


def newer(root: Path, since: float) -> list[str]:
    """Code and settings that a stack started then [s] has not read."""
    # config/control: the gains are compared by value (checks.check_gains).
    return [
        str(file.relative_to(root))
        for file in _files(root / "src", "sub_sim", "test", "control")
        if file.suffix in (".py", ".yaml") and file.stat().st_mtime > since
    ]


def mission_error(mission: str) -> str:
    """Why its trees do not load as they are now, by its own last word; empty if they do, or if that
    is not to be found out. sub_mission_restart tells only its log."""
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


def describe(root: Path) -> str | None:
    """As `git describe --always --dirty` has it, here or where deploy.sh ran; or None."""
    if version := _deployed(root):
        return version + ("+edited" if edited(root) else "")
    return _output(root, "git", "describe", "--always", "--dirty")


def changes(root: Path) -> str:
    """What the version's `-dirty` stands for, as a diff."""
    if _deployed(root):
        try:
            return (root / DEPLOYED / "changes.diff").read_text(errors="replace")
        except OSError:
            return ""
    return _output(root, "git", "diff", "HEAD", "--submodule=diff") or ""
