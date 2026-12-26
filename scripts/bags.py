#!/usr/bin/env python3
"""The recorded runs in bags/ or run.env's BAG_DIR: list them, make room, fetch the last one.

    bags.py                       list them: size, when, and the runs each holds
    bags.py fetch                 on a laptop: copy the last run from the vehicle into bags/
    bags.py fetch --whole         ... the whole bag it is in, with the time on the dock
    bags.py prune --keep 5        delete all but the 5 newest, after asking
    bags.py prune NAME ...        delete these, after asking

A bag is split where the vehicle was released and killed, so a run can be copied by itself while the
stack goes on recording. Nothing is ever deleted but by prune.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
VEHICLE = os.environ.get("THALASSIC_VEHICLE", "avbotz@192.168.5.245")
RUN_ENV = ".config/thalassic/run.env"  # in the home folder
GB = 1e9
# A bag without metadata.yaml, which comes last, is being recorded if written to this lately [s]
RECORDING = 30.0


@dataclass(frozen=True)
class Run:
    released: str  # when, and
    killed: str  # when, empty if it was not yet
    files: tuple[str, ...]  # of the bag, in order
    mission: str  # and role


def bag_dir(run_env: str) -> str:
    """The folder that a stack with this run.env records into, relative to its workspace."""
    line = r"^[ \t]*BAG_DIR[ \t]*=[ \t]*(\S.*?)\s*$"  # as stack.sh reads it
    found = re.findall(line, run_env, re.MULTILINE | re.IGNORECASE)
    return found[-1] if found else "bags"


def number(file: str) -> int:
    """<bag>_12.mcap is the bag's 13th."""
    match = re.search(r"_(\d+)\.\w+$", file)
    return int(match[1]) if match else -1


def runs(marks: str, files: Iterable[str]) -> list[Run]:
    """`marks`: the bag's runs.txt, as sub_bringup/recorder.py writes it; `files`: the bag's."""
    recorded = sorted((f for f in files if number(f) >= 0), key=number)
    found = []
    for line in marks.splitlines():
        mark, when, file, mission = (*line.split("\t"), "", "", "", "")[:4]
        if mark == "released":
            files_since = tuple(f for f in recorded if number(f) >= number(file))
            found.append(Run(when, "", files_since, mission))
        elif mark == "killed" and found:
            began = found[-1]
            until = tuple(f for f in began.files if number(f) <= number(file))
            found[-1] = Run(began.released, when, until, mission or began.mission)
    return found


@dataclass(frozen=True)
class Bag:
    path: Path
    size: int  # [bytes]
    written: float  # when last [s]

    @property
    def finished(self) -> bool:
        return (self.path / "metadata.yaml").exists()

    @property
    def recording(self) -> bool:
        return not self.finished and time.time() - self.written < RECORDING

    @property
    def runs(self) -> list[Run]:
        marks = self.path / "runs.txt"
        return runs(
            marks.read_text() if marks.exists() else "", (f.name for f in self.path.iterdir())
        )


def bags(folder: Path) -> list[Bag]:
    """Oldest first. Folders without recordings are none: BAG_DIR may be a whole disk."""
    found = []
    for path in folder.iterdir() if folder.is_dir() else ():
        if any(path.glob("*.mcap")):
            files = [f.stat() for f in path.iterdir() if f.is_file()]
            size, written = sum(f.st_size for f in files), max(f.st_mtime for f in files)
            found.append(Bag(path, size, written))
    return sorted(found, key=lambda bag: bag.written)


def free(folder: Path) -> int:
    there = next(path for path in (folder, *folder.absolute().parents) if path.exists())
    return shutil.disk_usage(there).free


def show(folder: Path) -> int:
    found = bags(folder)
    for bag in found:
        state = (
            ""
            if bag.finished
            else "  recording"
            if bag.recording
            else "  cut off: ros2 bag reindex"
        )
        print(f"{bag.size / GB:7.2f} GB  {bag.path.name}{state}")
        for run in bag.runs:
            until = f"to {run.killed[11:]}" if run.killed else "still released"
            print(f"{'':12}run {run.released[11:]} {until}  {run.mission}")
    total = sum(bag.size for bag in found)
    print(f"{total / GB:7.2f} GB in {len(found)} bags in {folder}, {free(folder) / GB:.0f} GB free")
    return 0


def prune(folder: Path, names: Sequence[str], keep: int | None, yes: bool) -> int:
    found = bags(folder)
    if unknown := sorted(set(names) - {bag.path.name for bag in found}):
        print(f"no such bag: {', '.join(unknown)}", file=sys.stderr)
        return 2
    if keep is None and not names:
        print("say what: --keep N, or the names of the bags to delete", file=sys.stderr)
        return 2
    doomed = [bag for bag in found if bag.path.name in names] if names else found[: -keep or None]
    if busy := [bag for bag in doomed if bag.recording]:
        print(f"left alone, it is being recorded: {', '.join(bag.path.name for bag in busy)}")
        doomed = [bag for bag in doomed if bag not in busy]
    if not doomed:
        print("nothing to delete")
        return 0
    for bag in doomed:
        print(f"{bag.size / GB:7.2f} GB  {bag.path.name}")
    print(f"{sum(bag.size for bag in doomed) / GB:7.2f} GB in all")
    if not yes:
        if not sys.stdin.isatty():
            print("nothing was deleted: add --yes", file=sys.stderr)
            return 1
        if input("Delete these for good? Type yes: ").strip().lower() != "yes":
            print("nothing was deleted")
            return 1
    for bag in doomed:
        shutil.rmtree(bag.path)
    print(f"deleted {len(doomed)} bags, {free(folder) / GB:.0f} GB free")
    return 0


def fetch(folder: Path, vehicle: str, name: str | None, whole: bool) -> int:
    """The copy goes on where a broken one stopped."""
    with tempfile.TemporaryDirectory() as control:
        # One connection, so one password
        ssh = ["ssh", "-o", "ControlMaster=auto", "-o", f"ControlPath={control}/ssh"]
        ssh += ["-o", "ControlPersist=60", "-o", "ConnectTimeout=5"]
        ssh += ["-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=4"]  # a pulled tether

        def there(command: str) -> str:
            run = subprocess.run(
                [*ssh, vehicle, command], stdout=subprocess.PIPE, text=True, check=True
            )
            return run.stdout

        try:
            configured = bag_dir(there(f"cat {RUN_ENV} 2>/dev/null || true"))
            remote = there(f"cd thalassic && cd {configured} && pwd").strip()
            newest = name or there(f"cd {remote} && ls -td */ | head -n 1").strip().rstrip("/")
            if not newest:
                print(f"{vehicle} has no bags", file=sys.stderr)
                return 1
            source = f"{remote}/{newest}"
            files = there(f"ls {source}").split()
            marks = there(f"cat {source}/runs.txt") if "runs.txt" in files else ""
            found = runs(marks, files)
            wanted, target = files, folder / newest
            if found and not whole:
                last = found[-1]
                if not last.killed and "metadata.yaml" not in files:
                    print("The last run is not over: its last file is still being written.")
                started = re.sub(r"\W+", "-", f"{last.released} {last.mission}").strip("-")
                wanted, target = [*last.files, "runs.txt", "changes.diff"], folder / started
                print(f"The run from {last.released} to {last.killed or 'the end'}, {last.mission}")
            target.mkdir(parents=True, exist_ok=True)
            # One that was made here, for fewer files, would look complete to rsync.
            (target / "metadata.yaml").unlink(missing_ok=True)
            sources = [f"{vehicle}:{source}/{file}" for file in wanted if file in files]
            command = ["rsync", "--archive", "--partial", "--append-verify", "--info=progress2"]
            subprocess.run([*command, "-e", " ".join(ssh), *sources, f"{target}/"], check=True)
        except subprocess.CalledProcessError as error:
            print(
                f"{error.cmd[0]} to {vehicle} failed ({error.returncode}). Say it again to go on"
                " where it stopped",
                file=sys.stderr,
            )
            return 1
        finally:
            subprocess.run([*ssh, "-O", "exit", vehicle], stderr=subprocess.DEVNULL, check=False)
    # The vehicle's is of the whole bag, and only there once that is finished.
    if not (target / "metadata.yaml").exists():
        if shutil.which("ros2"):
            subprocess.run(["ros2", "bag", "reindex", str(target)], check=False)
        else:
            print(f"To replay it: ros2 bag reindex {target}")
    print(f"In {target}")
    return 0


def main(argv=None) -> int:
    doc = (__doc__ or "").partition("\n\n")
    parser = argparse.ArgumentParser(
        description=doc[0], epilog=doc[2], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dir", type=Path, help="where the bags are")
    commands = parser.add_subparsers(dest="command", metavar="list | fetch | prune")
    commands.add_parser("list", help="what there is (the default)")
    pruning = commands.add_parser("prune", help="delete some, after asking")
    pruning.add_argument("names", nargs="*", metavar="NAME", help="these")
    pruning.add_argument("--keep", type=int, metavar="N", help="all but the N newest")
    pruning.add_argument("--yes", action="store_true", help="without asking")
    fetching = commands.add_parser("fetch", help="copy the last run from the vehicle")
    fetching.add_argument("vehicle", nargs="?", default=VEHICLE, metavar="USER@HOST")
    fetching.add_argument("--bag", metavar="NAME", help="from this bag, not the newest")
    fetching.add_argument("--whole", action="store_true", help="the bag, not only its last run")
    args = parser.parse_args(argv)
    run_env = Path.home() / RUN_ENV
    saved = run_env.read_text() if run_env.exists() else ""
    folder = args.dir or WORKSPACE / Path(bag_dir(saved)).expanduser()

    if args.command == "prune":
        if args.keep is not None and (args.keep < 0 or args.names):
            parser.error("prune takes names, or --keep and a number of 0 or more")
        return prune(folder, args.names, args.keep, args.yes)
    if args.command == "fetch":
        return fetch(folder, args.vehicle, args.bag, args.whole)
    return show(folder)


if __name__ == "__main__":
    sys.exit(main())
