#!/usr/bin/env python3
"""The recorded bags in bags/, one per run: list them, make room, fetch one.

    bags.py                       list them: size, name, and which hold a run or are not finished
    bags.py fetch                 on a laptop: copy the vehicle's last finished run into bags/
    bags.py fetch --bag NAME      ... or the one of that name
    bags.py prune --keep 5        delete all but the 5 newest, after asking
    bags.py prune NAME ...        delete these, after asking

A bag is finished at the kill that ends its run. The wait after the last kill is a bag too, and counts
for --keep. Nothing is ever deleted but by prune.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
VEHICLE = os.environ.get("THALASSIC_VEHICLE", "avbotz@192.168.5.245")
GB = 1e9
# [s]
RECORDING = 30.0


@dataclass(frozen=True)
class Bag:
    path: Path
    size: int  # [bytes]
    written: float

    @property
    def finished(self) -> bool:
        return (self.path / "metadata.yaml").exists()

    @property
    def recording(self) -> bool:
        return not self.finished and time.time() - self.written < RECORDING


def bags(folder: Path) -> list[Bag]:
    found = []
    for path in folder.glob("*"):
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
        notes = "  a run" if (bag.path / "released").exists() else ""
        if bag.recording:
            notes += "  recording"
        elif not bag.finished:
            notes += "  cut off: ros2 bag reindex"
        print(f"{bag.size / GB:7.2f} GB  {bag.path.name}{notes}")
    total = sum(bag.size for bag in found)
    print(f"{total / GB:7.2f} GB in {len(found)} bags in {folder}, {free(folder) / GB:.0f} GB free")
    return 0


def prune(folder: Path, names: Sequence[str], keep: int | None, yes: bool) -> int:
    found = bags(folder)
    if unknown := sorted(set(names) - {bag.path.name for bag in found}):
        print(f"no such bag: {', '.join(unknown)}", file=sys.stderr)
        return 2
    if names:
        doomed = [bag for bag in found if bag.path.name in names]
    elif keep is not None:
        doomed = found[: -keep or None]
    else:
        print("say what: --keep N, or the names of the bags to delete", file=sys.stderr)
        return 2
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


def fetch(folder: Path, vehicle: str, name: str | None) -> int:
    with tempfile.TemporaryDirectory() as control:
        ssh = ["ssh", "-o", "ControlMaster=auto", "-o", f"ControlPath={control}/ssh"]
        ssh += ["-o", "ControlPersist=60", "-o", "ConnectTimeout=5"]
        ssh += ["-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=4"]
        try:
            remote = "thalassic/bags"
            # metadata.yaml is written last
            marks = f"cd {remote} && ls -t */metadata.yaml */released 2>/dev/null || true"
            answer = subprocess.check_output([*ssh, vehicle, marks], text=True)
            listed = [mark.split("/") for mark in answer.splitlines()]
            finished = [bag for bag, file in listed if file == "metadata.yaml"]
            runs = [bag for bag in finished if [bag, "released"] in listed]
            if not (name or runs):
                print(f"{vehicle} has no finished run in {remote}", file=sys.stderr)
                return 1
            bag = name or runs[0]
            target = folder / bag
            folder.mkdir(parents=True, exist_ok=True)
            command = ["rsync", "--archive", "--partial", "--append-verify", "--info=progress2"]
            command += ["-e", " ".join(ssh), f"{vehicle}:{remote}/{bag}/", f"{target}/"]
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as error:
            print(
                f"{error.cmd[0]} to {vehicle} failed ({error.returncode}). Say it again to go on"
                " where it stopped",
                file=sys.stderr,
            )
            return 1
        finally:
            subprocess.run([*ssh, "-O", "exit", vehicle], stderr=subprocess.DEVNULL, check=False)
    print(f"In {target}")
    return 0


def main(argv=None) -> int:
    doc = (__doc__ or "").partition("\n\n")
    parser = argparse.ArgumentParser(
        description=doc[0], epilog=doc[2], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dir", type=Path, default=WORKSPACE / "bags", help="where the bags are")
    commands = parser.add_subparsers(dest="command", metavar="list | fetch | prune")
    commands.add_parser("list", help="what there is (the default)")
    pruning = commands.add_parser("prune", help="delete some, after asking")
    pruning.add_argument("names", nargs="*", metavar="NAME", help="these")
    pruning.add_argument("--keep", type=int, metavar="N", help="all but the N newest")
    pruning.add_argument("--yes", action="store_true", help="without asking")
    fetching = commands.add_parser("fetch", help="copy a bag from the vehicle")
    fetching.add_argument("vehicle", nargs="?", default=VEHICLE, metavar="USER@HOST")
    fetching.add_argument("--bag", metavar="NAME", help="this one, not the last run")
    args = parser.parse_args(argv)

    if args.command == "prune":
        if args.keep is not None and (args.keep < 0 or args.names):
            parser.error("prune takes names, or --keep and a number of 0 or more")
        return prune(args.dir, args.names, args.keep, args.yes)
    if args.command == "fetch":
        return fetch(args.dir, args.vehicle, args.bag)
    return show(args.dir)


if __name__ == "__main__":
    sys.exit(main())
