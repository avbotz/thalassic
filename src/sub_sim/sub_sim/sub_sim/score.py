"""Runs whole missions in the headless simulator, one after another, and tabulates their scores.

    ros2 run sub_sim score --seeds 5 --courses D1,A1 --roles SURVEY,SEARCH --coin-flip random

The score to believe is the one in `pool` conditions, the default, over at least 24 runs on several
courses; the worst says more than the mean. `--conditions ideal` only compares two versions, best over
the same courses, roles and seeds (--against), which are the same props and noise.

A run that fails for another reason than the mission is tried once more, and then listed apart
instead of counting as zero; the exit status is 2. The same command with the same --out carries on
where it stopped.
"""

import argparse
import itertools
import json
import math
import random
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import yaml

from sub_common.domain import own_domain
from sub_description.vehicle import load_vehicle
from sub_sim.conditions import Conditions, pretended
from sub_sim.processes import launched
from sub_sim.referee import BLEW_UP, clock

START_TIMEOUT = 90.0  # [s]
STALL_TIMEOUT = 30.0  # [s]
NODE_DIED = "process has died"
TASKS = ("gate", "slalom", "bins", "torpedoes", "octagon", "home", "pinger", "time")
KEPT = ("score", "tasks", "time", "ended", "touched", "held")
KEPT += ("real_time_factor", "events", "start", "errors")
ENOUGH_RUNS = 24


@dataclass(frozen=True)
class Run:
    course: str
    role: str
    seed: int
    coin_flip: str

    @property
    def name(self) -> str:
        return f"{self.course}_{self.role}_{self.seed}_{self.coin_flip}"


class Broken(Exception):
    pass


def runs_of(args: argparse.Namespace) -> list[Run]:
    def coin(course: str, role: str, seed: int) -> str:
        if args.coin_flip != "random":
            return args.coin_flip
        return random.Random(f"{course} {role} {seed}").choice(("heads", "tails"))

    return [
        Run(course, role, seed, coin(course, role, seed))
        for seed, course, role in itertools.product(args.seeds, args.courses, args.roles)
    ]


class Progress:
    """By the clock on sim_referee's reports. Times are on the wall [s]."""

    def __init__(self, timeout: float):
        self._timeout = timeout
        self._began = self._moved = time.monotonic()
        self._first: tuple[float, float] | None = None  # wall, simulated
        self._simulated = -math.inf

    def note(self, now: float, simulated: float) -> None:
        if simulated > self._simulated:
            self._simulated, self._moved = simulated, now
            self._first = self._first or (now, simulated)

    def real_time_factor(self, now: float) -> float | None:
        wall = now - self._first[0]
        return round((self._simulated - self._first[1]) / wall, 2) if wall > 0.0 else None

    def fail_if_stuck(self, now: float) -> None:
        if self._first is None and now - self._began > START_TIMEOUT:
            raise Broken(f"no odometry in {START_TIMEOUT:.0f} s")
        if self._first and now - self._moved > STALL_TIMEOUT:
            at = f"at {self._simulated:.0f} s"
            raise Broken(f"no simulated progress for {STALL_TIMEOUT:.0f} s, {at}")
        if now - self._began > self._timeout:
            raise Broken(f"not over after {self._timeout:.0f} s")


def watch(
    process: subprocess.Popen, log: Path, scores: Path, timeout: float, stopping: threading.Event
) -> dict:
    progress = Progress(timeout)
    with open(log, errors="replace") as new_lines:
        while not stopping.wait(0.1):
            now = time.monotonic()
            for line in new_lines:
                if NODE_DIED in line:
                    raise Broken(line.strip())
            if scores.exists():
                report = json.loads(scores.read_text())
                progress.note(now, report["clock"])
                if report["state"] == "over":
                    if report["ended"].startswith(BLEW_UP):
                        raise Broken(f"{report['ended']} after {report['time']:.0f} s")
                    return {**report, "real_time_factor": progress.real_time_factor(now)}
            if process.poll() is not None:
                raise Broken(f"the launch ended by itself ({process.returncode})")
            progress.fail_if_stuck(now)
    raise KeyboardInterrupt


class Batch:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out: Path = args.out
        self.results = self.out / "results.jsonl"
        self.stopping = threading.Event()
        self._lock = threading.Lock()

    def done(self) -> dict[str, dict]:
        if not self.results.exists():
            return {}
        lines = self.results.read_text().splitlines()
        return {result["name"]: result for result in map(json.loads, lines)}

    def command(self, run: Run, folder: Path) -> list[str]:
        args = self.args
        values = {
            "headless": "true",
            "mission": args.mission,
            "course": run.course,
            "role": run.role,
            "seed": run.seed,
            "coin_flip": run.coin_flip,
            "pinger": args.pinger,
            "conditions": args.conditions,
            "realtime_factor": args.realtime_factor,
            "score_dir": folder,
            "foxglove_port": 0,
            "groot_port": 0,
        }
        arguments = [f"{name}:={value}" for name, value in values.items()]
        return [
            "ros2",
            "launch",
            "sub_sim",
            "sim_launch.py",
            *arguments,
            *args.launch_arguments,
        ]

    def attempt(self, run: Run, folder: Path) -> dict:
        shutil.rmtree(folder, ignore_errors=True)
        with (
            own_domain() as domain,
            launched(self.command(run, folder), folder, domain) as (process, log),
        ):
            return watch(process, log, folder / "score.json", self.args.timeout, self.stopping)

    def execute(self, run: Run) -> None:
        began, broken, report = time.monotonic(), [], None
        while report is None and len(broken) < 2:
            folder = self.out / (f"{run.name}_again" if broken else run.name)
            try:
                report = self.attempt(run, folder)
            except Broken as why:
                broken.append(str(why))
                self.say(f"{run.name}: {why}" + (", trying again" if len(broken) == 1 else ""))
        found = {**{k: report[k] for k in KEPT}, "took": report["role"]} if report else {}
        result = {"name": run.name, **found, **asdict(run), "broken": broken}
        result["wall"] = round(time.monotonic() - began, 1)
        # At once: whatever ends this process leaves whole lines
        with self._lock, open(self.results, "ab", buffering=0) as lines:
            lines.write(json.dumps(result).encode() + b"\n")
        self.say(row(result) if report else f"{run.name}: gave up")

    def say(self, text: str) -> None:
        with self._lock:
            print(text, flush=True)

    def run(self, runs: list[Run]) -> None:
        def execute(run: Run) -> None:
            if not self.stopping.is_set():
                self.execute(run)

        with ThreadPoolExecutor(self.args.jobs) as pool:
            running = [pool.submit(execute, run) for run in runs]
            try:
                for future in running:
                    future.result()
            except BaseException:
                self.stopping.set()
                raise


def header() -> str:
    tasks = " ".join(f"{task[:7]:>7}" for task in TASKS)
    return f"{'run':<26}{'score':>7}  {tasks}  {'time':>5} {'speed':>5} {'touched':>7}  ended"


def row(result: dict) -> str:
    tasks = " ".join(f"{result['tasks'].get(task, 0):>7g}" for task in TASKS)
    speed = f"{result['real_time_factor']:.2f}" if result["real_time_factor"] else "-"
    touched = f"{sum(result['touched'].values()):.0f} s" if result["touched"] else "-"
    held = "".join(f", HELD by {name} for {s:.0f} s" for name, s in result["held"].items())
    return (
        f"{result['name']:<26}{result['score']:>7g}  {tasks}  {clock(result['time']):>5} {speed:>5} "
        f"{touched:>7}  {result['ended']}{held}"
    )


def summary(results: list[dict]) -> dict:
    scored = [result for result in results if "score" in result]
    scores = [result["score"] for result in scored]
    if not scores:
        return {"runs": 0, "broken": [result["name"] for result in results]}
    return {
        "runs": len(scored),
        "mean": round(statistics.fmean(scores), 1),
        "median": round(statistics.median(scores), 1),
        "worst": min(scores),
        "worst_tenth": round(statistics.fmean(sorted(scores)[: max(len(scores) // 10, 1)]), 1),
        "best": max(scores),
        "spread": round(statistics.stdev(scores), 1) if len(scores) > 1 else 0.0,
        "held": sum(bool(result["held"]) for result in scored),
        "cut_short": sum(" during " in result["ended"] for result in scored),
        "touched": sum(bool(result["touched"]) for result in scored),
        "tasks": {
            task: {
                "scored": sum(task in result["tasks"] for result in scored),
                "mean": round(statistics.fmean(r["tasks"].get(task, 0.0) for r in scored), 1),
            }
            for task in TASKS
        },
        "broken": [result["name"] for result in results if "score" not in result],
    }


def print_summary(results: list[dict], total: dict, assumed: str) -> None:
    print("", assumed, header(), sep="\n")
    for result in results:
        if "score" in result:
            print(row(result))
    if total["runs"]:
        print(
            f"\n{total['runs']} runs: mean {total['mean']:g}, median {total['median']:g}, worst tenth "
            f"{total['worst_tenth']:g}, worst {total['worst']:g}, best {total['best']:g}, spread "
            f"{total['spread']:g}"
        )
        if total["runs"] < ENOUGH_RUNS:
            print(
                f"  too few to say what to expect: that takes {ENOUGH_RUNS}, over several courses"
            )
        print(
            f"  held by something in {total['held']}, cut short during a task in "
            f"{total['cut_short']}, touched something in {total['touched']}"
        )
        for task, of in total["tasks"].items():
            print(
                f"  {task:<10} scored in {of['scored']:>3} of {total['runs']}, mean {of['mean']:g}"
            )
    for result in results:
        if "score" not in result:
            print(f"broken, not counted: {result['name']}: {'; '.join(result['broken'])}")


def print_comparison(results: list[dict], other: Path, ours: dict) -> None:
    about = other.with_name("batch.json")
    theirs = json.loads(about.read_text()) if about.exists() else {}
    if changed := [name for name in ours if theirs and theirs.get(name) != ours[name]]:
        print(f"\n{other} was made with other settings: {', '.join(changed)}")
    lines = map(json.loads, other.read_text().splitlines())
    before = {result["name"]: result["score"] for result in lines if "score" in result}
    pairs = [
        (r["score"], before[r["name"]]) for r in results if "score" in r and r["name"] in before
    ]
    if len(pairs) < 2:
        print(f"\n{other}: fewer than two runs in common")
        return
    gains = [now - then for now, then in pairs]
    error = statistics.stdev(gains) / math.sqrt(len(gains))
    print(f"\nagainst {other}: {statistics.fmean(gains):+.0f} +-{error:.0f} over {len(gains)} runs")


def _list(text: str) -> list[str]:
    return [item for item in text.split(",") if item]


def _seeds(text: str) -> list[int]:
    """`5`: the first five. `3,8`: those."""
    seeds = [int(item) for item in _list(text)]
    return seeds if "," in text else list(range(seeds[0]))


def parse(argv: list[str]) -> argparse.Namespace:
    paragraphs = __doc__.split("\n\n")
    parser = argparse.ArgumentParser(
        description=paragraphs[0], epilog=" ".join(paragraphs[2:4]).replace("\n", " ")
    )
    parser.add_argument("--mission", default="competition", help="as sim_launch.py's argument")
    parser.add_argument("--seeds", type=_seeds, default=[0], help="how many, or which: 3,8,")
    parser.add_argument("--courses", type=_list, default=["D1"], help="D1,A1,M2,...")
    parser.add_argument("--roles", type=_list, default=["SURVEY"], help="SURVEY,SEARCH")
    parser.add_argument("--coin-flip", default="none", choices=["none", "heads", "tails", "random"])
    parser.add_argument(
        "--pinger", default="off", choices=["off", "random"], help="as sim_launch.py's argument"
    )
    parser.add_argument(
        "--conditions",
        default="pool",
        help="what is off, and what the networks find: pool, ideal, dark (config/conditions), or a "
        "file of your own",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="runs at a time: each takes some 3 cores"
    )
    parser.add_argument(
        "--realtime-factor", type=float, default=1.0, help="how fast to simulate, if the CPU can"
    )
    parser.add_argument("--timeout", type=float, default=5400.0, help="of a run, on the wall [s]")
    parser.add_argument("--min-score", type=float, help="exit with 1 if the mean is below")
    parser.add_argument(
        "--against", type=Path, help="results.jsonl of another version to compare to"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="folder for results and logs, by default ~/.ros/score/<date>; the same again carries on",
    )
    parser.add_argument("launch_arguments", nargs="*", help="more for sim_launch.py: name:=value")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if not (args.seeds and args.courses and args.roles):
        parser.error("that makes no runs: seed 0 alone is --seeds 1, or --seeds 0,")
    if bad := [argument for argument in args.launch_arguments if ":=" not in argument]:
        parser.error(f"not name:=value: {' '.join(bad)}")
    for name in ("mission", "pinger", "conditions"):
        if any(argument.startswith(f"{name}:=") for argument in args.launch_arguments):
            parser.error(f"say --{name} instead of {name}:=")
    if args.out is None:
        args.out = Path.home() / ".ros" / "score" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    args.out = args.out.expanduser().absolute()
    return args


def settings(args: argparse.Namespace) -> dict:
    given = dict(argument.split(":=", 1) for argument in args.launch_arguments)
    vehicle = load_vehicle()
    conditions = Conditions.load(args.conditions, given)
    told = {
        "mission": args.mission,
        "pinger": args.pinger,
        "launch_arguments": [
            argument for argument in args.launch_arguments if not argument.startswith("record:=")
        ],
        "vehicle": vehicle.name,
        "fitted": vehicle.capabilities,
        "pretended": pretended(vehicle, given.get("grabber", "auto")),
        "conditions": asdict(conditions),
    }
    return json.loads(json.dumps(told))


def described(settings: dict) -> str:
    text = yaml.safe_dump(settings, sort_keys=False, default_flow_style=None)
    if settings["pretended"]:
        text += f"as if it had {', '.join(settings['pretended'])}, WHICH IS NOT FITTED\n"
    return text


def claim(out: Path, assumed: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    about = out / "batch.json"
    if about.exists() and json.loads(about.read_text()) != assumed:
        sys.exit(f"{out} holds a batch with other settings: {about.read_text()}")
    about.write_text(json.dumps(assumed))


def interrupt(*_) -> None:
    raise KeyboardInterrupt


def main() -> None:
    args = parse(sys.argv[1:])
    try:
        assumed = settings(args)
    except ValueError as wrong:
        sys.exit(str(wrong))
    claim(args.out, assumed)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)

    batch, runs = Batch(args), runs_of(args)
    done = batch.done()
    left = [run for run in runs if "score" not in done.get(run.name, {})]
    print(described(assumed))
    print(f"{len(left)} runs to go of {len(runs)}, results in {args.out}\n\n{header()}", flush=True)
    try:
        batch.run(left)
    except KeyboardInterrupt:
        print("\ninterrupted: the same command with this --out carries on", file=sys.stderr)
        sys.exit(130)

    done = batch.done()
    results = [done[run.name] for run in runs]
    total = summary(results)
    (args.out / "summary.json").write_text(json.dumps(total, indent=1))
    print_summary(results, total, described(assumed))
    if args.against:
        print_comparison(results, args.against, assumed)
    if total["broken"]:
        sys.exit(2)
    if args.min_score is not None and total["mean"] < args.min_score:
        sys.exit(f"the mean of {total['mean']:g} is below {args.min_score:g}")


if __name__ == "__main__":
    main()
