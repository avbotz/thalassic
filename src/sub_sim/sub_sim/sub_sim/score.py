"""Runs whole missions in the headless simulator, one after another, and tabulates their scores.

    ros2 run sub_sim score --seeds 5 --courses D1,A1 --roles SURVEY,SEARCH --coin-flip random

In `pool` conditions, unless told otherwise: with all that is off on a pool day, and the networks as
they are (config/conditions). That is the score to believe, over at least 24 runs on several courses;
its worst and whether a run got stuck say more than the mean. `--conditions ideal` is for comparing
two versions, and says nothing about a pool.

Each run is a sim_launch.py on a ROS domain of its own, and ends when sim_referee says so. One that
fails for another reason than the mission (the simulator does not come up or stops, a node dies) is
tried once more, and then listed apart instead of counting as zero; the exit status is 2. The same
course, role and seed are the same props and noise, so two versions are best compared over the same
runs (--against); no two runs are the same all the same, as the nodes' timing is not.

Results go to --out as they come, a line of JSON for each run in results.jsonl beside each run's
logs; the same command with the same --out carries on where it stopped.
"""

import argparse
import contextlib
import ctypes
import json
import math
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory

from sub_description.domain import NoDomain, own_domain
from sub_description.vehicle import load_vehicle
from sub_sim.conditions import Conditions, pretended
from sub_sim.referee import BLEW_UP
from sub_sim.simulated_detector import QUALITIES

START_TIMEOUT = 90.0  # [s] for the simulator's first odometry
STALL_TIMEOUT = 30.0  # [s] without simulated progress
DIED = "process has died"  # what ros2 launch says of a node that did
MARK = "SUB_SIM_SCORE_RUN"  # in the environment of all that a run starts
TASKS = ("gate", "slalom", "bins", "torpedoes", "octagon", "home", "pinger", "time")
GAINS = "control/gains_sim.yaml"  # sim_launch.py's,
VEHICLES_GAINS = "control/gains.yaml"  # and the vehicle's
ENOUGH = 24  # runs, before their mean and their worst say what to expect
LIBC = ctypes.CDLL(None)  # loaded before any fork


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
    """The run says nothing about the mission."""


def runs_of(args: argparse.Namespace) -> list[Run]:
    runs = []
    for seed in args.seeds:
        for course in args.courses:
            for role in args.roles:
                flip = args.coin_flip
                if flip == "random":
                    flip = random.Random(f"{course} {role} {seed}").choice(("heads", "tails"))
                runs.append(Run(course, role, seed, flip))
    return runs


def interrupted_with_us() -> None:
    """In the child: SIGINT when we die, however we do, so that launch still stops its nodes. A
    script's background jobs ignore that signal, and hand that down."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    pr_set_pdeathsig = 1
    LIBC.prctl(pr_set_pdeathsig, signal.SIGINT)


def marked(mark: str) -> list[int]:
    """The processes a run started that still exist, wherever they went."""
    pids = []
    for environ in Path("/proc").glob("[0-9]*/environ"):
        with contextlib.suppress(OSError):  # gone, or not ours
            if f"{MARK}={mark}".encode() in environ.read_bytes():
                pids.append(int(environ.parent.name))
    return pids


def stop(process: subprocess.Popen, mark: str) -> None:
    """SIGINT is what ros2 launch stops its nodes on; whatever is left after that is ended by
    hand."""
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=20.0)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        deadline = time.monotonic() + 5.0
        for pid in marked(mark):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, sig)
        while marked(mark) and time.monotonic() < deadline:
            time.sleep(0.1)
            process.poll()  # reaps it
    process.wait()


@contextlib.contextmanager
def launched(
    command: list[str], folder: Path, domain: int
) -> Iterator[tuple[subprocess.Popen, Path]]:
    """The process and its log. Nothing it started outlives this."""
    mark, scratch, log = uuid.uuid4().hex, folder / "tmp", folder / "launch.log"
    scratch.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        MARK: mark,
        "ROS_DOMAIN_ID": str(domain),
        "ROS_LOG_DIR": str(folder / "ros"),
        "TMPDIR": str(scratch),
        "PYTHONUNBUFFERED": "1",
    }
    with open(log, "wb") as out:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # Ctrl-C is for us: we stop it in order
            preexec_fn=interrupted_with_us,
        )
        try:
            yield process, log
        finally:
            stop(process, mark)
            shutil.rmtree(scratch, ignore_errors=True)


def watch(
    process: subprocess.Popen, log: Path, scores: Path, timeout: float, stopping: threading.Event
) -> dict:
    """sim_referee's report once the run is over, with the real-time factor."""
    began = moved = time.monotonic()
    first: tuple[float, float] | None = None  # wall and simulated time of the first report
    simulated, read = -math.inf, 0
    while not stopping.wait(0.5):
        now = time.monotonic()
        with open(log, errors="replace") as lines:
            lines.seek(read)
            for line in lines:
                if DIED in line:
                    raise Broken(line.strip())
            read = lines.tell()
        report = json.loads(scores.read_text()) if scores.exists() else None
        if report and report["clock"] > simulated:
            simulated, moved = report["clock"], now
            first = first or (now, simulated)
        if report and report["state"] == "over":
            if report["ended"].startswith(BLEW_UP):
                raise Broken(f"{report['ended']} after {report['time']:.0f} s")
            wall, start = now - first[0], first[1]
            report["real_time_factor"] = round((simulated - start) / wall, 2) if wall > 1 else None
            return report
        if process.poll() is not None:
            raise Broken(f"the launch ended by itself ({process.returncode})")
        if first is None and now - began > START_TIMEOUT:
            raise Broken(f"no odometry in {START_TIMEOUT:.0f} s")
        if first and now - moved > STALL_TIMEOUT:
            raise Broken(f"no simulated progress for {STALL_TIMEOUT:.0f} s, at {simulated:.0f} s")
        if now - began > timeout:
            raise Broken(f"not over after {timeout:.0f} s")
    raise KeyboardInterrupt


class Batch:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out: Path = args.out
        self.results = self.out / "results.jsonl"
        self.stopping = threading.Event()
        self._lock = threading.Lock()

    def done(self) -> dict[str, dict]:
        """The results there are by the runs' names, a later one replacing an earlier."""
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
            "hydrophones": "pings",  # finding them in samples takes as much CPU as the mission
            "conditions": args.conditions,
            **({"quality": args.quality} if args.quality else {}),
            "realtime_factor": args.realtime_factor,
            "score_dir": folder,
            # Nobody watches
            "foxglove_port": 0,
            "groot_port": 0,
        }
        arguments = [f"{name}:={value}" for name, value in values.items()]
        return [
            "ros2",
            "launch",
            "sub_bringup",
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
        began, broken = time.monotonic(), []
        for attempt in (1, 2):
            folder = self.out / (run.name if attempt == 1 else f"{run.name}_again")
            try:
                report = self.attempt(run, folder)
            except (Broken, NoDomain) as why:
                broken.append(str(why))
                self.say(f"{run.name}: {why}" + (", trying again" if attempt == 1 else ""))
                continue
            kept = ("score", "tasks", "time", "ended", "touched", "held", "role")
            kept += ("real_time_factor", "events", "start", "errors")
            result = {k: report[k] for k in kept} | {"took": report["role"]}
            break
        else:
            result = {}
        result = {"name": run.name, **result, **asdict(run), "broken": broken}
        result["wall"] = round(time.monotonic() - began, 1)
        # At once: whatever ends this process leaves whole lines
        with self._lock, open(self.results, "ab", buffering=0) as lines:
            lines.write(json.dumps(result).encode() + b"\n")
        self.say(row(result) if "score" in result else f"{run.name}: gave up")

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
                self.stopping.set()  # the rest stop what they launched
                raise


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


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
    """Of the runs that scored, and what became of the others."""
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


def print_summary(results: list[dict], total: dict, assumed: list[str]) -> None:
    print("", *assumed, "", header(), sep="\n")
    for result in results:
        if "score" in result:
            print(row(result))
    if total["runs"]:
        print(
            f"\n{total['runs']} runs: mean {total['mean']:g}, median {total['median']:g}, worst tenth "
            f"{total['worst_tenth']:g}, worst {total['worst']:g}, best {total['best']:g}, spread "
            f"{total['spread']:g}"
        )
        if total["runs"] < ENOUGH:
            print(f"  too few to say what to expect: that takes {ENOUGH}, over several courses")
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
    """Run by run: what the props and the noise make of a score is then mostly the same in both."""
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


def top_speed(gains: str) -> float:
    """[m/s] ahead, by a control profile as sim_launch.py's `gains` names it."""
    file = Path(get_package_share_directory("sub_bringup")) / "config" / gains
    try:
        [profile] = yaml.safe_load(file.read_text()).values()
        return profile["ros__parameters"]["trajectory"]["horizontal"][0]
    except (OSError, AttributeError, LookupError, TypeError, ValueError, yaml.YAMLError) as e:
        raise ValueError(f"gains: {file} does not say how fast the vehicle goes ({e!r})") from e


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
        "--pinger", default="off", choices=["off", "torpedo_board", "octagon", "random"]
    )
    parser.add_argument(
        "--conditions",
        default="pool",
        help="what is off: pool, ideal, dark (config/conditions), or a file of your own",
    )
    parser.add_argument(
        "--quality", choices=[*QUALITIES], help="of the networks, if not the conditions'"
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
    # They would be told to the launch, and not to who reads the table
    for name in ("mission", "pinger", "conditions", "quality"):
        if any(argument.startswith(f"{name}:=") for argument in args.launch_arguments):
            parser.error(f"say --{name} instead of {name}:=")
    if args.out is None:
        args.out = Path.home() / ".ros" / "score" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    args.out = args.out.expanduser().absolute()
    return args


class Assumed:
    """What a score is made with, and makes two of them comparable, besides the runs themselves."""

    def __init__(self, args: argparse.Namespace):
        given = dict(argument.split(":=", 1) for argument in args.launch_arguments)
        self.conditions = Conditions.load(args.conditions, {**given, "quality": args.quality or ""})
        self.vehicle = load_vehicle(given.get("robot_name", "marlin_v3"))
        self.pretended = pretended(self.vehicle, given.get("grabber", "auto"), args.pinger)
        self.gains = given.get("gains", GAINS)
        self.speeds = [top_speed(gains) for gains in (self.gains, VEHICLES_GAINS)]
        self.asked = {
            "mission": args.mission,
            "pinger": args.pinger,
            # Recorded or not, a run is the same
            "launch_arguments": [
                argument
                for argument in args.launch_arguments
                if not argument.startswith(("record:=", "bag_dir:="))
            ],
        }

    def settings(self) -> dict:
        """As JSON gives it back."""
        fitted = {"vehicle": self.vehicle.name, "fitted": self.vehicle.capabilities}
        told = {**self.asked, **fitted, "pretended": self.pretended}
        return json.loads(json.dumps({**told, "conditions": asdict(self.conditions)}))

    def describe(self) -> list[str]:
        """For people, above the scores."""
        has = f"vehicle: {self.vehicle.name} with {', '.join(self.vehicle.capabilities)}"
        if self.pretended:
            has += f"; and as if it had {', '.join(self.pretended)}, WHICH IS NOT FITTED"
        flown, own = self.speeds
        goes = f"control: {self.gains}, up to {flown:g} m/s"
        if flown > own:
            goes += f", WHERE THE VEHICLE GOES {own:g} by {VEHICLES_GAINS}"
        asked = [f"mission {self.asked['mission']}", f"pinger {self.asked['pinger']}"]
        asked += self.asked["launch_arguments"]
        return [*self.conditions.describe(), has, goes, f"asked for: {', '.join(asked)}"]


def main() -> None:
    args = parse(sys.argv[1:])
    try:
        assumed = Assumed(args)
    except ValueError as wrong:
        sys.exit(str(wrong))
    args.out.mkdir(parents=True, exist_ok=True)
    batch, about, settings = Batch(args), args.out / "batch.json", assumed.settings()
    if about.exists() and json.loads(about.read_text()) != settings:
        sys.exit(f"{args.out} holds a batch with other settings: {about.read_text()}")
    about.write_text(json.dumps(settings))

    def interrupt(*_):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)

    runs = runs_of(args)
    done = batch.done()
    left = [run for run in runs if "score" not in done.get(run.name, {})]
    print(*assumed.describe(), sep="\n")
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
    print_summary(results, total, assumed.describe())
    if args.against:
        print_comparison(results, args.against, settings)
    if total["broken"]:
        sys.exit(2)
    if args.min_score is not None and total["mean"] < args.min_score:
        sys.exit(f"the mean of {total['mean']:g} is below {args.min_score:g}")


if __name__ == "__main__":
    main()
