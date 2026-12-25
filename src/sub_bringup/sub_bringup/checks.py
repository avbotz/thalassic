"""What preflight checks, as functions of what it measured. What is not good says what to do about
it."""

import hashlib
import math
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median

from diagnostic_msgs.msg import DiagnosticStatus

from sub_bringup.host import Clock, Jetson, Launch
from sub_bringup.run_config import RUN_ENV, TITLES, differences, is_doubtful, same, say
from sub_bringup.workspace import VEHICLE, task

OK, WARN, FAIL = "ok", "WARN", "FAIL"
GB = 1e9

RESTART, RESET, LOGS = task("restart"), task("reset"), task("logs")
CHOOSE, BAGS = task("run_config"), task("bags")
SETUP = "sudo deploy/jetson/setup.sh, then reboot"

RESERVE = 5.0  # [GB] the recorder leaves free
SLOT = 20.0  # [min] of a time slot, which the disk must hold
SLOT_GB = 15.0  # ... at a rate not measured yet

JITTER, GAP = 0.025, 0.1  # [s] between two thruster commands: the 99th percentile, and the longest
OLD = 3 * 3600.0  # [s] choices made longer ago are probably those of another slot
HOT, TOO_HOT = 80.0, 92.0  # [C]; an Orin slows itself down at 99
VEHICLES = "vehicle.yaml"  # what is in it holds for every gains file
# The focal length a calibration gives over the nominal one: a flat window makes it 1.33 times
# longer in water
FOCAL = (0.75, 1.6)


@dataclass(frozen=True)
class Result:
    level: str
    subject: str
    text: str
    fix: str = ""


@dataclass
class Stream:
    """A topic, and how it arrived while preflight listened."""

    subject: str
    topic: str
    rate: float  # [Hz] it should come at
    fix: str  # what to do if it does not
    minimum: float = 0.8  # of the rate, that will do
    late: float = 0.2  # [s] its stamps may be behind the clock
    stamped: bool = True
    required: bool = True
    count: int = 0
    stamps: list[float] = field(default_factory=list)  # [s]
    ages: list[float] = field(default_factory=list)  # [s], from the stamp to the arrival


def check_streams(streams: Iterable[Stream], seconds: float) -> list[Result]:
    """`seconds`: how long they were counted, by the stack's clock."""
    if seconds <= 0.0:
        text = "/clock stands still or was not heard: no rate was measured"
        return [Result(FAIL, "sensors", text, f"the simulator hangs or died: {LOGS}")]
    results = []
    for s in streams:
        hz = s.count / seconds
        # One less, as it is chance how many of a slow topic fall within the time
        if s.count and s.count + 1 >= s.minimum * s.rate * seconds:
            results.append(Result(OK, s.subject, f"{s.topic} {hz:.0f} Hz"))
        else:
            level = FAIL if s.required else WARN
            found = f"{s.topic} at {hz:.1f} Hz, not {s.rate:g}" if s.count else f"no {s.topic}"
            results.append(Result(level, s.subject, found, s.fix))
        # Ahead of the clock is as wrong: nothing can have been measured then.
        if s.ages and not -0.05 <= (age := median(s.ages)) <= s.late:
            text = f"{s.topic} is stamped {abs(age):.1f} s {'behind' if age > 0 else 'ahead of'} the clock"
            fix = f"the clock moved after its driver had started, or it is swamped: {RESTART}"
            results.append(Result(FAIL, s.subject, text, fix))
    return results


def check_timing(stream: Stream) -> list[Result]:
    """Of the control loop, by the stamps of its commands."""
    gaps = sorted(b - a for a, b in zip(stream.stamps, stream.stamps[1:], strict=False))
    if len(gaps) < 20:
        return []
    late, longest = gaps[math.ceil(0.99 * len(gaps)) - 1], gaps[-1]
    text = f"commands every {median(gaps) * 1e3:.0f} ms, 99% within {late * 1e3:.0f}, all {longest * 1e3:.0f}"
    if late <= JITTER and longest <= GAP:
        return [Result(OK, "control", text)]
    fix = (
        "something takes the processor from sub_control: top. How to give it real-time priority is "
        "at LimitRTPRIO in deploy/jetson/files/thalassic.service"
    )
    return [Result(WARN, "control", text, fix)]


def check_nothing(robot: str, launched: bool, vehicle: bool, sim: bool) -> list[Result]:
    """Without any node to ask. `vehicle`: whether this computer is its."""
    what = "THE STACK DOES NOT ANSWER" if launched else "NOTHING RUNS"
    text = f"{what} as /{robot}: only this computer was checked"
    if launched:
        fix = LOGS
    elif vehicle or sim:
        fix = task("start")
    else:
        fix = (
            f"this is not the vehicle. There: ssh {VEHICLE}, cd thalassic, pixi run -e jetson "
            "preflight. For a simulator here: --sim"
        )
    return [Result(FAIL, "stack", text, fix)]


def check_publishers(publishers: Mapping[str, Sequence[str]], nodes: Sequence[str]) -> list[Result]:
    """Two of anything here are two stacks, or an old node that outlived its launch. The other may
    be a laptop's, which then can start this mission."""
    fix = (
        f"end every stack, then start one: {RESET}; {RESTART}. If there are still two, another "
        "computer on the network runs one: end it there, and its THALASSIC_DISCOVERY=SUBNET shell"
    )
    results = [
        Result(
            FAIL, "stack", f"{len(names)} publishers on {topic}: {', '.join(sorted(names))}", fix
        )
        for topic, names in publishers.items()
        if len(names) > 1
    ]
    twice = sorted({name for name in nodes if nodes.count(name) > 1})
    if twice and not results:
        results.append(Result(FAIL, "stack", f"more than one node called {', '.join(twice)}", fix))
    # Topics without any are their stream's failure.
    single = sum(len(names) == 1 for names in publishers.values())
    return results or [Result(OK, "stack", f"one publisher on each of {single} topics")]


def check_mission(
    values: Mapping,
    saved: Mapping,
    running: bool,
    capabilities: Sequence[str],
    required: bool = True,
    disagreements: Sequence[str] = (),
    error: str = "",
    age: float = 0.0,
) -> list[Result]:
    """`values`: what the next release runs, by launch argument; `saved`: run.env, empty without
    one; `error`: why the mission does not load as its files are now; `age` [s] of the choices."""
    subject = "mission"
    if not values.get("mission"):
        if not required:
            return [Result(OK, subject, "none, as asked")]
        text = "NONE: a release does nothing" + (
            f". The saved one does not load: {error}" if error else ""
        )
        # One that is there without a mission takes the next that is named.
        there = "mission" in values
        fix = f"{CHOOSE} competition" + ("" if there else f", then {RESTART}")
        return [Result(FAIL, subject, text, fix)]
    results = [Result(OK, subject, say("mission", values["mission"]))]
    if error:
        fix = "mend it, or sync-mission from a laptop: it is read at the release, without a restart"
        results = [Result(FAIL, subject, f"{values['mission']} does not load: {error}", fix)]
    if values.get("role") in TITLES:
        results.append(Result(OK, subject, say("role", values["role"])))
    if values.get("left_role"):
        results.append(Result(OK, subject, f"{say('left_role', values['left_role'])} on the left"))
    heading = values.get("start_heading", math.nan)
    if math.isnan(heading):
        text = "where the gate is at the release is not set: it has to search all around"
        fix = f"{CHOOSE} ahead (or tails, heads left, heads right)"
        results.append(Result(WARN, subject, text, fix))
    else:
        results.append(Result(OK, subject, f"gate {say('start_heading', heading)}"))
    if "course_map" in values:
        text = f"course map {say('course_map', values['course_map'])}"
        if values["course_map"] and is_doubtful(Path(values["course_map"])):
            fix = f"unless it is this course: {CHOOSE} map=none. A wrong one is worse than none"
            results.append(Result(WARN, subject, text, fix))
        else:
            results.append(Result(OK, subject, text))
    if values.get("pinger_frequency"):
        results.append(
            Result(OK, subject, f"pinger {say('pinger_frequency', values['pinger_frequency'])}")
        )
    if "run_time" in values:
        results.append(Result(OK, subject, say("run_time", values["run_time"])))
    if disagreements:
        fix = f"{CHOOSE} --apply sets all of them"
        results.append(Result(FAIL, subject, f"but {'; '.join(disagreements)}", fix))
    results.append(Result(OK, subject, f"with {', '.join(capabilities) or 'no actuators'}"))
    if age > OLD:
        text = f"chosen {age / 3600:.0f} h ago: is that still the role, the coin and the time?"
        fix = f"say all of it again: {CHOOSE} <mission> <role> <coin> 15:00"
        results.append(Result(WARN, subject, text, fix))
    if running:
        results.append(Result(WARN, subject, "a mission is running now", "wait for it, or kill"))
    if other := differences(saved, values):
        lines = (" ".join(line.split()) for line in other.values())
        text = f"saved is something else: {'; '.join(lines)}"
        fix = f"{CHOOSE} shows both, and with --apply takes what is saved"
        results.append(Result(WARN, subject, text, fix))
    return results


def check_kill_switch(killed: bool | None, armed: bool | None, sim: bool = False) -> list[Result]:
    if killed is None:
        fix = "sub_low hears nothing from the thruster board: ls -l /dev/maritime, and its power"
        return [Result(FAIL, "switch", "no kill_switch state", fix)]
    if killed:
        return [Result(OK, "switch", "killed")]
    if armed:
        level = WARN if sim else FAIL  # where hands may be near the propellers
        return [Result(level, "switch", "RELEASED AND ARMED: the thrusters obey", "engage it")]
    fix = "engage it: only a release after that starts a run"
    return [Result(WARN, "switch", "released, but not armed", fix)]


def check_wet(dvl_ok: bool | None, depth_ok: bool | None) -> list[Result]:
    """Only in the water."""
    fix = "hold it level, 0.3 m or more above the floor; if that does not help, " + LOGS
    results = [Result(OK, "sensors", "x/y and depth are measured")] if dvl_ok and depth_ok else []
    if not dvl_ok:
        results.append(Result(FAIL, "sensors", "x and y are not measured: no DVL bottom lock", fix))
    if not depth_ok:
        results.append(Result(FAIL, "sensors", "depth is not measured", LOGS))
    return results


def check_calibration(camera: str, info, size: tuple[int, int], fov: float) -> list[Result]:
    """`info`: its CameraInfo; `fov`: horizontal [deg], and `size`, from the vehicle description."""
    if info is None:
        return []  # its stream's failure
    if info.k[0] <= 0.0 or info.k[4] <= 0.0:
        fix = f"record a chessboard shown to it under water, then: {task('calibrate')} --help"
        text = f"{camera} is not calibrated: distances are guessed from its field of view"
        return [Result(WARN, "cameras", text, fix)]
    fix = "is the file another camera's? see its camera_info_url"
    if (info.width, info.height) != size:
        text = f"{camera} is calibrated at {info.width}x{info.height}, not {size[0]}x{size[1]}"
        return [Result(FAIL, "cameras", text, fix)]
    nominal = size[0] / 2 / math.tan(math.radians(fov) / 2)
    if not FOCAL[0] <= info.k[0] / nominal <= FOCAL[1]:
        text = f"{camera}'s calibration has a focal length of {info.k[0]:.0f} px, its lens about {nominal:.0f}"
        return [Result(FAIL, "cameras", text, fix)]
    return [Result(OK, "cameras", f"{camera} calibrated")]


def check_focus(focus: tuple[bool, int] | None) -> list[Result]:
    if focus is None:
        fix = "ls -l /dev/front_camera; is this user in the group video? (id)"
        return [Result(WARN, "cameras", "cannot read the front camera's focus", fix)]
    automatic, position = focus
    if automatic:
        fix = (
            "measure the focus in the water, set it in deploy/udev/99-logitech-front-camera.rules, "
            "and run deploy/udev/reload.sh"
        )
        return [Result(WARN, "cameras", "the front camera focuses by itself, and may hunt", fix)]
    return [Result(OK, "cameras", f"front focus fixed at {position}")]


def _leaf(name: str) -> str:
    return name.rpartition("/")[2]


def check_vision(diagnostics: Mapping, on_gpu: bool) -> list[Result]:
    """sub_vision's networks, by its own report: what runs them, not what could."""
    networks = {}
    for name, status in diagnostics.items():
        values = {pair.key: pair.value for pair in status.values}
        if _leaf(name).startswith("sub_vision") and "provider" in values:
            networks[_leaf(name).rpartition(": ")[2]] = values
    if not networks:
        return [Result(FAIL, "vision", "sub_vision reports no networks", LOGS)]
    slow = sorted(name for name, values in networks.items() if "cpu" in values["provider"].lower())
    if on_gpu and slow:
        fix = f"its log says why the GPU cannot: {LOGS}. If the GPU is missing, reboot"
        return [Result(FAIL, "vision", f"on the CPU, too slow to steer by: {', '.join(slow)}", fix)]
    providers = ", ".join(sorted({values["provider"] for values in networks.values()}))
    times = [float(values["p50_ms"]) for values in networks.values() if "p50_ms" in values]
    each = f", {median(times):.0f} ms each" if times else ""
    plural = "" if len(networks) == 1 else "s"
    return [Result(OK, "vision", f"{len(networks)} network{plural} on {providers}{each}")]


def check_weights(root: Path) -> list[Result]:
    manifest = root / "weights" / "manifest.toml"
    if not manifest.is_file():
        return [Result(FAIL, "vision", f"no {manifest}", "--root must be the workspace")]
    wrong = []
    entries = tomllib.loads(manifest.read_text())
    for name, entry in entries.items():
        path = root / "weights" / name
        if not path.is_file():
            wrong.append(f"{name} is missing")
            continue
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != entry["sha256"]:
                wrong.append(f"{name} is not the manifest's")
    if wrong:
        fix = f"{task('fetch-weights')}; without internet, pixi run deploy on a laptop"
        return [Result(FAIL, "vision", ", ".join(wrong), fix)]
    return [Result(OK, "vision", f"{len(entries)} weights match")]


def check_diagnostics(
    diagnostics: Mapping, apart: Iterable[str] = (), most: int = 8
) -> list[Result]:
    """/diagnostics_agg, by its items: a group only repeats the worst of its own, but is stale if it
    has none. `apart`: groups that this stack has no nodes for, and items checked elsewhere."""
    if not diagnostics:
        fix = f"the stack is not running, or diagnostic_aggregator died: {LOGS}"
        return [Result(FAIL, "nodes", "nothing on /diagnostics_agg", fix)]
    results, good = [], 0
    for name, status in sorted(diagnostics.items()):
        leaf = _leaf(name)
        if leaf in apart or any(other.startswith(name + "/") for other in diagnostics):
            continue
        if status.level == DiagnosticStatus.OK:
            good += 1
        elif status.level == DiagnosticStatus.WARN:
            results.append(Result(WARN, "nodes", f"{leaf}: {status.message}"))
        elif status.level == DiagnosticStatus.STALE:
            what = "silent. Its node died or hangs" if ": " in leaf else "no node reports"
            results.append(Result(FAIL, "nodes", f"{leaf}: {what}", LOGS))
        else:
            results.append(Result(FAIL, "nodes", f"{leaf}: {status.message}"))
    results.sort(key=lambda result: result.level != FAIL)
    if len(results) > most:
        left = results[most:]
        worst = FAIL if any(r.level == FAIL for r in left) else WARN
        results[most:] = [Result(worst, "nodes", f"and {len(left)} more on /diagnostics_agg")]
    return [Result(OK, "nodes", f"{good} report they are well"), *results]


def check_services(present: Iterable[str], capabilities: Iterable[str]) -> list[Result]:
    needed = {"torpedoes": "launch_torpedo", "droppers": "set_dropper", "grabber": "set_grabber"}
    present = set(present)
    services = [service for device, service in needed.items() if device in capabilities]
    missing = [service for service in services if service not in present]
    if missing:
        fix = f"sub_low serves them: {LOGS}"
        return [Result(FAIL, "nodes", f"no service {', '.join(missing)}", fix)]
    return [Result(OK, "nodes", "actuator services up")] if services else []


def check_recording(
    recorder: Mapping[str, str] | None, on: bool | None, free: float, required: bool = True
) -> list[Result]:
    """`recorder`: the values of its diagnostic, and what it `says`; `on`: its parameter `record`;
    `free` [bytes] on its disk."""
    subject = "bags"
    left = f"{free / GB:.0f} GB free"
    room = f"copy old ones to a laptop and delete them: {BAGS}, {BAGS} prune"
    if required and recorder is None:
        fix = f"{CHOOSE} record; {RESTART}"
        return [Result(FAIL, subject, f"nothing records; {left}", fix)]
    if required and not on:
        fix = f"{CHOOSE} record"
        return [Result(FAIL, subject, f"recording is off; {left}", fix)]
    rate = float((recorder or {}).get("bytes_per_second") or 0.0)
    if on and rate > 0.0:
        minutes = max(0.0, free - RESERVE * GB) / rate / 60
        lasts = f"{minutes:.0f} min" if minutes < 600 else "for hours"
        text = f"recording {rate / 1e6:.0f} MB/s, {left}: {lasts}"
        return [
            Result(OK if minutes >= SLOT else FAIL, subject, text, "" if minutes >= SLOT else room)
        ]
    if free < SLOT_GB * GB:
        return [Result(FAIL, subject, f"only {left}", room)]
    if on:
        says = (recorder or {}).get("says") or "the recorder does not say why"
        text = f"recording is on, but no bag grows: {says}; {left}"
        return [Result(FAIL, subject, text, LOGS)]
    return [Result(OK, subject, f"recording is off, as asked; {left}")]


def check_clock(
    clock: Clock | None, now: float, written: float | None, vehicle: bool
) -> list[Result]:
    """`now` and `written`, when the code was committed, deployed or built, in seconds since 1970."""
    results = []
    set_it = "end the stack, set the clock (sudo date -s '2027-08-01 09:30'), start it again"
    if written and now < written:
        text = (
            f"it is not {datetime.fromtimestamp(now):%Y-%m-%d %H:%M}: this code is newer than that"
        )
        results.append(Result(WARN, "clock", f"{text}, and bags will be misdated", set_it))
    if clock is None:
        if vehicle:
            fix = f"the DVL and the down camera take their time from it: systemctl status chrony; {SETUP}"
            results.append(Result(WARN, "clock", "chronyd does not answer", fix))
        return results
    if clock.offset > 0.5:
        text = f"{clock.offset:.0f} s off, being corrected slowly"
        fix = "end the stack, sudo chronyc makestep, start it again"
        results.append(Result(WARN, "clock", text, fix))
    if not results:
        source = "this computer's own" if clock.local else f"from {clock.source}"
        found = source if clock.synchronised else "not synchronised, and never stepped"
        # For the crew to compare: nothing here knows better.
        results.append(
            Result(OK, "clock", f"{datetime.fromtimestamp(now):%Y-%m-%d %H:%M}, {found}")
        )
    return results


def check_jetson(jetson: Jetson | None, removes_shared_memory: bool | None) -> list[Result]:
    if jetson is None:
        fix = f"run it on the vehicle: ssh {VEHICLE}"
        return [Result(WARN, "Jetson", "this is not it: its heat and power were not checked", fix)]
    results = []
    if not jetson.gpu:
        results.append(Result(FAIL, "Jetson", "the GPU did not start with it", "reboot"))
    if jetson.mode is None or not jetson.mode.startswith("MAXN"):
        fix = "sudo systemctl restart thalassic-power-mode; if it is missing, " + SETUP
        results.append(
            Result(WARN, "Jetson", f"power mode {jetson.mode or 'unknown'}, not MAXN", fix)
        )
    if jetson.throttled:
        text = f"held back for the heat: {', '.join(jetson.throttled)}"
        results.append(Result(FAIL, "Jetson", text, "let it cool, or put it in the water"))
    if jetson.temperatures:
        zone, hottest = max(jetson.temperatures.items(), key=lambda item: item[1])
        level = FAIL if hottest >= TOO_HOT else WARN if hottest >= HOT else OK
        fix = "" if level == OK else "it slows down at 99: let it cool, or put it in the water"
        text = f"{hottest:.0f} C" + ("" if level == OK else f" in {zone}")
        results.append(Result(level, "Jetson", text, fix))
    if jetson.current_events:
        text = (
            f"slowed itself {jetson.current_events} times since the boot for current or low voltage"
        )
        results.append(Result(WARN, "Jetson", text, "charge or change the battery"))
    if jetson.fan is not None and jetson.fan < 0.9:
        fix = "sudo systemctl restart thalassic-fan; if it is missing, " + SETUP
        results.append(Result(WARN, "Jetson", f"the fan is at {jetson.fan:.0%}", fix))
    if removes_shared_memory:
        text = "the stack loses its shared memory when the last SSH session ends"
        results.append(Result(FAIL, "Jetson", text, SETUP))
    if jetson.gpu and not any(result.level == FAIL for result in results):
        results.insert(0, Result(OK, "Jetson", f"GPU up, {jetson.mode or 'mode unknown'}"))
    return results


def check_adapters(ft232: int) -> list[Result]:
    if ft232 < 2:
        return []
    fix = (
        "unplug the others, or put the cable's serial number in deploy/udev/99-naviguider-imu.rules"
    )
    text = f"{ft232} FT232 adapters are plugged in: /dev/naviguider_imu may be another one's"
    return [Result(WARN, "sensors", text, fix)]


def check_launch(launches: Sequence[Launch]) -> list[Result]:
    """On the vehicle."""
    pids = ", ".join(str(launch.pid) for launch in launches)
    if len(launches) > 1:
        fix = f"{RESET}; {RESTART}"
        return [Result(FAIL, "stack", f"{len(launches)} launches: processes {pids}", fix)]
    if any(launch.over_ssh for launch in launches):
        text = "it dies with the SSH session it was started from, 15 min after the tether is pulled"
        fix = f"end it, then: {task('start')}"
        return [Result(FAIL, "stack", text, fix)]
    return []


def match_profile(live: Mapping, files: Mapping[str, Mapping]) -> tuple[str, list[str]] | None:
    """The gains file nearest to what sub_control has, and the parameters in which that differs from
    it and the vehicle's own, which it is loaded after."""

    def close(a, b) -> bool:
        if isinstance(a, Sequence) and isinstance(b, Sequence) and not isinstance(a, str):
            return len(a) == len(b) and all(map(close, a, b))
        numbers = isinstance(a, int | float) and isinstance(b, int | float)
        return same(float(a), float(b)) if numbers else a == b

    off = {
        name: sorted(
            key
            for key, value in {**files.get(VEHICLES, {}), **profile}.items()
            if key in live and not close(live[key], value)
        )
        for name, profile in files.items()
        if name != VEHICLES
    }
    return min(off.items(), key=lambda item: len(item[1])) if live and off else None


def check_gains(live: Mapping, files: Mapping[str, Mapping], sim: bool) -> list[Result]:
    """`files`: what is in each of sub_control's, by its name in config/control."""
    match = match_profile(live, files)
    if match is None:
        return [Result(FAIL, "control", "sub_control does not tell its gains", LOGS)]
    name, changed = match
    results = [Result(OK, "control", name)]
    if "sim" not in name:
        if strays := sorted(files[name].keys() & files.get(VEHICLES, {}).keys()):
            # A dead thruster would be well again with the next profile.
            text = f"control/{name} has {_some(strays)}, which another profile would not"
            fix = f"move that into config/control/{VEHICLES}"
            results.append(Result(WARN, "control", text, fix))
    elif not sim:
        fix = f"take GAINS out of {RUN_ENV}: {RESTART}"
        results = [Result(FAIL, "control", f"the simulator's gains, {name}", fix)]
    for file in (VEHICLES, name):
        there = [key for key in changed if (key in files[name]) == (file == name)]
        if there:
            text = f"differs from control/{file} in {_some(there, 4)}"
            fix = f"write that into config/control/{file}, or lose it at the next start"
            results.append(Result(WARN, "control", text, fix))
    return results


def _some(names: Sequence[str], most: int = 3) -> str:
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more


def check_code(
    version: str | None,
    edited: Sequence[str],
    unbuilt: Sequence[str],
    unfinished: bool = False,
    sim: bool = False,
) -> list[Result]:
    results = [Result(OK, "code", version or "of unknown version")]
    if unfinished:
        fix = f"deploy again, or go back: {task('rollback')}"
        results = [Result(FAIL, "code", "a deploy was cut off: half of it is another version", fix)]
    if unbuilt:
        # On a laptop that may be somebody's work in progress.
        text = f"not built since it was changed: {_some(unbuilt)}"
        fix = f"{task('build')}, then {RESTART}"
        results.append(Result(WARN if sim else FAIL, "code", text, fix))
    if edited:
        text = f"changed here since the deploy: {_some(edited)}"
        results.append(Result(WARN, "code", text, "copy it to a laptop and commit it"))
    return results


def check_running(replaced: Sequence[str], newer: Sequence[str]) -> list[Result]:
    """Whether the stack runs the code that is there: what was `replaced` under it by a build, and
    what is `newer` than its start."""
    results = []
    if replaced:
        text = f"the stack still runs what it was before the last build: {_some(replaced)}"
        results.append(Result(FAIL, "code", text, RESTART))
    if newer:
        text = f"changed since the stack was started: {_some(newer)}"
        results.append(Result(WARN, "code", text, RESTART))
    return results


def render(results: Sequence[Result]) -> list[str]:
    """What is good in a line per subject, then what is not, the worst last: nearest to the
    prompt."""
    lines = []
    for subject in dict.fromkeys(result.subject for result in results):
        good = [r.text for r in results if r.subject == subject and r.level == OK]
        if good:
            lines.append(f"{OK:<6}{subject:<9}{', '.join(good)}")
    for level in (WARN, FAIL):
        for result in results:
            if result.level == level:
                lines.append(f"{level:<6}{result.subject:<9}{result.text}")
                if result.fix:
                    lines.append(f"{'':<15}-> {result.fix}")
    return lines
