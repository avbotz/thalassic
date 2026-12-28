import contextlib
import ctypes
import os
import shutil
import signal
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

MARK = "SUB_SIM_SCORE_RUN"
LIBC = ctypes.CDLL(None)


def _interrupted_with_us() -> None:
    """SIGINT when we die, however we do, so that launch still stops its nodes."""
    # A script's background job ignores SIGINT, which this would inherit
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    pr_set_pdeathsig = 1
    LIBC.prctl(pr_set_pdeathsig, signal.SIGINT)


def _marked(mark: str) -> list[int]:
    """By environment, as some have a session of their own."""
    pids = []
    for environ in Path("/proc").glob("[0-9]*/environ"):
        with contextlib.suppress(OSError):
            if f"{MARK}={mark}".encode() in environ.read_bytes():
                pids.append(int(environ.parent.name))
    return pids


def _stop(process: subprocess.Popen, mark: str) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=20.0)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        deadline = time.monotonic() + 5.0
        for pid in _marked(mark):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, sig)
        while _marked(mark) and time.monotonic() < deadline:
            time.sleep(0.1)
            process.poll()
    process.wait()


@contextlib.contextmanager
def launched(
    command: list[str], folder: Path, domain: int
) -> Iterator[tuple[subprocess.Popen, Path]]:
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
            preexec_fn=_interrupted_with_us,
        )
        try:
            yield process, log
        finally:
            _stop(process, mark)
            shutil.rmtree(scratch, ignore_errors=True)
