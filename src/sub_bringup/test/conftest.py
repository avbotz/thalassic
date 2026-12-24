"""Fixtures for the tests here."""

import contextlib
import re
import socket
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from sub_description import domain


@contextlib.contextmanager
def alone(patch: pytest.MonkeyPatch) -> Iterator[int]:
    """This process, and those that it starts, on a ROS domain that no other stack or test is on:
    none is heard or changed."""
    with domain.own_domain() as number:
        patch.setenv("ROS_DOMAIN_ID", str(number))
        # Also where somebody has opened this shell to the vehicle's network
        patch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        yield number


@pytest.fixture
def own_domain(monkeypatch) -> Iterator[str]:
    with alone(monkeypatch) as number:
        yield str(number)


class Simulation:
    """The whole stack in the headless simulator, by what it logs."""

    def __init__(self, log: Path):
        self.log = log

    def said(self) -> str:
        return self.log.read_text(errors="replace")

    def wait_for(self, words: str, timeout: float) -> None:
        """Until it has logged these, a regular expression."""
        end = time.monotonic() + timeout
        while not re.search(words, self.said(), re.MULTILINE):
            assert time.monotonic() < end, f"no {words!r} in {timeout:g} s:\n{self.said()[-6000:]}"
            time.sleep(0.2)


@pytest.fixture(scope="module")
def simulation(request, tmp_path_factory) -> Iterator[Simulation]:
    """Launched with the arguments that the module has in LAUNCH. Nothing of it outlives the tests,
    however they end: no process, nor what launch leaves in the temporary folder."""
    from sub_sim import score

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    arguments = {"headless": "true", "seed": "3", "groot_port": "0", "foxglove_port": port}
    arguments |= request.module.LAUNCH
    command = ["ros2", "launch", "sub_bringup", "sim_launch.py"]
    command += [f"{name}:={value}" for name, value in arguments.items()]
    folder = tmp_path_factory.mktemp("simulation")
    with (
        pytest.MonkeyPatch.context() as patch,
        alone(patch) as number,
        score.launched(command, folder, number) as (_, log),
    ):
        yield Simulation(log)
