"""Fixtures for the tests here."""

import random
import socket

import pytest


def _taken(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return True
    return False


@pytest.fixture
def own_domain(monkeypatch) -> str:
    """A ROS domain that no other stack or test on this computer is on: none is heard or changed."""
    # From 102 on, their ports are among those that the system hands out.
    for domain in random.sample(range(60, 102), 42):
        base = 7400 + 250 * domain
        # The multicast port, which nodes limited to localhost do without, and each participant's
        if not any(_taken(base + offset) for offset in (0, *range(10, 80, 2))):
            monkeypatch.setenv("ROS_DOMAIN_ID", str(domain))
            return str(domain)
    pytest.fail("no ROS domain is free")
