"""A ROS domain of one's own, for a test or a simulation that runs beside others."""

import random
import socket
from contextlib import AbstractContextManager

from domain_coordinator import domain_id

# Above the numbers that people choose, and with ports above those that Linux hands out.
DOMAINS = range(215, 233)


def own_domain() -> AbstractContextManager[int]:
    free = [number for number in DOMAINS if not _has_nodes(number)]
    if not free:
        raise RuntimeError("there are nodes on every ROS domain for tests")
    return domain_id(selector=lambda: random.choice(free))


def _has_nodes(number: int) -> bool:
    """Whether one of the 32 participants that DDS looks for on a computer has its port."""
    first = 7400 + 250 * number + 10
    for port in range(first, first + 2 * 32, 2):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.bind(("", port))
            except OSError:
                return True
    return False
