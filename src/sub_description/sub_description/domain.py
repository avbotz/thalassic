"""A ROS domain of one's own, for a test or a simulation that may run beside others: on one domain
two stacks hear each other, and neither says so."""

import random
import socket
from contextlib import AbstractContextManager

from domain_coordinator import domain_id

# Their ports are above those that Linux hands out to anybody, and their numbers above those that
# people choose: a stack that somebody starts later would spoil what goes on there.
DOMAINS = range(215, 233)


def own_domain() -> AbstractContextManager[int]:
    """One that nobody else who asks on this computer has, and that no nodes are on: a test that was
    killed may have left some. It is kept until the end of the context, or of the process."""
    free = [number for number in DOMAINS if not _has_nodes(number)]
    if not free:
        raise RuntimeError("there are nodes on every ROS domain for tests")
    return domain_id(selector=lambda: random.choice(free))


def _has_nodes(number: int) -> bool:
    """Whether one of the 32 participants that DDS looks for on this computer has its port."""
    first = 7400 + 250 * number + 10
    for port in range(first, first + 2 * 32, 2):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.bind(("", port))
            except OSError:
                return True
    return False
