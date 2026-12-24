"""A ROS domain of one's own, for a test or a simulation that may run beside others: on one domain
two stacks hear each other, and neither says so."""

import contextlib
import random
import re
import socket
from collections.abc import Iterator
from pathlib import Path

# Their ports are above those that Linux hands out to anybody, and their numbers above those that
# people choose: a stack that somebody starts later would spoil what goes on there.
DOMAINS = range(215, 233)
SHM = Path("/dev/shm")


class NoDomain(RuntimeError):
    """All of them are taken."""


def _in_use(first: int) -> bool:
    """By a node on this computer. `first`: the domain's first port, of 250."""
    # The multicast port, which nodes limited to this computer do without, and each participant's:
    # the first may be gone
    for port in (first, *range(first + 10, first + 80, 2)):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.bind(("0.0.0.0", port))
            except OSError:
                return True
    return False


def _sweep(first: int) -> None:
    """Deletes what killed nodes have left of the domain in Fast DDS's shared memory. With a port
    whose maker died while making it, every node that comes to it later waits for ever."""
    for path in SHM.glob("*fastrtps_port*"):
        port = re.fullmatch(r"(?:sem\.)?fastrtps_port(\d+)(?:_el|_mutex)?", path.name)
        if port and first <= int(port[1]) < first + 250:
            with contextlib.suppress(OSError):  # another user's
                path.unlink()


@contextlib.contextmanager
def own_domain() -> Iterator[int]:
    """One that nobody on this computer is on. It is kept until the end of this, or of the process:
    who else asks here gets another, also while no node can be seen on this one yet."""
    for domain in random.sample(DOMAINS, len(DOMAINS)):
        first = 7400 + 250 * domain
        with socket.socket(socket.AF_UNIX) as kept:
            try:
                kept.bind(f"\0thalassic_domain_{domain}")
            except OSError:
                continue
            if _in_use(first):
                continue
            _sweep(first)
            try:
                yield domain
            finally:
                if not _in_use(first):
                    _sweep(first)
            return
    raise NoDomain("no ROS domain is free")
