import socket
import subprocess
import sys

import pytest

from sub_description import domain
from sub_description.domain import NoDomain, own_domain

KEEPER = """
import time
from sub_description import domain
domain.DOMAINS = range(40, 41)
with domain.own_domain() as number:
    print(number, flush=True)
    time.sleep(60)
"""


def test_everybody_gets_another_domain(monkeypatch):
    monkeypatch.setattr(domain, "DOMAINS", range(20, 23))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as node:
        node.bind(("0.0.0.0", 7400 + 250 * 21 + 14))  # a stack's third, whose first two are gone
        with own_domain() as one, own_domain() as other:
            assert {one, other} == {20, 22}
            with pytest.raises(NoDomain), own_domain():
                pass
    with own_domain() as again:
        assert again in domain.DOMAINS


def test_a_domain_is_kept_from_other_processes_until_its_own_ends(monkeypatch):
    monkeypatch.setattr(domain, "DOMAINS", range(40, 41))
    with subprocess.Popen([sys.executable, "-c", KEEPER], stdout=subprocess.PIPE) as keeper:
        try:
            assert keeper.stdout.readline() == b"40\n"
            with pytest.raises(NoDomain), own_domain():
                pass
        finally:
            keeper.kill()
    with own_domain() as free:
        assert free == 40


def test_what_killed_nodes_left_of_it_is_gone(monkeypatch, tmp_path):
    """Its ports only: the others may be somebody's."""
    monkeypatch.setattr(domain, "SHM", tmp_path)
    monkeypatch.setattr(domain, "DOMAINS", range(40, 41))
    ours = ("fastrtps_port17411", "fastrtps_port17411_el", "sem.fastrtps_port17649_mutex")
    others = ("fastrtps_port17650", "fastrtps_port17399_el", "fastrtps_port7411", "fastrtps_1741a")

    def leave(names):
        for name in names:
            (tmp_path / name).touch()

    leave((*ours, *others))
    with own_domain():
        assert {path.name for path in tmp_path.iterdir()} == set(others)
        leave(ours)
    assert {path.name for path in tmp_path.iterdir()} == set(others)


def test_no_port_is_one_that_the_system_hands_out():
    """Else any program may have it, and a stack's node goes without."""
    for number in domain.DOMAINS:
        first = 7400 + 250 * number
        last = first + 11 + 2 * 31  # of 32 participants: nodes limited to this computer see no more
        assert first > 60999 and last <= 65535  # 32768 to 60999 are Linux's to hand out
