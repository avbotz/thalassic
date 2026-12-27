import subprocess
import sys

import pytest
import rclpy

from sub_description import domain
from sub_description.domain import own_domain

KEEPER = """
import time
from sub_description import domain
domain.DOMAINS = range(40, 41)
with domain.own_domain() as number:
    print(number, flush=True)
    time.sleep(60)
"""


def test_everybody_gets_another_domain(monkeypatch):
    monkeypatch.setattr(domain, "DOMAINS", range(20, 22))
    with own_domain() as one, own_domain() as other:
        assert {one, other} == {20, 21}
        with pytest.raises(RuntimeError), own_domain():
            pass
    with own_domain() as again:
        assert again in domain.DOMAINS


def test_a_domain_is_kept_from_other_processes_until_its_own_ends(monkeypatch):
    monkeypatch.setattr(domain, "DOMAINS", range(40, 41))
    with subprocess.Popen([sys.executable, "-c", KEEPER], stdout=subprocess.PIPE) as keeper:
        try:
            assert keeper.stdout.readline() == b"40\n"
            with pytest.raises(RuntimeError), own_domain():
                pass
        finally:
            keeper.kill()
    with own_domain() as free:
        assert free == 40


def test_a_domain_with_nodes_that_somebody_left_behind_is_nobodys(monkeypatch):
    monkeypatch.setattr(domain, "DOMAINS", range(50, 52))
    rclpy.init(domain_id=50)
    left = rclpy.create_node("left_behind")
    try:
        for _ in range(8):
            with own_domain() as number:
                assert number == 51
    finally:
        left.destroy_node()
        rclpy.shutdown()


def test_no_port_is_one_that_the_system_hands_out():
    """Else any program may have it, and a stack's node goes without."""
    for number in domain.DOMAINS:
        first = 7400 + 250 * number
        last = first + 11 + 2 * 31  # of 32 participants: nodes limited to this computer see no more
        assert first > 60999 and last <= 65535  # 32768 to 60999 are Linux's to hand out
