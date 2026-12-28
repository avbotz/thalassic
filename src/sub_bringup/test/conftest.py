from collections.abc import Iterator

import pytest

from sub_common import domain


@pytest.fixture
def own_domain(monkeypatch) -> Iterator[int]:
    with domain.own_domain() as number:
        monkeypatch.setenv("ROS_DOMAIN_ID", str(number))
        monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        yield number
