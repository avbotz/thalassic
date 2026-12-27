from collections.abc import Iterator

import pytest

from sub_description import domain


@pytest.fixture
def own_domain(monkeypatch) -> Iterator[int]:
    """No other stack or test is heard or changed."""
    with domain.own_domain() as number:
        monkeypatch.setenv("ROS_DOMAIN_ID", str(number))
        # Also where somebody has opened this shell to the vehicle's network
        monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        yield number
