"""Which networks look at which pictures, and at which parts of them, on a computer that is fast
enough for some of them and on one that is not."""

from types import SimpleNamespace

import numpy as np
import pytest
from pool import GAME, Camera, pixels

from sub_vision.detector import Class
from sub_vision.models import CAMERAS, Spec
from sub_vision.schedule import EXTRA, Schedule

FAST, SLOW = 0.011, 0.5  # [s] a look takes on the Orin and on a CPU
PERIOD = {"front": 1 / 24, "down": 1 / 5}  # [s] between a camera's pictures
VIEWS = {name: Camera(name).view(np.array([0.0, 0.0, -1.0, 0.0])) for name in CAMERAS}
FAR = np.array([10.0, 1.0, -0.5])


def networks(cost: float) -> list[SimpleNamespace]:
    entries = (
        ("gate", ("front",), ["gate"], {"gate": 7.0}, 1.0),
        ("art", CAMERAS, ["compass", "fire", "opening"], {"gate": 2.2, "octagon": 2.2}, 2.0),
        ("poles", ("front",), ["red_pole"], {"slalom_*": 3.6}, 1.0),
        ("bins", ("down",), ["fire"], {}, 1.0),
        ("path", CAMERAS, ["path"], {}, 1.0),
    )  # fmt: skip
    return [
        SimpleNamespace(
            name=name,
            cost=cost,
            input_size=(640, 640),
            spec=Spec(name, cameras, tuple(Class(x, x, 0.5) for x in labels), False, spans, zoom),
        )
        for name, cameras, labels, spans, zoom in entries
    ]


class Worker:
    """The thread that looks: a picture that comes while it is busy waits, and only the newest."""

    def __init__(self, cost=FAST, focus=(), known=None):
        self.schedule, self.known = Schedule(networks(cost), GAME), known or {}
        self.unknown = self.schedule.focus_on(focus)
        self.looks = {camera: [] for camera in CAMERAS}  # at each picture that was looked at
        self.busy = 0.0  # [s]

    def work(self, seconds: float) -> None:
        now, last, due = 0.0, None, dict.fromkeys(CAMERAS, 0.0)
        while now < seconds:
            ready = [c for c in sorted(CAMERAS, key=lambda c: c == last) if due[c] <= now]
            if not ready:
                self.schedule.idle(min(due.values()) - now)
                now = min(due.values())
                continue
            camera = last = ready[0]
            due[camera] = (np.floor(now / PERIOD[camera]) + 1) * PERIOD[camera]
            looks = self.schedule.plan(VIEWS[camera], self.known)
            took = sum(look.network.cost for look in looks)
            now, self.busy = now + took, self.busy + took
            if looks:
                self.looks[camera].append(looks)

    def whole(self, camera: str) -> list[str]:
        """The networks that looked at whole pictures."""
        return [x.network.name for looks in self.looks[camera] for x in looks if not x.region]

    def closer(self) -> list:
        return [look for looks in self.looks["front"] for look in looks if look.region]


NEEDS_NONE = (1.0, 0.0, -1.0), (10.0, 12.0, -1.0), (-10.0, 0.0, -1.0), (25.0, 0.0, -1.0)


def sure(place) -> tuple[np.ndarray, np.ndarray]:
    return np.array(place), np.eye(3) * 0.05**2


@pytest.mark.parametrize("cost", [FAST, 0.024, SLOW])
def test_what_is_needed_looks_at_every_picture_and_the_rest_in_what_time_is_left(cost):
    worker = Worker(cost, ["gate"], {"gate": sure(FAR)})
    worker.work(20.0)
    pictures = len(worker.looks["front"])
    names = worker.whole("front")
    assert pictures >= 20.0 / max(PERIOD["front"], 3.0 * cost) - 2
    assert names.count("gate") == names.count("art") == pictures
    # Closer looks go on however slow it is, and none of the others is forgotten
    extras = len(names) + len(worker.closer()) - 2 * pictures
    assert len(worker.closer()) >= extras // 2 > 0
    if cost == SLOW:
        assert extras / (2 * pictures) == pytest.approx(EXTRA, abs=0.06)
    else:
        assert {"poles", "path"} <= set(names)
    if cost == FAST:
        assert worker.busy < 0.85 * 20.0  # it is not to use up all that is left


@pytest.mark.parametrize("cost", [FAST, SLOW])
def test_without_a_focus_all_take_turns(cost):
    worker = Worker(cost)
    worker.work(30.0)
    turns = [worker.whole("front").count(name) for name in ("gate", "art", "poles", "path")]
    assert min(turns) > 0 and max(turns) - min(turns) <= 1
    assert set(worker.whole("down")) == {"art", "bins", "path"}


def test_the_time_of_a_long_pause_is_not_saved_up():
    """A camera that was silent for a minute does not come back to pictures that take seconds."""
    worker = Worker(focus=["slalom_1"], known={"slalom_1": sure(FAR)})
    worker.schedule.idle(60.0)
    looks = [len(worker.schedule.plan(VIEWS["front"], worker.known)) for _ in range(10)]
    assert max(looks) <= 3 and sum(looks) <= 10 + 2 + EXTRA * 10


@pytest.mark.parametrize("place", [(10.0, 1.0, -0.5), (7.0, -3.0, -1.4), (14.0, 5.0, 0.3)])
def test_a_closer_look_shows_the_prop_and_as_much_around_it_as_its_network_wants(place):
    worker = Worker(focus=["octagon"], known={"octagon": sure(place)})
    worker.work(3.0)
    assert {(x.network.name, x.target) for x in worker.closer()} == {("art", "octagon")}
    region, view = worker.closer()[0].region, VIEWS["front"]
    # 2.2 m around it, or as far as the picture goes
    ends, _ = pixels(place + np.array([(0, 1.1, 1.1), (0, -1.1, -1.1)]), view)
    low, high = np.clip(ends, 0, view.size)
    assert region.x <= low[0] + 1 and region.x + region.width >= high[0] - 1
    assert region.y <= low[1] + 1 and region.y + region.height >= high[1] - 1
    assert 0 <= region.x <= view.size[0] - region.width
    assert 0 <= region.y <= view.size[1] - region.height
    assert region.width < view.size[0] / 2  # or it would show little more than the whole


def test_what_is_near_or_out_of_view_needs_no_closer_look():
    for place in NEEDS_NONE:
        worker = Worker(focus=["octagon"], known={"octagon": sure(place)})
        worker.work(1.0)
        assert not worker.closer(), place


@pytest.mark.parametrize("known", [None, (np.array([9.0, 0.0, -1.2]), np.eye(3) * 2.5**2)])
def test_what_nobody_knows_well_enough_is_searched_for_along_the_horizon(known):
    worker = Worker(focus=["slalom_2"], known={"slalom_2": known} if known else {})
    worker.work(6.0)
    parts = sorted({(x.region.x, x.region.x + x.region.width) for x in worker.closer()})
    assert parts[0][0] == 0 and parts[-1][1] == VIEWS["front"].size[0]
    middles = [sum(part) / 2 for part in parts]
    assert max(np.diff(middles)) <= 320  # what is small is whole in one of them
    horizon, _ = pixels(np.array([1000.0, 0.0, -1.0]), VIEWS["front"])
    assert all(abs(x.region.y + x.region.height / 2 - horizon[0, 1]) < 3 for x in worker.closer())


def test_a_part_is_looked_for_on_its_whole_and_what_no_prop_is_called_is_said():
    worker = Worker(focus=["image_SURVEY_1", "pinger", "gaet"], known={"octagon": sure(FAR)})
    assert worker.unknown == ["pinger", "gaet"]
    worker.work(3.0)
    assert {look.target for look in worker.closer()} == {"octagon"}
    with pytest.raises(ValueError, match="no prop is called 'gaet'"):
        Schedule(
            [
                SimpleNamespace(
                    name="a",
                    spec=Spec("a", ("front",), (Class("x", "gate", 0.5),), False, {"gaet": 1.0}),
                )
            ],
            GAME,
        )
