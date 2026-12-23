from types import SimpleNamespace

import numpy as np
import pytest

from sub_description.game import load_game
from sub_vision.detection import LABELS, View
from sub_vision.detector import Class
from sub_vision.models import CAMERAS, Spec
from sub_vision.schedule import EXTRA, Schedule, shown_by

GAME = load_game()
FAST, SLOW = 0.011, 0.5  # [s] an inference takes on the Orin and on a CPU
KNOWN = {"gate": (np.array([10.0, 0.0, -0.2]), np.eye(3) * 0.01)}
PERIOD = {"front": 1 / 24, "down": 1 / 5}
MATRIX = np.array([[1361.0, 0.0, 960.0], [0.0, 1361.0, 540.0], [0.0, 0.0, 1.0]])
AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
DOWN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def view(camera: str) -> View:
    size, rotation = ((1920, 1080), AHEAD) if camera == "front" else ((1280, 1024), DOWN)
    return View(camera, 0.0, rotation, np.array([0.0, 0.0, -1.0]), MATRIX, np.zeros(5), size)


def network(name, cameras, labels, cost=FAST, **more):
    classes = tuple(Class(label, label, 0.5) for label in labels)
    spec = Spec(f"{name}.onnx", cameras, classes, **more)
    return SimpleNamespace(name=name, spec=spec, cost=cost, input_size=(640, 640))


def networks(cost=FAST):
    return [
        network("gate", ("front",), ["gate"], cost, spans={"gate": 7.0}),
        network(
            "art",
            ("front", "down"),
            ["compass", "fire", "opening"],
            cost,
            spans={"gate": 2.2, "torpedo_board": 1.6, "octagon": 2.2, "image_*": 1.5},
            zoom=2.0,
        ),
        network("poles", ("front",), ["red_pole"], cost, spans={"slalom_*": 3.6}),
        network("bins", ("down",), ["fire"], cost),
        network("path", ("front", "down"), ["path"], cost),
    ]


def names(looks) -> list[str]:
    return [f"{x.network.name}{'@' + x.target if x.region else ''}" for x in looks]


def drive(schedule: Schedule, seconds: float, known=None):
    """The worker's time over ``seconds`` of both cameras: when a frame comes while it is busy, only the
    newest is kept. Returns the looks at each camera's processed frames, and the share of time busy."""
    now, busy, last = 0.0, 0.0, None
    due = dict.fromkeys(CAMERAS, 0.0)
    seen = {camera: [] for camera in CAMERAS}
    while now < seconds:
        ready = [c for c in sorted(CAMERAS, key=lambda c: c == last) if due[c] <= now]
        if not ready:
            until = min(due.values())
            schedule.idle(until - now)
            now = until
            continue
        camera = last = ready[0]
        due[camera] = (np.floor(now / PERIOD[camera]) + 1) * PERIOD[camera]
        looks = schedule.plan(view(camera), known or {})
        took = sum(look.network.cost for look in looks)
        now, busy = now + took, busy + took
        if looks:
            seen[camera].append(names(looks))
    return seen, busy / now


def test_every_prop_is_shown_by_labels_that_exist():
    shown = shown_by(GAME)
    assert set(shown) == set(CAMERAS)
    assert all(labels and labels <= set(LABELS) for by in shown.values() for labels in by.values())
    assert set(GAME.prop_names()) == set(shown["front"]) | set(shown["down"])
    assert "blood" in shown["down"]["bin_SURVEY_1"]  # to fit the pipeline to all four
    assert "blood" not in shown["down"]["object_SURVEY_1"]


def test_what_is_needed_looks_at_every_frame():
    schedule = Schedule(networks(), GAME)
    assert schedule.focus_on(["bin_*"]) == []
    seen, _ = drive(schedule, 4.0)
    assert len(seen["down"]) >= 19 and all(f[:2] == ["art", "bins"] for f in seen["down"])
    # The others still get their turns, in both cameras
    assert any("path" in f for f in seen["down"])
    assert {f for frame in seen["front"] for f in frame} >= {"gate", "poles", "path", "art"}


@pytest.mark.parametrize("cost", [0.024, SLOW])  # the Orin with all that is around a network
def test_a_computer_without_time_to_spare_still_looks_closer(cost):
    """What is needed looks at every frame that there is time for, and the rest gets a fifth."""
    schedule = Schedule(networks(cost), GAME)
    schedule.focus_on(["gate"])
    seen, busy = drive(schedule, 20.0, KNOWN)
    looks = [look for frame in seen["front"] for look in frame]
    assert busy > 0.99 and not seen["down"]
    assert all(frame[:2] == ["gate", "art"] for frame in seen["front"])
    extras = len(looks) - 2 * len(seen["front"])
    assert extras / len(looks) == pytest.approx(0.2, abs=0.03)
    assert sum("@gate" in look for look in looks) >= extras // 2


def test_two_cameras_that_are_needed_share_a_slow_computer():
    schedule = Schedule(networks(SLOW), GAME)
    schedule.focus_on(["path_1"])
    seen, _ = drive(schedule, 20.0)
    assert abs(len(seen["front"]) - len(seen["down"])) <= 1
    assert all(f[0] == "path" for f in seen["front"] + seen["down"])


@pytest.mark.parametrize("cost", [FAST, SLOW])
def test_without_a_focus_all_take_turns(cost):
    schedule = Schedule(networks(cost), GAME)
    seen, busy = drive(schedule, 30.0)
    turns = [f for frame in seen["front"] for f in frame if "@" not in f]
    counts = [turns.count(name) for name in ("gate", "art", "poles", "path")]
    assert min(counts) > 0 and max(counts) - min(counts) <= 1
    assert {f for frame in seen["down"] for f in frame} == {"art", "bins", "path"}
    assert busy < 0.75 or cost == SLOW


def test_the_time_left_over_is_not_used_up():
    schedule = Schedule(networks(), GAME)
    schedule.focus_on(["gate"])
    _, busy = drive(schedule, 10.0)
    needed = 2 * FAST * 24
    assert needed < busy < (1 + (1 + EXTRA) * needed) / 2 + 0.02


def test_the_time_of_a_long_pause_is_not_saved_up():
    """A camera that was silent for a minute does not come back to frames that take seconds."""
    schedule = Schedule(networks(), GAME)
    schedule.focus_on(["slalom_1", "slalom_2"])
    schedule.idle(60.0)
    known = {"slalom_1": (np.array([8.0, 0.0, -1.2]), np.eye(3) * 0.01)}
    frames = [names(schedule.plan(view("front"), known)) for _ in range(10)]
    assert len(frames[0]) == 3
    assert sum(map(len, frames)) <= 10 + 2 + EXTRA * 10  # those needed, those saved, and the share


def test_a_frame_gets_one_closer_look_at_most():
    """At what is known or for what is not, though there is time for both."""
    poles = network("poles", ("front",), ["red_pole"], FAST, spans={"slalom_*": 3.6})
    schedule = Schedule([poles, network("heavy", ("front",), ["gate"], SLOW)], GAME)
    schedule.focus_on(["slalom_1", "slalom_2"])
    known = {"slalom_1": (np.array([8.0, 0.0, -1.2]), np.eye(3) * 0.01)}
    for _ in range(6):
        schedule.idle(60.0)
        frame = names(schedule.plan(view("front"), known))
        assert frame[0] == "poles" and "heavy" in frame
        assert sum("@" in look for look in frame) == 1


def test_a_known_distant_prop_gets_a_closer_look_by_each_network_that_finds_it():
    schedule = Schedule(networks(), GAME)
    schedule.focus_on(["gate"])
    seen, _ = drive(schedule, 4.0, KNOWN)
    closer = [f for frame in seen["front"] for f in frame if "@" in f]
    assert set(closer) == {"gate@gate", "art@gate"}
    assert abs(closer.count("gate@gate") - closer.count("art@gate")) <= 1
    assert all(sum("@" in f for f in frame) <= 1 for frame in seen["front"])


def test_an_unknown_prop_is_searched_for_along_the_horizon():
    schedule = Schedule(networks(), GAME)
    schedule.focus_on(["slalom_1", "slalom_2"])
    known = {"slalom_1": (np.array([8.0, 0.0, -1.2]), np.eye(3) * 0.01)}
    seen, _ = drive(schedule, 6.0, known)
    closer = [f for frame in seen["front"] for f in frame if "@" in f]
    parts = {f for f in closer if "part" in f}
    assert parts == {f"poles@part {i}" for i in range(5)}
    # What is known keeps half of them
    assert abs(closer.count("poles@slalom_1") - len(closer) / 2) <= 1


@pytest.mark.parametrize(
    "part, whole", [("opening_SURVEY_large", "torpedo_board"), ("image_SURVEY_1", "octagon")]
)
def test_a_part_is_looked_for_on_its_whole(part, whole):
    schedule = Schedule(networks(), GAME)
    schedule.focus_on([part])
    assert whole in schedule.wanted("front")
    seen, _ = drive(schedule, 4.0, {whole: (np.array([8.0, 0.0, -1.2]), np.eye(3) * 0.01)})
    closer = {f for frame in seen["front"] for f in frame if "@" in f}
    assert closer == {f"art@{whole}"}  # that the part has no place yet is no reason to search


def test_a_focus_on_nothing_known_is_none():
    schedule = Schedule(networks(), GAME)
    assert schedule.focus_on(["gate", "buoy", "pinger"]) == ["buoy", "pinger"]
    assert [n.name for n in schedule.needed("front")] == ["gate", "art"]
    assert schedule.focus_on(["gaet"]) == ["gaet"]
    assert schedule.needed("front") == [] and set(schedule.wanted("down")) == set(
        shown_by(GAME)["down"]
    )


def test_a_span_for_a_prop_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match=r"a\.onnx: no prop is called 'gaet'"):
        Schedule([network("a", ("front",), ["gate"], spans={"gaet": 1.0})], GAME)


def test_no_networks_at_all():
    schedule = Schedule([], GAME)
    schedule.idle(1.0)
    assert schedule.plan(view("front"), {}) == []
