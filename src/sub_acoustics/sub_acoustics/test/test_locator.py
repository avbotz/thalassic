import numpy as np
import pytest

from sub_acoustics.locator import (
    DECIDED,
    MIN_PINGS,
    PLACE_SIGMA,
    Bearing,
    Locator,
    Place,
    bearing,
    task_probabilities,
)
from sub_acoustics.simulate import Bearings, Pinger, Pool
from sub_description.game import load_game

PINGER_Z = Pool().depth - load_game().pinger["height"]
ODOM = np.diag([1.0, -1.0, -1.0])  # from the pool, whose z is down
TASKS = ("torpedo_board", "octagon")
# Of the course areas of the 2026 map (sub_sim's woollett.scn.j2), x, y in the pool
AREAS = {
    "A": {
        "way": [(-20.28, -7.14), (-19.13, -5.31), (-14.21, -2.30), (-13.23, 0.70)],
        "bins": (-4.98, -0.08),
        "torpedo_board": (-15.14, 5.57),
        "octagon": (-4.91, 8.23),
    },
    "C": {
        "way": [(6.13, -7.55), (6.36, -5.88), (9.46, -2.88), (8.24, 0.12)],
        "bins": (2.75, -1.54),
        "torpedo_board": (2.83, 3.57),
        "octagon": (10.16, 8.26),
    },
    "D": {
        "way": [(17.18, -7.40), (18.16, -5.86), (19.59, -3.03), (18.48, -0.03)],
        "bins": (15.52, 0.12),
        "torpedo_board": (17.44, 5.30),
        "octagon": (21.56, 8.28),
    },
}
HARMLESS = {"noise": 0.0, "bias": 0.0, "turning": 0.0, "outliers": 0.0, "missed": 0.0}


def heading(yaw: float) -> np.ndarray:
    """The rotation of a level array to odom."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Drive:
    """A vehicle with an array 1 m deep that hears ``pinger`` every 2 s. Places are in odom."""

    def __init__(self, locator: Locator, pinger: tuple[float, float], start, seed=0, **errors):
        self.locator, self.at = locator, np.array(start, dtype=float)
        self.pinger = Pinger((pinger[0], -pinger[1], PINGER_Z), 35000.0)
        self.bearings, self.time = Bearings(self.pinger, seed=seed, **errors), 0.0
        self.heard: list[Bearing] = []
        self._listen(0.0)

    def _listen(self, yaw: float) -> None:
        rotation = heading(yaw)
        position = np.array([*self.at, -1.0])
        for ping in self.bearings.hear(self.time, ODOM @ position, ODOM @ rotation):
            self.heard.append(
                bearing(ping.direction, ping.covariance, position, rotation, -PINGER_Z)
            )
            self.locator.hear(self.heard[-1], ping.frequency)

    def wait(self, pings: int = 1) -> None:
        for _ in range(pings):
            self.time += 2.0
            self._listen(0.0)

    def go(self, to, speed: float = 0.4) -> None:
        """Hears one ping on the way every 2 s."""
        while (left := np.linalg.norm(way := np.asarray(to) - self.at)) > 1e-6:
            self.at = self.at + way * min(1.0, 2.0 * speed / left)
            self.time += 2.0
            self._listen(np.arctan2(way[1], way[0]))


def flipped(at) -> np.ndarray:
    return np.array([at[0], -at[1]])


def placed(sigma: float, **places) -> dict[str, Place]:
    """The tasks' places [m], each known that well."""
    return {
        task: Place(np.array(at, dtype=float), sigma**2 * np.eye(2)) for task, at in places.items()
    }


def on_the_course(area: str, task: str, seed: int = 0, map_error: float = 0.5, **errors):
    """At the gate, with both tasks known from a map that is as far off as it says."""
    course, rng = AREAS[area], np.random.default_rng(seed)
    locator = Locator(TASKS)
    mapped = {name: flipped(course[name]) + rng.normal(0.0, map_error, 2) for name in TASKS}
    locator.see(placed(map_error, **mapped))
    way = [flipped(at) for at in course["way"]]
    return Drive(locator, tuple(flipped(course[task])), way[0], seed, **errors), way


def test_a_bearing_is_the_pings_direction_from_the_arrays_pose():
    # An array upside down and turned to the left hears the pinger ahead of it, above its plane
    rotation = heading(np.pi / 2.0) @ np.diag([1.0, -1.0, -1.0])
    below = np.radians(30.0)
    direction = np.array([np.cos(below), 0.0, np.sin(below)])
    covariance = np.diag([0.0, 0.1**2, 0.0])
    heard = bearing(direction, covariance, np.array([1.0, 2.0, -1.0]), rotation, -1.9)
    assert heard.position == pytest.approx([1.0, 2.0])
    assert heard.azimuth == pytest.approx(np.pi / 2.0)
    assert heard.across == pytest.approx(np.cos(below))
    assert heard.sigma == pytest.approx(0.1 / np.cos(below))
    assert heard.height == pytest.approx(0.9)
    # Right above the pinger an azimuth means nothing
    heard = bearing(np.array([0.0, 0.0, 1.0]), 0.01 * np.eye(3), np.zeros(3), rotation, -1.9)
    assert heard.sigma == pytest.approx(np.pi / np.sqrt(3.0))
    # And no array is perfect, even if its board says so
    heard = bearing(direction, np.zeros((3, 3)), np.zeros(3), rotation, -1.9)
    assert heard.sigma == pytest.approx(np.radians(3.0))


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("area", AREAS)
def test_the_task_is_known_at_the_second_path_marker(area, task):
    drive, way = on_the_course(area, task, seed=3)
    for to in way[1:]:
        drive.go(to)
        found = drive.locator.estimate()
        assert found is None or found.at in (task, None)
    assert found.at == task
    # And not forgotten at the bins, from where the two are nearly in line in area D
    drive.go(flipped(AREAS[area]["bins"]))
    drive.wait(15)
    found = drive.locator.estimate()
    assert found.at == task
    place = drive.locator._places[task]
    assert found.place.position == pytest.approx(place.position)
    assert found.place.covariance == pytest.approx(place.covariance + PLACE_SIGMA**2 * np.eye(2))


@pytest.mark.parametrize("task", TASKS)
def test_an_array_that_is_always_off_leaves_doubt_and_does_not_mislead(task):
    """In area D, whose two tasks are 16 degrees apart from the bins, with errors that no more pings
    take away: the array's and the map's."""
    errors = {"noise": 0.07, "bias": 0.1, "turning": 0.07, "outliers": 0.1}
    known = 0
    for seed in (0, 1, 4, 6, 8):
        drive, way = on_the_course("D", task, seed, map_error=1.0, **errors)
        for to in (*way[1:], flipped(AREAS["D"]["bins"])):
            drive.go(to)
        for _ in range(8):
            drive.wait()
            found = drive.locator.estimate()
            assert found is None or found.at in (task, None)
        known += found is not None and found.at == task
    assert known >= 3


@pytest.mark.parametrize("task", TASKS)
def test_two_tasks_in_one_line_stay_open_until_the_vehicle_moves(task):
    places = {"torpedo_board": (4.0, 0.0), "octagon": (10.0, 0.5)}
    for seed in range(3):
        locator = Locator(TASKS)
        locator.see(placed(0.3, **places))
        drive = Drive(locator, tuple(places[task]), (0.0, 0.0), seed)
        for _ in range(20):
            drive.wait()
            assert max(locator.probabilities().values()) < DECIDED
            assert locator.estimate() is None
        drive.go((2.0, 4.0))
        drive.wait(3)
        assert locator.estimate().at == task


def test_a_pinger_switched_after_the_first_task_is_followed_within_8_pings():
    took = []
    for area, course in AREAS.items():
        board, octagon = (flipped(course[task]) for task in TASKS)
        for seed in range(3):
            drive, way = on_the_course(area, "torpedo_board", seed)
            for to in way[1:]:
                drive.go(to)
            drive.go(board + 1.5 * (way[-1] - board) / np.linalg.norm(way[-1] - board))
            before, heard = drive.locator.estimate(), len(drive.heard)
            assert before.at == "torpedo_board"
            drive.pinger.position = (octagon[0], -octagon[1], PINGER_Z)
            while (after := drive.locator.estimate()) is None or after.at != "octagon":
                drive.wait()
                assert len(drive.heard) - heard <= 8
            assert after.id > before.id
            took.append(len(drive.heard) - heard)
    assert np.median(took) <= 3


def test_too_few_pings_decide_nothing():
    drive, _ = on_the_course("A", "octagon")
    drive.bearings = Bearings(drive.pinger, **HARMLESS)
    drive.bearings.hear(drive.time, [0.0, 0.0, 1.0], ODOM)
    drive.at = flipped(AREAS["A"]["way"][-1])
    drive.wait(MIN_PINGS - 1)
    assert drive.locator.probabilities()["octagon"] > 0.95
    assert drive.locator.estimate() is None
    drive.wait()
    assert drive.locator.estimate().at == "octagon"


def test_pings_from_before_the_places_were_known_count():
    locator = Locator(TASKS)
    drive = Drive(locator, (6.0, 3.0), (0.0, 0.0), **HARMLESS)
    drive.wait(5)
    locator.see(placed(0.3, torpedo_board=(6.0, 3.0)))
    # One known place says nothing about the other
    assert locator.probabilities() == {} and locator.estimate() is None
    locator.see(placed(0.3, octagon=(6.0, -4.0)))
    found = locator.estimate()
    assert found.at == "torpedo_board" and found.times_heard == 5
    # And count again when the places turn out to be others
    locator.see(placed(0.3, torpedo_board=(-6.0, 3.0), octagon=(6.0, 3.0)))
    assert locator.estimate().at == "octagon"


def test_a_decision_stands_in_doubt_but_not_against_the_odds():
    locator = Locator(TASKS)
    locator.see(placed(0.3, torpedo_board=(6.0, 3.0), octagon=(6.0, -4.0)))
    drive = Drive(locator, (6.0, 3.0), (0.0, 0.0), **HARMLESS)
    drive.wait(4)
    first = locator.estimate()
    assert first.at == "torpedo_board"
    echo = Bearing(np.zeros(2), -0.25, 0.09, 1.0, 0.9)  # rather from the other one's side
    locator.hear(echo, 35000.0)
    assert 0.5 < locator.probabilities()["torpedo_board"] < DECIDED
    assert locator.estimate().at == "torpedo_board" and locator.estimate().id == first.id

    # The map is corrected, and by the new one it is probably at the other
    drive.wait(3)
    locator.see(placed(0.5, torpedo_board=(6.0, 1.0), octagon=(6.0, 3.0)))
    assert 0.5 < locator.probabilities()["octagon"] < DECIDED
    assert locator.estimate() is None


def test_a_corrected_map_moves_as_a_whole():
    locator = Locator(TASKS)
    locator.see(placed(0.3, torpedo_board=(6.0, -4.0), octagon=(6.0, -9.0)))
    drive = Drive(locator, (6.0, 3.0), (0.0, 0.0), **HARMLESS)
    drive.wait(4)
    assert locator.estimate() is None
    # With only the first of them where it belongs now, the pinger would have been at that one
    locator.see(placed(0.3, torpedo_board=(6.0, 8.0), octagon=(6.0, 3.0)))
    found = locator.estimate()
    assert found.at == "octagon" and found.id == 1


def test_places_far_off_the_map_are_worth_less():
    heard = [Bearing(np.zeros(2), 0.0, np.radians(3.0), 1.0, 1.0)] * 3
    at = [np.array([10.0, 0.0]), np.array([10.0, 4.0])]
    known, vague = (
        task_probabilities(heard, [Place(place, sigma**2 * np.eye(2)) for place in at])
        for sigma in (0.3, 5.0)
    )
    assert known[0] > 0.95 and vague[0] < 0.7
    assert task_probabilities([], [Place(place, np.eye(2)) for place in at]) == pytest.approx(0.5)


def test_from_one_spot_the_distance_stays_open():
    drive = Drive(Locator(()), (9.0, 2.0), (0.0, 0.0), seed=1)
    for _ in range(25):
        drive.wait()
        assert drive.locator.estimate() is None
    _, mass = drive.locator.peak()
    assert mass < 0.5


@pytest.mark.parametrize("area", AREAS)
def test_a_pinger_far_away_is_placed_right_or_not_at_all(area):
    """Without a map, past the slalom to the bins: there the array's own error looks like parallax."""
    course, shown = AREAS[area], 0
    for seed in range(4):
        pinger, way = flipped(course["octagon"]), [flipped(at) for at in course["way"]]
        drive = Drive(Locator(()), tuple(pinger), way[0], seed)

        def look(drive=drive, pinger=pinger):
            if (found := drive.locator.estimate()) is None:
                return False
            error = found.place.position - pinger
            assert error @ np.linalg.solve(found.place.covariance, error) < 13.8  # chi2, 99.9 %
            return np.linalg.norm(error) < 3.0

        for to in way[1:]:
            while np.linalg.norm(to - drive.at) > 1e-6:
                drive.go(drive.at + (to - drive.at) * min(1.0, 0.8 / np.linalg.norm(to - drive.at)))
                look()
        drive.go(flipped(course["bins"]))
        drive.wait(5)
        shown += look()
    assert shown >= 3


def intersection(heard: list[Bearing]) -> np.ndarray:
    """The point nearest to all the bearings' lines."""
    across = np.array([[-np.sin(b.azimuth), np.cos(b.azimuth)] for b in heard])
    positions = np.array([b.position for b in heard])
    return np.linalg.lstsq(across, (across * positions).sum(axis=1), rcond=None)[0]


def test_driving_past_places_it_better_than_the_bearings_lines_would():
    pinger, off, lines = np.array([3.0, -1.0]), [], []
    for seed in range(12):
        start = pinger + np.array([-7.0, 2.0])
        drive = Drive(Locator(()), tuple(pinger), start, seed)
        drive.go(start + np.array([11.0, 0.0]))
        found = drive.locator.estimate()
        error = found.place.position - pinger
        # As far off as it says: chi2 of two, 99.9 %
        assert error @ np.linalg.solve(found.place.covariance, error) < 13.8
        off.append(np.linalg.norm(error))
        lines.append(np.linalg.norm(intersection(drive.heard) - pinger))
    assert np.median(off) < 0.4 and np.percentile(off, 95) < 0.8
    assert np.percentile(off, 95) < np.percentile(lines, 95) / 1.5


def test_homing_on_the_estimate_ends_at_the_pinger():
    pinger = np.array([6.0, 3.0])
    for seed in range(4):
        drive = Drive(Locator(()), tuple(pinger), (0.0, 0.0), seed)
        drive.wait(3)
        for _ in range(30):
            found = drive.locator.estimate()
            ahead = drive.heard[-1].azimuth
            way = 3.0 * np.array([np.cos(ahead), np.sin(ahead)])
            if found is not None:
                way = found.place.position - drive.at
            if (left := np.linalg.norm(way)) < 1.0:
                break
            drive.go(drive.at + way * min(1.0, 0.8 / left))
        assert np.linalg.norm(drive.at - pinger) < 1.5
        assert np.linalg.norm(drive.locator.estimate().place.position - pinger) < 0.5


def test_odom_can_start_again_anywhere_on_the_way():
    def drive_past(moved: bool):
        locator = Locator(TASKS)
        spread = np.diag([0.2, 0.05])
        locator.see(
            {
                task: Place(np.array([6.0, y]), spread)
                for task, y in zip(TASKS, (3.0, -4.0), strict=True)
            }
        )
        drive = Drive(locator, (6.0, 3.0), (0.0, 0.0), seed=2)
        drive.go((2.0, 0.0))
        origin, yaw = np.array([1.5, -0.5]), 2.0
        if moved:
            locator.rezero(*origin, yaw)
        back = heading(-yaw)[:2, :2]
        for heard in (Bearing(np.array([3.0, 0.5]), 1.0, 0.09, 0.95, 0.9),) * 3:
            if moved:
                there = back @ (heard.position - origin)
                heard = Bearing(there, heard.azimuth - yaw, 0.09, 0.95, 0.9)
            locator.hear(heard, 35000.0)
        return locator.estimate(), locator.peak(), origin, yaw, back

    here, (peak, mass), *_ = drive_past(moved=False)
    there, (other, same), origin, yaw, back = drive_past(moved=True)
    assert there.at == here.at == "torpedo_board" and there.id == here.id
    assert there.place.position == pytest.approx(back @ (here.place.position - origin))
    assert there.place.covariance == pytest.approx(back @ here.place.covariance @ back.T)
    assert np.exp(1j * there.yaw) == pytest.approx(np.exp(1j * (here.yaw - yaw)))
    assert same == pytest.approx(mass, rel=1e-3)
    assert other.position == pytest.approx(back @ (peak.position - origin), abs=1e-3)


def test_another_frequency_or_a_new_run_starts_afresh():
    locator = Locator(TASKS)
    locator.see(placed(0.3, torpedo_board=(6.0, 3.0), octagon=(6.0, -4.0)))
    drive = Drive(locator, (6.0, 3.0), (0.0, 0.0), **HARMLESS)
    drive.wait(5)
    assert locator.estimate().at == "torpedo_board"
    locator.hear(drive.heard[-1], 35500.0)  # still the same pinger's
    assert locator.times_heard == 6
    locator.hear(drive.heard[-1], 30000.0)
    assert locator.times_heard == 1 and locator.estimate() is None
    assert locator.probabilities()  # the tasks did not move
    locator.reset()
    assert locator.times_heard == 0 and locator.probabilities() == {}
    assert locator.estimate() is None and locator.peak() is None


def test_its_x_is_the_way_to_it_until_nearly_there():
    locator = Locator(("octagon",))
    locator.see(placed(0.1, octagon=(5.0, 0.0)))
    for x in (0.0, 1.0, 2.0):
        locator.hear(Bearing(np.array([x, 1.0]), 0.0, 0.05, 1.0, 1.0), 30000.0)
    far = locator.estimate()
    assert far.yaw == pytest.approx(np.arctan2(-1.0, 3.0))
    locator.hear(Bearing(np.array([5.0, 1.0]), -1.6, 0.05, 0.7, 1.0), 30000.0)
    near = locator.estimate()
    assert near.yaw == far.yaw and near.yaw_variance > far.yaw_variance
