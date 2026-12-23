"""What a tour of the course finds with simulated networks and sub_vision's own Perception, against
the ground truth."""

import math
from pathlib import Path

import numpy as np
import pytest

import sub_sim.randomize_locs
import sub_vision.perception
from sub_description.game import load_game
from sub_description.vehicle import load_vehicle
from sub_sim.randomize_locs import nominal_truth
from sub_sim.simulated_detector import QUALITIES, Camera, SimulatedDetector, finds_everything
from sub_sim.truth import at
from sub_vision.detection import View
from sub_vision.perception import Perception, PropEstimate

GAME = load_game()
VEHICLE = load_vehicle("marlin_v3")
CAMERAS = [(Camera.of(VEHICLE, "front"), 8.0), (Camera.of(VEHICLE, "down"), 5.0)]


@pytest.fixture(autouse=True)
def in_the_source_tree(monkeypatch):
    package = Path(__file__).parents[1]
    vision = package.parents[1] / "sub_vision" / "sub_vision"
    monkeypatch.setattr(sub_sim.randomize_locs, "get_package_share_directory", lambda _: package)
    monkeypatch.setattr(sub_vision.perception, "get_package_share_directory", lambda _: vision)


class Tour:
    """Flies along the course and looks. odom is where the run started."""

    def __init__(self, course, quality, seed=0, keypoints=False):
        self.truth = nominal_truth(course)
        self.places = self.truth.named(GAME)
        finds = finds_everything(keypoints)
        self.detector = SimulatedDetector(self.truth, GAME, QUALITIES[quality], seed, finds)
        self.perception = Perception(GAME)
        self.odom = self.truth.start_frame.inverse()
        self.pose = self.truth.start_frame @ at(0.0, 0.0, -0.4)
        self.time, self.due = 0.0, [0.0, 0.0]

    def go(self, *poses, speed=0.4):
        for target in poses:
            start = self.pose
            here, there = np.array(start.xyz), np.array(target.xyz)
            turn = math.remainder(target.rpy[2] - start.rpy[2], math.tau)
            duration = max(np.linalg.norm(there - here) / speed, abs(turn) / 0.5, 0.1)
            began = self.time
            while self.time < began + duration:
                self.time += 0.025
                part = min((self.time - began) / duration, 1.0)
                self.pose = at(*(here + part * (there - here)), start.rpy[2] + part * turn)
                self.look(turn / duration)

    def wait(self, seconds):
        for _ in range(round(seconds / 0.025)):
            self.time += 0.025
            self.look(0.0)

    def look(self, turning):
        for i, (camera, rate) in enumerate(CAMERAS):
            if self.time < self.due[i]:
                continue
            self.due[i] = self.time + 1 / rate
            found = self.detector.detect(camera, self.pose, self.time, turning)
            lens = self.odom @ self.pose @ camera.pose
            view = View(
                camera.name,
                self.time,
                lens.M[:3, :3],
                lens.M[:3, 3],
                camera.matrix,
                np.zeros(5),
                (camera.width, camera.height),
            )
            looked_for = frozenset(self.detector.finds[camera.name])
            self.perception.process(view, found, looked_for=looked_for)

    def through_everything(self) -> dict[str, PropEstimate]:
        gate, octagon = self.places["gate"], self.places["octagon"]
        self.go(gate @ at(-2.5, 0.7, -0.9))
        self.wait(2)
        self.go(gate @ at(1.0, 0.7, -0.9))
        for i in range(3):
            row = self.places[f"slalom_{i + 1}"]
            self.go(row @ at(-2.0, 0.7, 0.1), row @ at(0.3, 0.7, 0.1))
        bins = [pose.xyz for name, pose in self.places.items() if name.startswith("bin_")]
        x, y, _ = np.mean(bins, axis=0)
        over = at(x, y, -0.65, self.places["bin_SURVEY_1"].rpy[2])
        self.go(
            self.places["path_2"] @ at(0.0, 0.0, 0.9), over @ at(-0.4, 0.0), over @ at(0.4, 0.0)
        )
        board = self.places["torpedo_board"]
        self.go(board @ at(-2.5, 0.3, 0.0), board @ at(-1.2, 0.0, 0.0))
        self.wait(2)
        self.go(octagon @ at(-3.5, 0.0, -0.9), octagon @ at(0.2, 0.0, -0.9))
        for quarter in range(5):  # afloat inside, where the pictures are level with the camera
            self.go(octagon @ at(0.2, 0.0, -0.31, quarter * math.pi / 2))
            self.wait(1.5)
        return {prop.name: prop for prop in self.perception.props()}

    def error(self, prop: PropEstimate) -> tuple[float, float]:
        """How far off [m] and turned [deg]. Which of a role's crates is 1 only a map can tell."""
        names = [prop.name]
        if prop.name.startswith("bin_"):
            names = [f"{prop.name[:-1]}{i}" for i in "12"]
        truths = [self.odom @ self.places[name] for name in names]
        true = min(truths, key=lambda pose: math.dist(pose.xyz, prop.pose[:3]))
        turn = math.remainder(prop.pose[3] - true.rpy[2], math.tau)
        return math.dist(true.xyz, prop.pose[:3]), math.degrees(abs(turn))


@pytest.mark.parametrize("course, keypoints", [("D1", False), ("M2", True)])
def test_perfect_networks_find_every_prop_where_it_is(course, keypoints):
    tour = Tour(course, "perfect", keypoints=keypoints)
    seen = tour.through_everything()
    assert set(seen) == set(GAME.prop_names())
    for name, prop in seen.items():
        # A crate or a picture without its neighbours is only as well known as its height
        roughly = name.startswith(("bin_", "image_", "octagon"))
        off, turned = tour.error(prop)
        assert off < (0.12 if roughly else 0.03), f"{name} is {off:.3f} m off"
        if not name.startswith("object_"):  # whose turn nobody measures
            assert turned < 2.0, f"{name} is turned by {turned:.1f} deg"


@pytest.mark.parametrize("quality, limit", [("good", 0.15), ("poor", 0.4)])
def test_networks_that_err_still_find_what_scores(quality, limit):
    """They miss, mix up and make up things, and take the gate's divider for a slalom pole."""
    tour = Tour("D1", quality, seed=1)
    seen = tour.through_everything()
    needed = {"gate", "slalom_1", "slalom_2", "slalom_3", "torpedo_board", "octagon", "table"}
    needed |= {f"opening_{role}_{size}" for role in GAME.roles for size in ("large", "small")}
    needed |= {f"basket_{role}" for role in GAME.roles}
    assert needed <= set(seen)
    for name in needed:
        off, _ = tour.error(seen[name])
        assert off < limit, f"{name} is {off:.2f} m off"
