"""What the simulated networks find: all that is plainly in view, where the true course has it, and
nothing that is not."""

import math
from collections import Counter
from dataclasses import replace
from random import Random

import cv2
import numpy as np
import pytest
from pilot import GAME, VEHICLE
from scene import Look, Thing, scene

from sub_description.vehicle import Transform
from sub_sim.randomize_locs import nominal_truth
from sub_sim.simulated_detector import QUALITIES, Camera, SimulatedDetector, finds_everything
from sub_sim.truth import at
from sub_vision.detection import KEYPOINTS

CAMERAS = {name: Camera.of(VEHICLE, name) for name in ("front", "down")}


def views(things: list[Thing], count: int):
    """A camera, and where the vehicle is, near something that it may look at."""
    chance = Random(1)
    for _ in range(count):
        name, label = chance.choice(("front", "down")), chance.choice([*KEYPOINTS])
        thing = chance.choice([thing for thing in things if thing.label == label])
        x, y, z = thing.outline.mean(axis=0)
        around = chance.uniform(0.0, math.tau)
        if name == "front":
            away = chance.choice((1.5, 3.0, 4.0, 9.0, 13.0)) * chance.uniform(0.7, 1.0)
            place = x - away * math.cos(around), y - away * math.sin(around), z
            around += chance.uniform(-0.6, 0.6)
        else:
            beside = chance.uniform(-0.6, 0.6), chance.uniform(-0.6, 0.6)
            place = x + beside[0], y + beside[1], z + chance.uniform(0.5, 2.5)
        tilt = chance.uniform(-0.15, 0.15), chance.uniform(-0.15, 0.15)
        yield name, Transform.from_xyz_rpy(place, (*tilt, around))


@pytest.fixture(scope="module")
def truth():
    """Without the neighbouring courses, which look the same."""
    truth = nominal_truth("M1")
    return replace(truth, props=[p for p in truth.props if p.area == truth.area])


def test_what_is_in_view_is_found_where_it_is_and_nothing_else(truth):
    finds = finds_everything(keypoints=True)
    detector = SimulatedDetector(truth, GAME, QUALITIES["perfect"], finds=finds)
    things, found = scene(truth), Counter()
    for name, vehicle in views(things, 300):
        camera = CAMERAS[name]
        detections = detector.detect(camera, vehicle, 1.0)
        looks = [Look(name, vehicle, thing) for thing in things if thing.label in finds[name]]
        for look in looks:
            if look.is_plain:
                [one] = [d for d in detections if d.label == look.label and look.is_shown_by(d)]
                assert look.corners_off(one) < 0.8, look.label
                found[look.label] += 1
        for detection in detections:
            possible = [look for look in looks if look.label == detection.label]
            assert not all(look.is_nowhere for look in possible), detection
    assert len(found) == len(KEYPOINTS) and min(found.values()) > 1, found


def test_a_path_that_the_image_cuts_keeps_its_direction(truth):
    """Its keypoints are then where its long sides end in the image, and say that they are no
    corners."""
    path = next(thing for thing in scene(truth) if thing.label == "path")
    detector, camera = SimulatedDetector(truth, GAME, QUALITIES["perfect"]), CAMERAS["down"]
    for yaw in (0.0, 0.5, 1.2, 2.5):
        x, y, _ = VEHICLE.pose("down_camera_link").xyz
        vehicle = path.pose @ at(0.03, 0.02, 0.77, yaw) @ at(-x, -y)
        look = Look("down", vehicle, path)
        [found] = [d for d in detector.detect(camera, vehicle, 1.0) if d.label == "path"]
        ends, scores = found.keypoints[:, :2], found.keypoints[:, 2]
        assert (scores < 0.5).all()
        assert (ends > -0.01).all() and (ends < (camera.width + 0.01, camera.height + 0.01)).all()
        outline = look.project(path.outline).astype(np.float32)
        off = [cv2.pointPolygonTest(outline, tuple(map(float, end)), True) for end in ends]
        assert np.abs(off).max() < 1.0
        assert np.linalg.norm(ends[0] - ends[3]) > 600 < np.linalg.norm(ends[1] - ends[2])
