"""What the simulated networks find from known places, and that their errors are what they say."""

import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import sub_sim.randomize_locs
from sub_description.game import load_game
from sub_description.vehicle import Transform, load_vehicle
from sub_sim.randomize_locs import nominal_truth
from sub_sim.simulated_detector import (
    ON,
    QUALITIES,
    Camera,
    SimulatedDetector,
    finds_configured,
    finds_everything,
    finds_nothing,
)
from sub_sim.truth import Placed, at
from sub_vision.detection import KEYPOINTS
from sub_vision.detector import Class
from sub_vision.models import Config, Spec

GAME = load_game()
VEHICLE = load_vehicle("marlin_v3")
FRONT, DOWN = (Camera.of(VEHICLE, name) for name in ("front", "down"))
PERFECT, GOOD = QUALITIES["perfect"], QUALITIES["good"]
VISION = Path(__file__).parents[3] / "sub_vision"


@pytest.fixture(autouse=True)
def in_the_source_tree(monkeypatch):
    package = Path(__file__).parents[1]
    monkeypatch.setattr(sub_sim.randomize_locs, "get_package_share_directory", lambda _: package)


@pytest.fixture
def truth():
    return nominal_truth("D1")


def detector(truth, quality=PERFECT, seed=0, **options) -> SimulatedDetector:
    return SimulatedDetector(truth, GAME, quality, seed, **options)


def looking(camera: Camera, lens: Transform) -> Transform:
    """base_link with the camera's lens there: x along the front camera's view, up in the down
    one's."""
    level = camera.pose.rotate((0.0, 0.0, 1.0) if camera is FRONT else (0.0, -1.0, 0.0))
    assert level == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)
    x, y, z = camera.pose.xyz
    return lens @ at(-x, -y, -z)


def seen(detections, label):
    return [d for d in detections if d.label == label]


def project(camera: Camera, vehicle: Transform, points) -> np.ndarray:
    points = np.c_[np.atleast_2d(points), np.ones(len(np.atleast_2d(points)))]
    x, y, z, _ = (vehicle @ camera.pose).inverse().M @ points.T
    return camera.matrix[0, 0] * np.stack([x, y], axis=1) / z[:, None] + camera.matrix[:2, 2]


def test_the_cameras_are_the_vehicles():
    assert (FRONT.width, FRONT.height, round(FRONT.focal)) == (1920, 1080, 1361)
    assert (DOWN.width, DOWN.height, round(DOWN.focal)) == (1280, 1024, 931)


def test_the_gate_from_in_front(truth):
    gate = truth.named(GAME)["gate"]
    vehicle = looking(FRONT, gate @ at(-3.5, 0.0, -0.6))
    found = detector(truth).detect(FRONT, vehicle, 1.0)
    [ours] = [d for d in seen(found, "gate") if d.box[2] - d.box[0] > 1000]
    points = np.array(list(GAME.gate_keypoints.values()))
    pixels = project(FRONT, vehicle, [(gate @ at(*p)).xyz for p in points])
    np.testing.assert_allclose(ours.keypoints[:, :2], np.clip(pixels, 0, (1920, 1080)), atol=1e-6)
    assert (ours.keypoints[:, 2] == 0.9).all()
    np.testing.assert_allclose(ours.box, [*pixels.min(axis=0), *pixels.max(axis=0)], atol=1e-6)

    # The four pictures, SURVEY's on the left of the image: where the brief measured them
    middles = {"compass": (0.783, -0.094), "hammer_and_wrench": (0.655, -0.225)}
    middles |= {"sos": (-0.803, -0.229), "buoy": (-0.938, -0.099)}
    for art, (y, z) in middles.items():
        box = max(seen(found, art), key=lambda d: d.box[2] - d.box[0]).box
        [pixel] = project(FRONT, vehicle, [(gate @ at(0.0, y, z)).xyz])
        np.testing.assert_allclose((box[:2] + box[2:]) / 2, pixel, atol=3.0)


def test_the_gate_from_behind_is_named_as_it_looks(truth):
    gate = truth.named(GAME)["gate"]
    vehicle = looking(FRONT, gate @ at(3.5, 0.0, -0.6, math.pi))
    found = detector(truth).detect(FRONT, vehicle, 1.0)
    [ours] = [d for d in seen(found, "gate") if d.box[2] - d.box[0] > 1000]
    assert not {"compass", "hammer_and_wrench", "sos", "buoy"} & {d.label for d in found}  # blank
    x = dict(zip(KEYPOINTS["gate"], ours.keypoints[:, 0], strict=True))
    assert x["upper_left"] < x["left_panel_upper_left"] < x["left_panel_upper_right"]
    assert x["left_panel_upper_right"] < x["right_panel_upper_left"] < x["upper_right"]
    # What is left from here is the way through's right side
    [pixel] = project(FRONT, vehicle, [(gate @ at(*GAME.gate_keypoints["upper_right"])).xyz])
    assert x["upper_left"] == pytest.approx(pixel[0])


def test_a_pole(truth):
    row = truth.named(GAME)["slalom_1"]
    vehicle = looking(FRONT, row @ at(-2.5, 0.0, 0.0))
    found = detector(truth).detect(FRONT, vehicle, 1.0)
    red = max(seen(found, "red_pole"), key=lambda d: d.box[3] - d.box[1])
    assert red.keypoints is None  # last season's networks give its box only
    width, height = red.box[2:] - red.box[:2]
    assert height == pytest.approx(1361 * 0.9 / 2.5, rel=0.02)
    assert width == pytest.approx(1361 * 0.0334 / 2.5, rel=0.1)
    assert (red.box[0] + red.box[2]) / 2 == pytest.approx(960, abs=0.1)

    everything = finds_everything(keypoints=True)
    found = detector(truth, finds=everything).detect(FRONT, vehicle, 1.0)
    red = max(seen(found, "red_pole"), key=lambda d: d.box[3] - d.box[1])
    np.testing.assert_allclose(red.keypoints[:, 0], 960, atol=1e-6)
    assert red.keypoints[0, 1] < red.keypoints[1, 1]  # top, bottom


def test_the_board_only_from_its_printed_side(truth):
    board = truth.named(GAME)["torpedo_board"]
    in_front = detector(truth).detect(FRONT, looking(FRONT, board @ at(-2.0, 0.0, 0.0)), 1.0)
    behind = detector(truth).detect(FRONT, looking(FRONT, board @ at(2.0, 0.0, 0.0, math.pi)), 1.0)
    [sheet] = seen(in_front, "torpedo_board")
    np.testing.assert_allclose(sheet.box[2:] - sheet.box[:2], 1361 * 0.6 / 2.0, rtol=1e-3)
    assert len(seen(in_front, "opening")) == 4
    for art in ("fire", "blood", "fire_truck", "ambulance"):
        assert len(seen(in_front, art)) == 1
    assert not {"torpedo_board", "opening", "fire", "blood"} & {d.label for d in behind}


def test_too_far_or_too_oblique(truth):
    board = truth.named(GAME)["torpedo_board"]

    def boards(away, angle, quality=PERFECT):
        lens = board @ at(0.0, 0.0, yaw=angle) @ at(-away, 0.0)
        return len(
            seen(detector(truth, quality).detect(FRONT, looking(FRONT, lens), 1.0), "torpedo_board")
        )

    assert boards(7.5, 0.0) == 1
    assert boards(8.5, 0.0) == 0
    assert boards(3.0, math.radians(60)) == 1
    assert boards(3.0, math.radians(75)) == 0
    assert boards(4.5, 0.0, replace(PERFECT, clarity=0.5)) == 0  # in murky water


def test_a_crates_picture_is_seen_through_its_rim(truth):
    name = "bin_SURVEY_1"
    crate = truth.named(GAME)[name]

    def fire(x, y, above):
        lens = crate @ at(x, y, above)
        found = detector(truth).detect(DOWN, looking(DOWN, lens), 1.0)
        near = project(DOWN, looking(DOWN, lens), [(crate @ at(0.0, 0.0, -0.267)).xyz])[0]
        return [
            d for d in seen(found, "fire") if np.hypot(*((d.box[:2] + d.box[2:]) / 2 - near)) < 150
        ]

    [above] = fire(0.0, 0.0, 0.8)
    width, height = above.box[2:] - above.box[:2]
    # 0.612 x 0.804 of a 0.335 m sheet that lies the other way up, 1.067 m below
    assert width == pytest.approx(931 * 0.335 * 0.612 / 1.067, rel=1e-3)
    assert height == pytest.approx(931 * 0.335 * 0.804 / 1.067, rel=1e-3)
    [aside] = fire(0.42, 0.0, 0.8)
    assert aside.box[3] - aside.box[1] < 0.9 * height  # the rim hides a part of it
    assert fire(0.5, 0.0, 0.4) == []
    assert fire(0.0, 0.0, -0.05) == []  # below the rim


def test_the_octagon_and_its_table(truth):
    props = truth.named(GAME)
    detect = detector(truth).detect
    inside = detect(FRONT, looking(FRONT, props["octagon"] @ at(-0.6, 0.0, -0.3)), 1.0)
    [sos] = seen(inside, "sos")  # at +x
    assert (sos.box[0] + sos.box[2]) / 2 == pytest.approx(960, abs=5)
    above = detect(DOWN, looking(DOWN, props["table"] @ at(0.0, 0.0, 1.2)), 1.0)
    assert {"table", "nut_bolt", "plug", "pill", "bandage", "warning", "helmet"} <= {
        d.label for d in above
    }
    [warning], [helmet] = seen(above, "warning"), seen(above, "helmet")
    assert warning.box[1] < helmet.box[1]  # the warning's basket is ahead


def test_an_object_is_seen_where_it_was_moved(truth):
    simulated, table = detector(truth), truth.named(GAME)["table"]
    vehicle = looking(DOWN, table @ at(0.0, 0.0, 1.2))
    where = table @ at(0.2, -0.1, 0.025)
    simulated.move("pill", where)
    [pill] = seen(simulated.detect(DOWN, vehicle, 1.0), "pill")
    [pixel] = project(DOWN, vehicle, [(where @ at(0.0, 0.0, 0.025)).xyz])
    np.testing.assert_allclose((pill.box[:2] + pill.box[2:]) / 2, pixel, atol=1e-6)


def test_the_path_starts_at_the_end_higher_in_the_image(truth):
    path = truth.named(GAME)["path_1"]
    for yaw in (0.0, 2.0, math.pi, -1.0):
        vehicle = looking(DOWN, path @ at(0.0, 0.0, 1.3, yaw))
        [found] = seen(detector(truth).detect(DOWN, vehicle, 1.0), "path")
        rows = found.keypoints[:, 1]
        assert rows[:2].mean() < rows[2:].mean()
        ends = found.keypoints[:2, :2].mean(axis=0) - found.keypoints[2:, :2].mean(axis=0)
        assert np.hypot(*ends) == pytest.approx(931 * 1.217 / 1.3, rel=1e-3)


def boxes(quality, seed, times, truth):
    """The torpedo board's box from 2 m in front, over time; None where it was not found."""
    simulated = detector(truth, quality, seed)
    vehicle = looking(FRONT, truth.named(GAME)["torpedo_board"] @ at(-2.0, 0.0, 0.0))
    found = [seen(simulated.detect(FRONT, vehicle, t), "torpedo_board") for t in times]
    return [f[0].box if f else None for f in found]


@pytest.mark.parametrize("yaw", [0.0, 0.5, 1.2, 2.5])
def test_a_path_cut_at_both_ends_keeps_its_direction(truth, yaw):
    path = truth.named(GAME)["path_1"]
    vehicle = looking(DOWN, path @ at(0.03, 0.02, 0.65, yaw))
    [found] = seen(detector(truth).detect(DOWN, vehicle, 1.0), "path")
    corners, scores = found.keypoints[:, :2], found.keypoints[:, 2]
    assert (scores < 0.5).all() and (corners >= 0).all()
    assert (corners <= [DOWN.width, DOWN.height]).all()
    half = GAME.props["path"]["width"] / 2
    sides = [
        project(DOWN, vehicle, [(path @ at(x, side * half, 0.0)).xyz for x in (-0.3, 0.3)])
        for side in (-1, 1)
    ]
    for pair in (corners[[1, 2]], corners[[3, 0]]):
        assert np.linalg.norm(pair[1] - pair[0]) > 600
        off = []  # of the marker's long sides [px]
        for start, end in sides:
            along = (end - start) / np.linalg.norm(end - start)
            off.append(np.abs((pair - start) @ [-along[1], along[0]]).max())
        assert min(off) < 1.0


def test_errors_have_the_size_they_say_and_mostly_stay(truth):
    exact = boxes(PERFECT, 0, [1.0], truth)[0]
    quality = replace(GOOD, recall=1.0, lost=0.0, mistaken=0.0, ghosts=0.0)
    errors = (
        np.array([boxes(quality, seed, [5.0, 5.125, 60.0], truth) for seed in range(80)]) - exact
    )
    assert errors.std() == pytest.approx(4.08, rel=0.15)  # 1 % of the sheet's 408 px
    assert abs(errors.mean()) < 0.6
    now, soon, later = errors[:, 0].ravel(), errors[:, 1].ravel(), errors[:, 2].ravel()
    assert np.corrcoef(now, soon)[0, 1] == pytest.approx(0.5, abs=0.13)  # half of it is constant
    assert abs(np.corrcoef(now, later)[0, 1]) < 0.17


def test_misses_and_losses(truth):
    times = np.arange(0.0, 240.0, 0.5)
    found = np.array([b is not None for b in boxes(GOOD, 3, times, truth)])
    assert found.mean() == pytest.approx(0.9 * 0.97 * 0.97, abs=0.05)  # missed, lost or mistaken
    turning = detector(truth, GOOD)
    vehicle = looking(FRONT, truth.named(GAME)["torpedo_board"] @ at(-2.0, 0.0, 0.0))
    blurred = [
        bool(seen(turning.detect(FRONT, vehicle, t, 1.2), "torpedo_board")) for t in times[:100]
    ]
    assert np.mean(blurred) < 0.35


def test_the_wrong_role_for_a_while(truth):
    quality = replace(PERFECT, mistaken=0.2)
    simulated = detector(truth, quality, 1)
    board = truth.named(GAME)["torpedo_board"]
    vehicle = looking(FRONT, board @ at(-2.0, 0.0, 0.0))
    fires = [
        len(seen(simulated.detect(FRONT, vehicle, t), "fire")) for t in np.arange(0, 200, 0.25)
    ]
    fires = np.array(fires)
    assert set(fires) == {0, 1, 2}  # blood taken for fire makes two
    changes = np.count_nonzero(np.diff(fires))
    assert changes < 0.5 * np.count_nonzero(fires != 1)  # it lasts


@pytest.mark.parametrize("per_lasting, least, most", [(200, 60, 140), (1, 700, 1500)])
def test_things_that_are_not_there(truth, monkeypatch, per_lasting, least, most):
    monkeypatch.setattr(sub_sim.simulated_detector, "GHOSTS_PER_LASTING", per_lasting)
    simulated = detector(truth, replace(PERFECT, ghosts=30.0))
    # Up against the wall, where there is nothing to see
    vehicle = at(0.0, 9.5, -1.0, math.pi / 2)
    assert simulated.detect(FRONT, vehicle, 0.0) == []
    frames = [simulated.detect(FRONT, vehicle, t) for t in np.arange(0.1, 240.0, 0.125)]
    # 120 of them for a frame or for 2 s each, less those that are out of the image or edge on
    assert least < sum(bool(found) for found in frames) < most
    assert all(0.5 <= d.score < 0.7 for found in frames for d in found)


def test_the_gates_divider_passes_for_a_pole(truth):
    vehicle = looking(FRONT, truth.named(GAME)["gate"] @ at(-4.0, 0.0, -0.8))

    def poles(quality):
        found = seen(detector(truth, quality).detect(FRONT, vehicle, 1.0), "red_pole")
        return {round((d.box[0] + d.box[2]) / 2) for d in found}

    leg = GAME.props["gate"]["keypoints"]["upper_left"][1] / 4.0 * FRONT.focal
    more = poles(replace(PERFECT, mistaken=1e-9)) - poles(PERFECT)
    assert sorted(more) == pytest.approx([960 - leg, 960, 960 + leg], abs=3)


def test_the_same_seed_sees_the_same(truth):
    vehicle = looking(FRONT, truth.named(GAME)["gate"] @ at(-3.0, 0.0, -0.8))

    def look(seed):
        simulated = detector(truth, GOOD, seed)
        found = [simulated.detect(FRONT, vehicle, t) for t in (1.0, 1.1, 1.2)]
        return [(d.label, d.score, *d.box) for frame in found for d in frame]

    assert look(4) == look(4)
    assert look(4) != look(5)


def test_only_what_the_configured_networks_find(truth):
    networks = (
        Spec("a", ("front",), (Class("g", "gate", 0.5),), keypoints=True),
        Spec("b", ("front", "down"), (Class("f", "fire", 0.5), Class("x", None, 0.5))),
        Spec("c", ("down",), (Class("p", "path", 0.5),)),
    )
    finds = finds_configured(networks)
    assert finds == {"front": {"gate": True, "fire": False}, "down": {"fire": False, "path": True}}
    board = truth.named(GAME)["torpedo_board"]
    vehicle = looking(FRONT, board @ at(-2.0, 0.0, 0.0))
    found = detector(truth, finds=finds).detect(FRONT, vehicle, 1.0)
    assert {d.label for d in found} <= {"fire", "gate"}
    assert seen(found, "fire")

    finds = finds_configured(Config.load(VISION / "sub_vision/config/models.yaml").networks)
    assert finds["front"]["gate"] and finds["down"]


def test_a_label_is_found_as_often_as_is_known_of_it(truth):
    """By how far away it is, whatever the others do."""
    sees = replace(PERFECT, recall=0.0, front={"opening": ((1.5, 0.2), (3.0, 0.7))})
    simulated = detector(truth, sees)
    board = truth.named(GAME)["torpedo_board"]

    def share(away: float) -> float:
        vehicle = looking(FRONT, board @ at(-away, 0.0, 0.0))
        found = [simulated.detect(FRONT, vehicle, t) for t in np.arange(0.0, 60.0, 0.2)]
        assert {d.label for frame in found for d in frame} <= {"opening"}
        return sum(map(len, found)) / (4 * len(found))

    assert share(1.0) == pytest.approx(0.2, abs=0.05)
    assert share(2.0) == pytest.approx(0.7, abs=0.05)
    assert share(3.3) == 0.0


def test_networks_may_find_nothing(truth):
    simulated = detector(truth, replace(GOOD, ghosts=600.0), finds=finds_nothing())
    vehicle = looking(FRONT, truth.named(GAME)["gate"] @ at(-3.0, 0.0, -0.8))
    assert [simulated.detect(FRONT, vehicle, 0.1 * i) for i in range(50)] == [[]] * 50


def test_measured_is_what_the_released_networks_found_in_real_pictures():
    """The table's column `real` in sub_vision/training/README.md: whoever measures again writes it
    there and into QUALITIES."""
    readme = (VISION / "training" / "README.md").read_text()
    networks = Config.load(VISION / "sub_vision/config/models.yaml").networks
    configured = {spec.file.removesuffix(".onnx") for spec in networks}
    table = re.findall(r"^\| `(\w+)` \| (`.*?) \| (\d+)/(\d+) \|", readme, re.MULTILINE)
    most: dict[tuple[str, str], tuple[int, int]] = {}  # how many there were, and were found
    for network, labels, found, there in table:
        camera = "down" if labels.endswith(", down") else "front"
        for label in re.findall(r"`(\w+)`", labels) if network in configured else ():
            most[camera, label] = max(most.get((camera, label), (0, 0)), (int(there), int(found)))
    assert {("front", "gate"), ("front", "red_pole"), ("front", "path")} < set(most)

    measured = QUALITIES["measured"]
    nearer, further = measured.front["opening"]
    there, found = most.pop(("front", "opening"))
    [(within, of, start, end)] = re.findall(
        r"`torp` found (\d+) of (\d+) from ([\d.]+) to ([\d.]+) m", " ".join(readme.split())
    )
    assert (nearer[0], further[0]) == (float(start), pytest.approx(float(end), abs=0.25))
    assert further[1] == pytest.approx(int(within) / int(of), abs=0.01)
    assert nearer[1] == pytest.approx((found - int(within)) / (there - int(of)), abs=0.02)
    for (camera, label), (there, found) in most.items():
        [(_, chance)] = getattr(measured, camera).get(label, [(0.0, measured.recall)])
        if found:
            assert chance == pytest.approx(found / there, abs=0.01), (camera, label)
        else:  # which does not rule out one in as many
            assert chance < 1 / there, (camera, label)


@pytest.mark.parametrize("art", GAME.props["table"]["object_shapes"])
def test_an_objects_box_is_as_large_as_those_that_the_networks_learn(art, monkeypatch):
    """Lying straight: turned, a pill has a shape that no outline here comes near. For what does not
    move sub_vision/training/test/test_boxes.py has the same."""
    monkeypatch.syspath_prepend(str(VISION / "training"))
    props = pytest.importorskip("props")
    [learnt] = [thing for thing in props.table_object(GAME, art).things if thing.label == art]
    [ours] = ON["object"](Placed("object", "", f"{art}.scn", 0, 0, 0, 0, {}), GAME)
    width, height, _ = np.ptp(ours.outline, axis=0)
    assert (width, height) == pytest.approx(tuple(np.ptp(learnt.outline, axis=0)[:2]), rel=0.15)
