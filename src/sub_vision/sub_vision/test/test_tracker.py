"""How tracks come, settle and go, on poles in front of a level camera."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from bench import FOCAL, GAME, MATRIX, SIZE, TEMPLATES

from sub_vision.detection import Detection, View
from sub_vision.frame import Frame
from sub_vision.gate import Gates
from sub_vision.pose import rot_z
from sub_vision.slalom import Poles
from sub_vision.tracker import CONFIRM_SIGHTINGS, FORGET_AFTER, assign

AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
POLE = np.array([3.0, 0.4, -1.2])


@pytest.fixture
def poles():
    return Poles(GAME.props["slalom"], Gates(GAME, TEMPLATES))


def box(at, camera=(0.0, 0.0, -1.1), label="red_pole", off=(0.0, 0.0, 0.0, 0.0)) -> Detection:
    """What a detector draws around a pole with its middle ``at``."""
    x, y, z = np.asarray(at) - camera
    focal, (width, height) = FOCAL["front"] / x, SIZE["front"]
    radius = GAME.props["slalom"]["pole_diameter"] / 2
    edges = np.array([-y - radius, -z - 0.45, -y + radius, -z + 0.45]) * focal + np.tile(
        [width / 2, height / 2], 2
    )
    return Detection(label, 0.8, np.clip(edges + off, 0, [width, height, width, height]))


def see(poles, stamp, *found, camera=(0.0, 0.0, -1.1), yaw=0.0, period=0.1, **options):
    view = View(
        "front",
        stamp,
        rot_z(yaw) @ AHEAD,
        np.array(camera),
        MATRIX["front"],
        np.zeros(5),
        SIZE["front"],
    )
    return poles.process(Frame(view, found, period=period, **options))


def approach(poles, *at, start=0.0, seconds=2.0):
    """Sees poles from 0.4 m/s nearer every 0.1 s."""
    for i in range(int(seconds * 10)):
        camera = (0.04 * i, 0.0, -1.1)
        see(poles, start + 0.1 * i, *(box(p, camera) for p in at), camera=camera)
    return start + 0.1 * i, camera


def test_a_pole_is_where_it_is_seen(poles):
    [measured] = see(poles, 0.0, box(POLE))
    np.testing.assert_allclose(poles.tracks[0].mean[:3], POLE, atol=0.02)
    np.testing.assert_allclose(measured.pose[:3], POLE, atol=0.05)
    assert measured.track == poles.tracks[0].id and measured.detections == (0,)


def test_random_errors_average_away_but_a_lasting_one_does_not(poles):
    rng, sigma = np.random.default_rng(0), []
    for i in range(100):
        see(poles, 0.05 * i, box(POLE, off=rng.normal(size=4) * 4.0), period=0.05)
        sigma.append(np.sqrt(np.diag(poles.tracks[0].covariance())[:3]))
    assert np.abs(poles.tracks[0].mean[:3] - POLE).max() < 0.03
    assert (sigma[-1] > 0.5 * sigma[0]).all() and (sigma[-1] < sigma[0]).all()


def test_a_burst_of_sightings_confirms_nothing(poles):
    for i in range(20):
        see(poles, i / 24, box(POLE), period=1 / 24)
    assert not poles.tracks[0].confirmed


def test_sightings_over_time_and_from_apart_do(poles):
    approach(poles, POLE, seconds=0.9)
    assert not poles.tracks[0].confirmed
    approach(poles, POLE, start=0.9, seconds=0.4)
    assert poles.tracks[0].confirmed


def test_from_one_place_it_takes_longer(poles):
    for i in range(29):
        see(poles, 0.1 * i, box(POLE))
    assert not poles.tracks[0].confirmed
    see(poles, 3.05, box(POLE))
    assert poles.tracks[0].confirmed


def test_a_few_sightings_do_not_confirm_however_far_apart(poles):
    for i in range(CONFIRM_SIGHTINGS - 1):
        see(poles, i, box(POLE, (0.2 * i, 0.0, -1.1)), camera=(0.2 * i, 0.0, -1.1), period=1.0)
    assert not poles.tracks[0].confirmed


def test_what_is_not_confirmed_is_forgotten(poles):
    see(poles, 0.0, box(POLE))
    see(poles, FORGET_AFTER - 0.1, looked_for=())
    assert poles.tracks
    see(poles, FORGET_AFTER + 0.1, looked_for=())
    assert not poles.tracks


def test_what_comes_by_once_a_turn_is_confirmed(poles):
    """In a turn at 1 rad/s a picture of the octagon is found two or three times, and then not for
    six seconds."""
    for start in (0.0, 6.3, 12.6):
        see(poles, start, box(POLE))
        see(poles, start + 0.1, box(POLE))
        for i in range(1, 7):
            see(poles, start + i, yaw=0.9 * i, period=1.0)
    [pole] = poles.tracks
    assert pole.confirmed


def test_an_outlier_moves_nothing(poles):
    stamp, camera = approach(poles, POLE)
    before = poles.tracks[0].mean.copy()
    see(poles, stamp + 0.1, box(POLE + np.array((0.35, 0.1, 0.0)), camera), camera=camera)
    assert len(poles.tracks) == 1
    np.testing.assert_allclose(poles.tracks[0].mean, before, atol=1e-9)


@pytest.mark.parametrize("farther", [1.0, 2.0, 3.0])
def test_a_pole_does_not_go_to_the_one_behind_it(poles, farther):
    """Long unseen and a metre away it may be nearly anywhere in the image, but not that much
    farther on: a red one went to a white one 1.8 m on, and the row with it."""
    stamp, _ = approach(poles, POLE)
    near = np.array([2.0, 0.3, -1.1])
    behind = POLE + farther * (POLE - near) * (1.0, 1.0, 0.0)
    see(poles, stamp + 130.0, box(behind, near, label="white_pole"), camera=near)
    [pole] = [t for t in poles.tracks if t.confirmed]
    np.testing.assert_allclose(pole.mean[:2], POLE[:2], atol=0.05)


def test_a_pole_that_is_seen_elsewhere_for_a_second_is_there(poles):
    """As when the first views misled: it is the same pole, and no second one stays behind."""
    stamp, camera = approach(poles, POLE)
    number, there = poles.tracks[0].id, POLE + np.array((0.35, 0.1, 0.0))
    for i in range(1, 10):
        see(poles, stamp + 0.1 * i, box(there, camera), camera=camera)
    assert [t.id for t in poles.tracks] == [number]
    np.testing.assert_allclose(poles.tracks[0].mean[:3], there, atol=0.05)


def test_two_tracks_of_one_pole_become_the_older(poles):
    stamp, camera = approach(poles, POLE, POLE + np.array((0.0, 0.8, 0.0)))
    first, second = poles.tracks
    # They were taken for two until they came together
    first.estimates[0].mean[:3] = second.mean[:3] + np.array((0.15, 0.1, 0.0))
    for i in range(1, 7):
        see(poles, stamp + 0.1 * i, box(second.mean[:3], camera), camera=camera, looked_for=())
    assert [t.id for t in poles.tracks] == [first.id]
    np.testing.assert_allclose(first.mean, second.mean, atol=0.05)


def test_of_two_tracks_the_one_that_is_to_be_kept_stays(poles):
    stamp, camera = approach(poles, POLE, POLE + np.array((0.0, 0.8, 0.0)))
    first, second = poles.tracks
    second.kept = True
    second.estimates[0].mean[:3] = first.mean[:3] + np.array((0.15, 0.1, 0.0))
    for i in range(1, 7):
        see(poles, stamp + 0.1 * i, box(first.mean[:3], camera), camera=camera, looked_for=())
    assert poles.tracks == [second]
    np.testing.assert_allclose(first.mean, second.mean, atol=0.05)


def test_two_poles_in_one_image_keep_apart(poles):
    others = [
        POLE + np.array((0.0, 1.0, 0.0)),
        POLE + np.array((2.0, 0.6, 0.0)),
        POLE + np.array((0.1, -1.4, 0.05)),
    ]
    approach(poles, POLE, *others)
    assert len(poles.tracks) == 4 and all(t.confirmed and t.times_seen == 20 for t in poles.tracks)
    for at in (POLE, *others):
        assert min(np.linalg.norm(t.mean[:3] - at) for t in poles.tracks) < 0.05


def test_a_colour_seen_from_afar_counts_for_less(poles):
    votes = []
    for away in (3.0, 9.0):
        tracker = Poles(GAME.props["slalom"], Gates(GAME, TEMPLATES))
        for i in range(8):
            see(tracker, 0.1 * i, box((away, 0.4, -1.2)))
        votes.append(tracker.tracks[0].votes["red_pole"])
    assert votes[1] == pytest.approx(votes[0] * 4.0 / 9.0, rel=0.02)


def test_a_seldom_sighting_counts_for_more(poles):
    """By frames alone it took a weak network half a minute to say what it had found, though it never
    said anything else."""
    for i in range(8):
        see(poles, 1.5 * i, box(POLE))
    [track] = poles.tracks
    assert track.reading(6.0) == "red_pole"
    seldom = track.votes["red_pole"]
    for i in range(1, 11):  # and for a second all the time
        see(poles, 10.5 + 0.1 * i, box(POLE))
    assert track.votes["red_pole"] - seldom == pytest.approx(10 * 0.4 * 0.8, rel=0.05)
    # No single one decides anything, however sure the network is of it
    see(poles, 20.0, replace(box(POLE, label="white_pole"), score=0.95))
    assert 2.0 < track.votes["white_pole"] < 3.0


def test_a_curved_lens_sees_less_than_its_corners_do():
    """What is expected beyond the middle of the image's sides is not missed."""
    lens = np.array([-0.25, 0.06, 0.0, 0.0, 0.0])
    curved = View("front", 0.0, AHEAD, np.zeros(3), MATRIX["front"], lens, SIZE["front"])
    x1, y1, x2, y2 = Frame(curved, []).bounds
    rays = np.array([(x1, 0, 1), (x2, 0, 1), (0, y1, 1), (0, y2, 1), (x1, y1, 1), (x2, y2, 1)])
    still = np.zeros(3)
    pixels = cv2.projectPoints(rays, still, still, curved.matrix, curved.distortion)[0][:, 0]
    assert (pixels > 0.0).all() and (pixels < SIZE["front"]).all()
    assert pixels[0, 0] < 10.0 and pixels[3, 1] > SIZE["front"][1] - 10.0


def test_the_colour_is_voted_on(poles):
    for i in range(20):
        label = "white_pole" if i % 5 == 0 else "red_pole"
        see(poles, 0.1 * i, box(POLE, label=label))
        if i == 1:
            assert poles.tracks[0].reading(0.5) is None
    assert poles.tracks[0].reading(0.5) == "red_pole"


def test_a_pole_cut_by_the_image_still_tells_where_it_is(poles):
    """Its upper end is out of the image, its width is not."""
    near = np.array([1.1, 0.1, -0.95])
    assert box(near).box[1] == 0.0
    see(poles, 0.0, box(near))
    [track] = poles.tracks
    assert np.linalg.norm(track.mean[:3] - near) < 0.15
    assert track.covariance()[0, 0] > 0.05**2
    # From the side the two rays cross, however little each says of the distance
    side = (0.1, 0.8, -1.1)
    see(poles, 1.0, box(near, side), camera=side)
    assert abs(track.mean[0] - near[0]) < 0.05


@pytest.mark.parametrize("seed", range(4))
def test_a_pole_that_passes_behind_a_gates_leg_is_still_there(seed):
    """For a moment it is in line with a part of the gate, which is all that a leg taken for a pole
    ever is."""
    gates, rng = Gates(GAME, TEMPLATES), np.random.default_rng(seed)
    poles, gate = Poles(GAME.props["slalom"], gates), np.array([4.0, 0.0, -0.3, 0.0])
    leg = np.array([4.0, GAME.gate_keypoints["lower_left"][1], -1.0])
    behind, numbers = np.array([6.5, 1.9, -1.2]), set()
    for i in range(40):
        camera = (0.02 * i, 1.6 - 0.07 * i, -1.1)
        view = View(
            "front", 0.1 * i, AHEAD, np.array(camera), MATRIX["front"], np.zeros(5), SIZE["front"]
        )
        seen = (gates.keypoints + gate[:3] - camera) @ AHEAD
        points = seen[:, :2] / seen[:, 2:] * FOCAL["front"] + np.array(SIZE["front"]) / 2
        ends = np.array([*points.min(axis=0), *points.max(axis=0)])
        found = [Detection("gate", 0.9, ends, np.c_[points, np.ones(12)])] if i > 8 else []
        frame = Frame(
            view, [*found, *(box(p, camera, off=rng.normal(size=4) * 5.0) for p in (behind, leg))]
        )
        gates.process(frame)
        poles.process(frame)
        numbers |= {t.id for t in poles.tracks if np.hypot(*(t.mean - (*behind, 0))[:2]) < 0.5}
    [pole] = poles.tracks
    assert numbers == {pole.id} and np.hypot(*(pole.mean[:3] - behind)[:2]) < 0.15


def test_views_while_turning_say_less(poles):
    see(poles, 0.0, box(POLE))
    still = poles.tracks[0].covariance()
    turning = Poles(GAME.props["slalom"], Gates(GAME, TEMPLATES))
    see(turning, 0.0, box(POLE), turning=2.0)
    assert (np.diag(turning.tracks[0].covariance())[1:3] > 1.5 * np.diag(still)[1:3]).all()


def test_after_a_long_way_its_name_tells_which_pole_it_is(poles):
    """Odometry has drifted by about as much as they stand apart: the white one is where the red one
    was."""

    x, y, z = POLE

    def approached(start, aside):
        for i in range(20):
            camera = (0.04 * i, 0.0, -1.1)
            red = box((x, y + aside, z), camera)
            white = box((x, y + aside + 1.5, z), camera, "white_pole")
            see(poles, start + 0.1 * i, red, white, camera=camera)

    approached(0.0, 0.0)
    red, white = sorted(poles.tracks, key=lambda track: track.votes["white_pole"])
    approached(900.0, -1.4)
    assert abs(red.mean[1] - y + 1.4) < 0.1 and abs(white.mean[1] - y - 0.1) < 0.1
    assert poles.tracks == [red, white] and not red.votes["white_pole"]


def test_all_find_a_box_though_two_are_nearest_to_one():
    """The second, which has to take the other, and whatever fits less well than it does."""

    def at(*middles) -> Frame:
        boxes = [np.array([x - 10.0, 400.0, x + 10.0, 600.0]) for x in middles]
        view = View("front", 0.0, AHEAD, np.zeros(3), MATRIX["front"], np.zeros(5), SIZE["front"])
        return Frame(view, [Detection("red_pole", 0.8, box) for box in boxes])

    expected, seen = at(900.0, 1000.0, 1500.0), at(905.0, 890.0, 1385.0)
    possible = np.ones((3, 3), dtype=bool)
    pairs = assign(expected.edges, np.full((3, 4), 40.0**2), possible, seen, np.arange(3))
    assert sorted(pairs) == [(0, 0), (1, 1), (2, 2)]


@pytest.mark.parametrize("seconds", [500.0, 900.0])
def test_after_a_long_way_a_lone_pole_is_the_one_of_its_name(poles, seconds):
    """Only the white one is in view, nearly where the red one was."""
    x, y, z = POLE
    white = np.array([x, y + 1.5, z])
    for i in range(20):
        camera = (0.04 * i, 0.0, -1.1)
        see(poles, 0.1 * i, box(POLE, camera), box(white, camera, "white_pole"), camera=camera)
    red, other = sorted(poles.tracks, key=lambda track: track.votes["white_pole"])
    for i in range(20):
        camera = (0.04 * i, 0.0, -1.1)
        moved = box(white - (0.0, 1.4, 0.0), camera, "white_pole")
        see(poles, seconds + 0.1 * i, moved, camera=camera)
    assert abs(red.mean[1] - y) < 0.05 and abs(other.mean[1] - y - 0.1) < 0.1


def test_what_is_not_seen_drifts(poles):
    stamp, _ = approach(poles, POLE)
    track = poles.tracks[0]
    now, later = (
        np.sqrt(np.diag(track.covariance(track.moment.later(stamp + seconds))))
        for seconds in (0.0, 300.0)
    )
    assert (later[:3] > now[:3] + 0.05).all() and 0.15 < later[0] < 0.5


def test_a_full_house_keeps_the_best_known(poles):
    poles.most = 3
    stamp, _ = approach(poles, POLE)
    poles.tracks[0].kept = True
    far = [np.array([5.0, y, -1.2]) for y in (-1.5, 0.0, 1.5, 2.5)]
    for i in range(3):
        see(poles, stamp + 1.0 + i, *(box(p) for p in far))
    assert len(poles.tracks) == 3 and poles.tracks[0].kept


def test_nothing_is_nearer_than_the_camera_or_out_of_the_water(poles):
    see(poles, 0.0, box((3.0, 0.0, 0.4)))  # its mirror image on the surface
    see(poles, 0.1, box((30.0, 0.0, -1.2)))
    assert not poles.tracks
