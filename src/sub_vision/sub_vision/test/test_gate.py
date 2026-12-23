import cv2
import numpy as np
import pytest
from bench import FOCAL, GAME, MATRIX, SIZE, TEMPLATES

from sub_vision.detection import CORNERS, KEYPOINTS, Detection, View
from sub_vision.frame import Frame
from sub_vision.gate import Gates
from sub_vision.pose import rot_z

AHEAD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
GATE = np.array([5.0, 0.3, -0.3, 0.2])


@pytest.fixture
def gates():
    return Gates(GAME, TEMPLATES)


def view(stamp=0.0, at=(1.0, 0.0, -1.0), yaw=0.0) -> View:
    return View(
        "front",
        stamp,
        rot_z(yaw) @ AHEAD,
        np.array(at),
        MATRIX["front"],
        np.zeros(5),
        SIZE["front"],
    )


def pixels(points, seen_from: View, gate=GATE) -> np.ndarray:
    there = (points @ rot_z(gate[3]).T + gate[:3] - seen_from.position) @ seen_from.rotation
    return there[:, :2] / there[:, 2:] * FOCAL["front"] + np.array(SIZE["front"]) / 2


def detection(keypoints, scores=1.0) -> Detection:
    box = np.array([*keypoints.min(axis=0), *keypoints.max(axis=0)])
    return Detection("gate", 0.9, box, np.column_stack([keypoints, np.broadcast_to(scores, 12)]))


def look(gates, frames, found, image=None):
    """Through frames 0.2 s apart, moving a little."""
    for i in range(frames):
        seen_from = view(0.2 * i, (1.0 + 0.05 * i, 0.0, -1.0))
        gates.process(
            Frame(
                seen_from, found(seen_from), None if image is None else image(seen_from), period=0.2
            )
        )


def test_the_pictures_are_where_they_were_measured(gates):
    """With the survey role on the left."""
    things = [t for t in gates._front[None].things if t.votes == "SURVEY"]
    middles = {t.label: t.outline.mean(axis=0) for t in things}
    measured = {
        "compass": (0.783, -0.094),
        "hammer_and_wrench": (0.655, -0.225),
        "sos": (-0.803, -0.229),
        "buoy": (-0.938, -0.099),
    }
    assert set(middles) == set(measured)
    for art, at in measured.items():
        np.testing.assert_allclose(middles[art], [0.0, *at], atol=0.004)


def test_keypoints_place_the_gate(gates):
    look(gates, 3, lambda v: [detection(pixels(gates.keypoints, v))])
    [track] = gates.tracks
    np.testing.assert_allclose(track.mean, GATE, atol=1e-3)


@pytest.mark.parametrize("yaw", [0.1, 0.8, -0.8])
def test_a_box_places_it_roughly(gates, yaw):
    gate = np.array([*GATE[:3], yaw])
    look(
        gates,
        3,
        lambda v: [Detection("gate", 0.9, detection(pixels(gates.keypoints, v, gate)).box)],
    )
    [track] = gates.tracks
    off = track.mean - gate
    assert np.hypot(*off[:2]) < 0.3 and abs(off[3]) < 0.3
    assert track.covariance(0.4)[3, 3] > 0.05**2


def test_a_box_does_not_say_which_way_the_gate_is_turned():
    """At which of its corners the upper and the lower edge are depends on that. They were taken to
    be where the likelier way has them: the other fitted worse for it and was dropped, and a third
    of such gates were turned the wrong way and sure of it."""
    rng, off = np.random.default_rng(1), []
    for _ in range(16):
        gates, gate = Gates(GAME, TEMPLATES), np.array([*GATE[:3], rng.uniform(-0.6, 0.6)])
        aside, turned = rng.uniform(-2.0, 2.0), rng.choice((-0.4, 0.0, 0.4))
        lasting = rng.normal(0, 2.0, 4)
        for i in range(24):
            now = view(0.2 * i, (-5.0 + 0.3 * i, aside * (1.0 - i / 30.0), -1.0), turned)
            box = detection(pixels(gates.keypoints, now, gate)).box + lasting + rng.normal(0, 2, 4)
            box = np.clip(box, 0.0, np.tile(SIZE["front"], 2))
            gates.process(Frame(now, [Detection("gate", 0.9, box)], period=0.2))
        for track in gates.tracks:
            error = np.remainder(track.mean[3] - gate[3] + np.pi, 2.0 * np.pi) - np.pi
            off.append(abs(error) / np.sqrt(track.covariance(track.stamp)[3, 3]))
    assert len(off) >= 12 and max(off) < 3.0


@pytest.mark.parametrize(
    "visible, enough",
    [
        (("upper_left", "lower_left"), False),  # it may be turned any way about a leg
        (("upper_left", "upper_right"), True),
        (("upper_left", "lower_left", "left_panel_lower_right"), True),
        (tuple(f"right_panel_{corner}" for corner in CORNERS), True),
    ],
    ids=["a leg", "the bar", "a leg and a corner", "a panel"],
)
def test_how_few_keypoints_place_it(gates, visible, enough):
    rng, scores = np.random.default_rng(0), [0.1 + 0.8 * (k in visible) for k in KEYPOINTS["gate"]]
    look(
        gates,
        12,
        lambda v: [detection(pixels(gates.keypoints, v) + rng.normal(0, 2, (12, 2)), scores)],
    )
    assert len(gates.tracks) == enough
    for track in gates.tracks:
        off = track.mean - GATE
        assert np.hypot(*off[:2]) < 0.15 and abs(off[3]) < np.radians(6.0)


def test_keypoints_that_do_not_make_a_gate_are_refused(gates):
    """Off by 4% of its width, as the worst fits of the released model; the good ones are within
    1.8%."""
    rng, first = np.random.default_rng(0), view()
    width = np.ptp(pixels(gates.keypoints, first)[:, 0])
    for share, taken in ((0.04, False), (0.008, True)):
        for _ in range(10):
            gates = Gates(GAME, TEMPLATES)
            off = pixels(gates.keypoints, first) + rng.normal(
                size=(12, 2)
            ) * share * width / np.sqrt(2.0)
            gates.process(Frame(first, [detection(off)]))
            assert bool(gates.tracks) == taken


def painted(gates, left, right):
    """An image with these roles' pictures on the panels."""
    art = {name: cv2.imread(str(TEMPLATES / f"gate_{name}.png")) for name in ("survey", "search")}

    def image(seen_from: View) -> np.ndarray:
        frame = np.full((1080, 1920, 3), 60, np.uint8)
        for name, side in ((left, "left"), (right, "right")):
            if name is not None:
                square = np.float32([[0, 0], [96, 0], [96, 96], [0, 96]])
                warp = cv2.getPerspectiveTransform(
                    square, np.float32(pixels(gates.panels[side], seen_from))
                )
                cv2.warpPerspective(
                    art[name], warp, (1920, 1080), frame, borderMode=cv2.BORDER_TRANSPARENT
                )
        return frame

    return image


@pytest.mark.parametrize(("left", "right"), [("survey", "search"), ("search", "survey")])
def test_reads_the_roles_off_the_panels(gates, left, right):
    look(gates, 6, lambda v: [detection(pixels(gates.keypoints, v))], painted(gates, left, right))
    assert gates.roles_on(gates.tracks[0]) == {"left": left.upper(), "right": right.upper()}


def test_blank_panels_name_no_role(gates):
    look(gates, 40, lambda v: [detection(pixels(gates.keypoints, v))], painted(gates, None, None))
    assert gates.tracks[0].confirmed and gates.roles_on(gates.tracks[0]) == {}


def test_the_labels_of_pictures_name_the_roles_too(gates):
    survey_right = [t for t in gates._front[None].things if t.votes == "SEARCH"]

    def found(seen_from: View) -> list[Detection]:
        boxes = [(t.label, pixels(t.outline, seen_from)) for t in survey_right]
        return [
            Detection(label, 0.9, np.array([*p.min(axis=0), *p.max(axis=0)])) for label, p in boxes
        ]

    look(gates, 8, found)
    np.testing.assert_allclose(gates.tracks[0].mean, GATE, atol=0.02)
    assert gates.roles_on(gates.tracks[0]) == {"left": "SEARCH", "right": "SURVEY"}


def behind(gates, front_layout) -> np.ndarray:
    """Its keypoints as they are named from behind, where left is right. The model may still draw
    the panels where they are from the front."""
    mirrored = gates.keypoints * (1.0, -1.0, 1.0)
    if not front_layout:
        mirrored[4:, 1] -= 0.152
    return mirrored


LAYOUTS = pytest.mark.parametrize(
    "front_layout", [True, False], ids=["as from the front", "where they are"]
)


@LAYOUTS
def test_from_behind_it_is_the_same_gate(gates, front_layout):
    look(gates, 3, lambda v: [detection(pixels(gates.keypoints, v))])
    for i in range(8):
        back = view(20.0 + 0.2 * i, (9.0 - 0.05 * i, 0.6, -1.0), np.pi)
        found = [detection(pixels(behind(gates, front_layout), back))]
        gates.process(Frame(back, found, np.zeros((1080, 1920, 3), np.uint8)))
    [track] = gates.tracks
    assert track.times_seen == 11 and not track.votes.keys() & GAME.roles.keys()
    np.testing.assert_allclose(track.mean, GATE, atol=0.02)


@LAYOUTS
def test_right_behind_it_the_panels_alone_say_nothing(gates, front_layout):
    """They would fit it as well a step aside, where it is not, nor what was read off it void."""
    look(
        gates,
        8,
        lambda v: [detection(pixels(gates.keypoints, v))],
        painted(gates, "survey", "search"),
    )
    [track] = gates.tracks
    known = track.covariance(20.0), dict(track.votes)
    for i in range(8):
        back = view(20.0 + 0.2 * i, (6.6 - 0.05 * i, 0.6, -0.8), np.pi + GATE[3])
        found = detection(pixels(behind(gates, front_layout), back))
        assert (found.keypoints[:4, 0] < 0).sum() + (found.keypoints[:4, 0] > 1920).sum() == 4
        gates.process(Frame(back, [found]))
    np.testing.assert_allclose(track.mean, GATE, atol=0.02)
    np.testing.assert_allclose(track.covariance(20.0), known[0])
    assert dict(track.votes) == known[1] and gates.roles_on(track)["left"] == "SURVEY"


def test_one_first_seen_from_behind_leads_away_from_the_start(gates):
    """After passing it blind."""
    mirrored = gates.keypoints * (1.0, -1.0, 1.0)
    for i in range(4):
        back = view(0.2 * i, (9.0 - 0.05 * i, 0.6, -1.0), np.pi)
        gates.process(Frame(back, [detection(pixels(mirrored, back))]))
    np.testing.assert_allclose(gates.tracks[0].mean, GATE, atol=0.02)


def test_one_with_its_back_to_the_start_is_tracked_as_it_is_approached(gates):
    """From across the pool: left is right, and no picture tells a side."""
    gates.start = np.array([-9.0, 0.0, 0.0, 0.0])
    panels = np.repeat([[0.0], [0.152], [0.152]], 4, axis=0) * (0.0, 1.0, 0.0)
    look(
        gates,
        8,
        lambda v: [detection(pixels(gates.keypoints + panels, v))],
        painted(gates, None, None),
    )
    [track] = gates.tracks
    assert track.times_seen == 8 and gates.roles_on(track) == {}
    np.testing.assert_allclose(track.mean, GATE, atol=0.02)


@pytest.mark.parametrize("sideways", [(0.0, 0.0), (0.062, 0.09), (0.09, -0.09), (-0.08, -0.05)])
def test_the_panels_hang_where_the_crew_hung_them(gates, sideways):
    """In 2026 they were 0.78 m to either side, not where the drawing has them. The outer corners
    tell where the gate is, and once these are out of view the panels do not take it along."""
    hung = gates.keypoints + np.repeat([(0.0, 0.0, 0.0), *((0, y, 0) for y in sideways)], 4, axis=0)
    rng = np.random.default_rng(1)

    def found(v: View) -> list[Detection]:
        return [detection(pixels(hung, v) + rng.normal(0, 2.0, (12, 2)))]

    look(gates, 12, found)
    [track] = gates.tracks
    off = track.mean - GATE
    assert np.hypot(*off[:2]) < 0.05 and abs(off[3]) < np.radians(2.0)
    for i in range(10):
        near = view(3.0 + 0.2 * i, (3.2 + 0.05 * i, 0.3, -0.7))
        gates.process(Frame(near, found(near), period=0.2))
        assert not gates.tracks[0].disputes
    assert track.times_seen == 22 and np.hypot(*(track.mean - GATE)[:2]) < 0.05


@pytest.mark.parametrize("before, after", [(3.12, -3.12), (-3.12, 3.12), (0.02, -0.02)])
def test_half_a_turn_is_the_same_from_either_side(gates, before, after):
    """Lost from sight at one yaw it is found again at the other, a little on."""
    there = np.array([-4.0 if abs(before) > 1.0 else 4.0, 0.3, -0.3])
    towards = 0.0 if there[0] > 0.0 else np.pi
    for i in range(6):
        seen_from = view(0.2 * i, (0.0, 0.05 * i, -1.0), towards)
        gate = np.array([*there[:3], before])
        gates.process(Frame(seen_from, [detection(pixels(gates.keypoints, seen_from, gate))]))
    [track] = gates.tracks
    gate, seen_from = np.array([*there[:3], after]), view(2.0, (0.0, 0.3, -1.0), towards)
    frame = Frame(seen_from, [detection(pixels(gates.keypoints, seen_from, gate))])
    seen = gates.sighting(frame, gate, [(0, gates.features(track, frame), 0)])
    assert track.update([seen], frame, gates, np.inf, [gate]) is not None
    off = track.mean - gate
    assert np.hypot(*off[:2]) < 0.03 and abs(np.remainder(off[3] + 1.0, 2.0 * np.pi) - 1.0) < 0.04


def test_whole_gates_speak_louder_than_a_picture_that_still_fits(gates):
    """One was placed wrongly, turned by 45 degrees, and a picture seen now and then where that has
    it kept it there."""
    look(gates, 8, lambda v: [detection(pixels(gates.keypoints, v))])
    [track] = gates.tracks
    wrong = GATE + np.array([-0.6, 0.4, 0.0, 0.8])
    track.estimates[0].mean[:] = wrong
    [compass] = [t for t in gates._front["SURVEY"].things[:3] if t.label == "compass"]
    for i in range(16):
        now = view(3.0 + 0.2 * i, (1.4 + 0.03 * i, 0.0, -1.0))
        found = [detection(pixels(gates.keypoints, now))]
        if i % 2:
            box = pixels(compass.outline, now, wrong)
            found = [Detection("compass", 0.9, np.array([*box.min(axis=0), *box.max(axis=0)]))]
        gates.process(Frame(now, found, period=0.2))
    assert gates.tracks == [track]
    np.testing.assert_allclose(track.mean, GATE, atol=0.03)


@pytest.mark.parametrize("times", [1.0, 2.5])
def test_how_bad_the_keypoints_are_is_learned(times):
    """In murky water, and from gates that are too bad to start from. A few keypoints seen while
    passing it made a gate that was 0.7 m off for the rest of the run, and sure of it."""
    gates, assumed = Gates(GAME, TEMPLATES), Gates(GAME, TEMPLATES).keypoint_px
    rng, focal = np.random.default_rng(0), FOCAL["front"]
    for i in range(40):
        gates.tracks.clear()  # else what fits would be taken for that, and is not looked at
        now = view(0.2 * i, (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), -1.0))
        sigma = times * assumed(float(np.linalg.norm(GATE[:3] - now.position)), focal)
        points = pixels(gates.keypoints, now) + rng.normal(0, sigma, (12, 2))
        gates.process(Frame(now, [detection(points)], period=0.2))
    learned = gates.keypoint_px(4.0, focal) / assumed(4.0, focal)
    assert learned == pytest.approx(times, rel=0.2)
    # Once there is a gate, only those come by that do not fit it
    gates.tracks.clear()
    look(gates, 8, lambda v: [detection(pixels(gates.keypoints, v))])
    [track] = gates.tracks
    assert track.confirmed
    before = gates.keypoint_px(4.0, focal)
    for i in range(10):
        now = view(track.stamp + 0.2 * (i + 1), (1.0, 0.0, -1.0))
        points = pixels(gates.keypoints, now) + rng.normal(0, 60.0, (12, 2))
        gates.process(Frame(now, [detection(points)], period=0.2))
    assert gates.keypoint_px(4.0, focal) == before


def test_one_side_alone_does_not_say_which_way_it_is_turned(gates):
    """The true way was dropped where its errors were just over what is allowed and the mirrored
    one's just under it: the gate was up to 90 degrees off, and sure of it."""
    rng, off = np.random.default_rng(0), []
    for i in range(250):
        gates = Gates(GAME, TEMPLATES)
        gate = np.array([*GATE[:3], rng.uniform(-0.8, 0.8)])
        at = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), -0.9])
        aside = 0.6 if i % 2 else -0.6  # half of it is out of the image
        now = view(0.0, at, np.arctan2(gate[1] - at[1], gate[0] - at[0]) + aside)
        points = pixels(gates.keypoints, now, gate)
        points += rng.normal(0, 0.012 * np.ptp(points[:, 0]), (12, 2))
        inside = (points > 0.0).all(axis=1) & (points < SIZE["front"]).all(axis=1)
        gates.process(Frame(now, [detection(points, 0.1 + 0.8 * inside)]))
        for track in gates.tracks:
            error = track.mean - gate
            off.append(error @ np.linalg.solve(track.covariance(0.0), error) / len(error))
    assert len(off) > 80 and np.mean(off) < 2.0


def seen_as(thing, seen_from: View) -> Detection:
    box = pixels(thing.outline, seen_from)
    return Detection(thing.label, 0.9, np.array([*box.min(axis=0), *box.max(axis=0)]))


@pytest.mark.parametrize("seed", range(4))
def test_a_new_one_is_not_forgotten_for_gates_that_are_read_badly(gates, seed):
    """They spoke against it but were too bad to start from, and the next picture was taken for the
    one on the other panel: the gate was 1.6 m aside and its roles the wrong way round."""
    rng = np.random.default_rng(seed)
    pictures = {t.label: t for t in gates._front["SURVEY"].things[1:] if t.votes == "SURVEY"}
    for i in range(10):
        now = view(0.15 * i, (-1.3 + 0.02 * i, 0.0, -1.0), -0.25)
        noise = 1.0 if i < 2 else 10.0
        found = [detection(pixels(gates.keypoints, now) + rng.normal(0, noise, (12, 2)))]
        if i > 6:
            found = [seen_as(pictures["compass"], now)]
        gates.process(Frame(now, found, period=0.15))
        [track] = gates.tracks
        assert track.id == 1 and (i > 6 or not track.confirmed)
        np.testing.assert_allclose(track.mean, GATE, atol=0.15)
        assert track.votes["SEARCH"] == 0.0


def test_a_picture_is_on_either_panel_until_the_gate_is_known(gates):
    look(gates, 2, lambda v: [detection(pixels(gates.keypoints, v))])
    [track] = gates.tracks
    pictures = {t.label: t for t in gates._front["SURVEY"].things[1:] if t.votes == "SURVEY"}
    for names, sigma, taken in (
        (("compass",), 1.0, False),
        (("compass", "buoy"), 1.0, True),
        (("compass",), 0.2, True),
    ):
        now, seen = view(track.stamp + 0.2), track.times_seen
        track.estimates[0].covariance[:2, :2] += np.eye(2) * sigma**2
        gates.process(Frame(now, [seen_as(pictures[name], now) for name in names], period=0.2))
        assert track.times_seen == seen + taken
    np.testing.assert_allclose(track.mean, GATE, atol=0.05)


def test_its_posts_are_told_from_what_stands_behind(gates):
    look(gates, 5, lambda v: [detection(pixels(gates.keypoints, v))])
    here = view(1.0, (1.2, 0.0, -1.0))

    def ends(y, top, bottom, behind=0.0) -> np.ndarray:
        """As seen from here, of something upright in the gate's frame."""
        points = np.array([(behind, y, top), (behind, y, bottom)])
        return points @ rot_z(GATE[3]).T + GATE[:3] - here.position

    leg = GAME.gate_keypoints["lower_left"][1]
    parts = [
        ends(0.0, 0.0, -0.63),
        ends(leg, 0.0, -1.55),
        ends(-leg, -0.15, -0.77),
        ends(leg, -0.77, -1.4),
        ends(0.05, -0.02, -0.5),
    ]
    # A slalom's red pole right behind the divider, and beside a leg; a longer thing in the
    # divider's place
    others = [ends(0.0, -0.45, -1.35, 2.0), ends(leg - 0.4, -0.45, -1.35), ends(0.0, 0.0, -1.5)]
    found = gates.posts_among(here.position[None], np.array(parts + others))
    assert found.tolist() == [True] * len(parts) + [False] * len(others)
