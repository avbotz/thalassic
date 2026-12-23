"""What is drawn is where the labels say, in detection.py's order, and sub_vision's own fit finds
the props from it."""

import math
from dataclasses import replace

import cv2
import dataset
import numpy as np
import pool
import props
import pytest
import render
import synth

from sub_description.game import Game
from sub_vision.detection import CORNERS, KEYPOINTS, LABELS
from sub_vision.perception import GATE_AHEAD
from sub_vision.pose import Camera, fit, wrap

GAME = Game.from_file(props.GAME)
CLEAR = render.Water(*(np.full(3, v) for v in (0.05, 0.05, 0.1, 0.05)))
EYE = render.Camera(np.ones(3), saturation=1.0, blur=0.0, noise=0.0)


def pool_with(*placed: props.Prop, water=CLEAR) -> pool.World:
    made = pool.World((20.0, 16.0, 2.15), list(placed), water, np.array([0.3, 0.1]), 0.5, 0.4)
    return made.build(np.random.default_rng(1))


def seen(made: pool.World, view):
    canvas = made.see(view)
    image = EYE.develop(canvas.light)
    return image, synth.label(made, canvas, image)


def the(labels, name):
    [found] = [x for x in labels if x.label == name]
    return found


def rng():
    return np.random.default_rng(0)


# Name, the prop, where it is, where the camera is: x, y, z, yaw, pitch
VIEWS = [
    (
        "gate",
        lambda: props.gate(GAME, "SURVEY", rng(), (0.7178, -0.8695)),
        (8, 8, -0.2, 0.1),
        (4.0, 8.5, -0.8, 0.0, 0.02),
    ),
    (
        "torpedo_board",
        lambda: props.torpedo_board(GAME, "v2", rng()),
        (8, 8, -1.2, -0.2),
        (6.4, 7.8, -1.1, 0.05, 0.0),
    ),
    (
        "compass",
        lambda: props.hung_picture(GAME, "compass"),
        (8, 8, -0.21, 0.3),
        (6.8, 7.7, -0.4, 0.2, 0.0),
    ),
]


@pytest.mark.parametrize("name, make, at, eye", VIEWS)
def test_fit_finds_the_prop_from_its_labels(name, make, at, eye):
    prop = make()
    *position, yaw, pitch = eye
    view = synth.view_from("front", position, yaw, pitch, 0.02)
    _, labels = seen(pool_with(prop.at(*at)), view)
    label = the(labels, name)
    points = next(t for t in prop.things if t.label == name).keypoints
    there = label.keypoints[:, 2] > 0
    assert there.sum() >= 4
    rays = cv2.undistortPoints(label.keypoints[there, None, :2], view.matrix, view.distortion)[:, 0]
    found = fit(points[there], rays, Camera(view.rotation, view.position, view.matrix[0, 0]), 1.0)
    assert found.rms_px < 0.1
    np.testing.assert_allclose(found.state[:3], at[:3], atol=0.01)
    assert abs(wrap(found.state[3] - at[3])) < 0.01


def test_the_picture_is_where_its_corners_are():
    """The board, cut out of the picture by its label and laid flat, is the simulator's texture
    again."""
    view = synth.view_from("front", (6.6, 7.7, -1.0), 0.15, 0.1, 0.05)
    board = props.torpedo_board(GAME, "v1", rng()).at(8, 8, -1.2, -0.3)
    image, labels = seen(pool_with(board), view)
    corners = the(labels, "torpedo_board").keypoints[:, :2].astype(np.float32) - 0.5
    flat = np.float32([(0, 0), (255, 0), (255, 255), (0, 255)])
    cut = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, flat), (256, 256))
    texture = props.textures()["board v1"]
    wanted = cv2.resize(texture.levels[0], (256, 256), interpolation=cv2.INTER_AREA)
    inside = np.s_[12:-12, 12:-12, 0]  # through the openings one sees the pool
    solid = cv2.resize(texture.opaque[0], (256, 256))[inside[:2]] > 250
    likeness = np.corrcoef(cut[inside][solid], wanted[inside][solid])[0, 1]
    assert likeness > 0.9
    shifted = np.roll(cut, 6, axis=1)
    assert np.corrcoef(shifted[inside][solid], wanted[inside][solid])[0, 1] < likeness - 0.1


def overlap(a, b) -> float:
    both = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0.0, None).prod()
    return both / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - both)


@pytest.mark.parametrize("art", ["blood", "fire", "plug", "pill"])
def test_a_box_is_around_what_is_printed_however_that_is_turned(art):
    """Not around the corners of the upright rectangle that it fits into: of a drop that lies at 45
    degrees those are half as far apart again."""
    made = (
        props.bins(GAME, rng(), 1.0) if art in GAME.art["bins"] else props.table_object(GAME, art)
    )
    thing = next(t for t in made.at(8, 8, -1.6, 0.0).things if t.label == art)
    square, look = thing.keypoints, f"bin {art}" if art in GAME.art["bins"] else art
    picture = props.textures()[look].levels[0].astype(int)
    printed = (np.ptp(picture, axis=2) > 24) | (picture.min(axis=2) < 215)
    size = len(picture)
    shape = GAME.props["table"]["object_shapes"].get(art)
    share = props.OBJECT_ART[shape] if shape else 0.94
    away = np.abs(np.mgrid[:size, :size] - size / 2).max(axis=0)
    printed[away > (share / 2 + 0.01) * size] = False  # its frame
    for yaw in (0.0, 0.8, 2.1, 3.9):
        x, y, z = square.mean(axis=0)
        view = synth.view_from("down", (x, y, z + 0.7), yaw)
        canvas = render.Canvas(view, CLEAR)
        corners = canvas.pixels((square - view.position) @ view.rotation).astype(np.float32)
        flat = np.float32([(0, 0), (size, 0), (size, size), (0, size)])
        there = cv2.perspectiveTransform(
            np.argwhere(printed)[None, :, ::-1].astype(np.float32),
            cv2.getPerspectiveTransform(flat, corners),
        )[0]
        ours = canvas.pixels((thing.outline - view.position) @ view.rotation)
        real, ours = (np.r_[p.min(axis=0), p.max(axis=0)] for p in (there, ours))
        assert overlap(real, ours) > 0.95


def test_the_legs_of_the_gate_tell_its_front_from_its_back():
    """In most waters: red is above on the right as one comes from the start (handbook p. 45), and
    that must be more than a shade of black."""
    told = []
    for seed in range(6):
        chance = np.random.default_rng((8, seed))
        made = pool_with(
            props.gate(GAME, "SURVEY", chance).at(8, 8, -0.2, 0.0), water=synth.water(chance)
        )
        view = synth.view_from("front", (5.0, 8.0, -0.9), 0.0)
        image = synth.camera(chance, "cold", chance).develop(made.see(view).light).astype(int)
        for y, red_above in ((1.468, False), (-1.468, True)):
            above, below = (
                view.matrix @ ((np.array([8.0, 8.0 + y, z]) - view.position) @ view.rotation)
                for z in (-0.2 - 0.45, -0.2 - 1.07)
            )
            above, below = (
                np.median(
                    image[int(v / w) - 4 : int(v / w) + 5, int(u / w) - 1 : int(u / w) + 2], (0, 1)
                )
                for u, v, w in (above, below)
            )
            red, black = (above, below) if red_above else (below, above)
            told.append(red[2] - black[2])
    assert np.median(told) > 25 and min(told) > 5


def test_a_crate_is_dark_and_white_inside():
    """As the event's from above: a bin with an insert, and a broad rim."""
    crate = GAME.crates[0]
    made = pool_with(props.crate(GAME, crate, rng(), 0.9, True).at(8, 8, -2.1, 0.0))
    x, y = np.add(crate.at, 8.0)
    z = -2.1 + crate.rim
    view = synth.view_from("down", (x, y, z + 0.6), 0.0)
    green = EYE.develop(made.see(view).light)[..., 1].astype(int)  # the rim mirrors blue

    def brightness(across: float, depth: float) -> float:
        there = (np.array([x, y + across, z - depth]) - view.position) @ view.rotation
        u, v = (view.matrix @ (there / there[2]))[:2].astype(int)
        return float(np.median(green[v - 2 : v + 3, u - 2 : u + 3]))

    half = GAME.props["bins"]["opening"] / 2
    for side in (1, -1):
        rim, wall = brightness(side * (half - 0.011), 0.0), brightness(side * (half - 0.006), 0.13)
        assert rim < 0.6 * wall


def test_ripples_only_mottle_what_the_sun_lights_in_a_bin():
    """At the event it lit most of the sheet. Here that was as dark between the ripples' bright lines
    as in the shade of the walls, as if there was hardly any sun."""
    crate = GAME.crates[0]
    made = pool_with(props.crate(GAME, crate, rng(), 0.9, True).at(8, 8, -2.1, 0.0))
    x, y = np.add(crate.at, 8.0)
    half = 0.9 * 0.9 * GAME.props["bins"]["image"] / 2  # beside the art, where the sheet is white
    along = np.linspace(-half, half, 60)
    side = np.c_[along, np.full(60, half)]
    around = np.concatenate([side, -side, side[:, ::-1], -side[:, ::-1]])
    points = np.c_[np.add(around, (x, y)), np.full(len(around), -2.1 + crate.picture)]
    view = synth.view_from("down", (x, y, -2.1 + crate.rim + 0.6), 0.0)

    def green(contrast: float) -> np.ndarray:
        canvas = replace(made, direct=0.7, contrast=contrast).build(rng()).see(view)
        u, v = canvas.pixels((points - view.position) @ view.rotation).astype(int).T
        return canvas.light[v, u, 1]

    even = green(0.0)
    lit = even > (even.min() + even.max()) / 2.0
    assert 0.3 < lit.mean() < 0.7  # of its edges: two are in the shade
    rippled = green(1.0)
    assert np.percentile(rippled[lit], 10) > 1.3 * np.median(rippled[~lit])
    assert np.percentile(rippled[lit], 90) > 1.2 * np.percentile(rippled[lit], 10)


def test_the_ink_is_pale_in_the_bins_alone():
    """As at the event, where the icons on the table's objects were dark."""
    made = pool_with(
        props.bins(GAME, rng()).at(6, 8, -2.1, 0.0), props.table(GAME, rng()).at(12, 8, -1.4, 0.0)
    )
    made = replace(made, gloss=0.1, pale=4.0).build(rng())
    gloss = {p.look: light.gloss for p, light in zip(made.pieces, made.lights, strict=True)}
    assert gloss["bin fire"] == gloss["bin blood"] == pytest.approx(0.4)
    assert gloss["plug"] == gloss["round pill"] == gloss["warning"] == pytest.approx(0.1)


def test_no_camera_makes_white_things_pink(monkeypatch):
    """A metre away and near the surface they were, where a camera amplified red as if they were far
    down."""
    strongest = replace(pool.STYLES["vivid"], red=(4.0, 4.0))
    monkeypatch.setitem(pool.STYLES, "vivid", strongest)
    made = pool_with(props.torpedo_board(GAME, "v1", rng()).at(8, 8, -0.5, 0.0), water=CLEAR)
    view = synth.view_from("front", (7.0, 8.0, -0.5), 0.0)
    canvas = made.see(view)
    low, high = canvas.pixels(np.array([[-0.28, -0.28, 1.0], [0.28, 0.28, 1.0]])).astype(int)

    def redness(reddest: float) -> float:
        """Of the board's sheet, which is what most of it is."""
        image = synth.camera(rng(), "vivid", rng(), reddest).develop(canvas.light.copy())
        board = image[low[1] : high[1], low[0] : high[0]].reshape(-1, 3)
        _, green, red = np.median(board, axis=0)
        return red / green

    assert redness(made.reddest(-0.5)) < 1.2 < redness(math.inf)


def test_left_and_right_are_as_seen_and_the_back_of_the_gate_is_blank():
    made = pool_with(props.gate(GAME, "SURVEY", rng()).at(8, 8, -0.2, 0.0))
    for yaw, x in ((0.0, 3.5), (math.pi, 12.5)):
        _, labels = seen(made, synth.view_from("front", (x, 8, -0.9), yaw))
        gate = dict(zip(KEYPOINTS["gate"], the(labels, "gate").keypoints, strict=True))
        assert gate["upper_left"][0] < gate["upper_right"][0]
        assert gate["upper_left"][1] < gate["lower_left"][1]
        pictures = {x.label for x in labels} & set(GAME.role_of)
        if yaw:
            assert not pictures
            assert all(there[2] == 0 for name, there in gate.items() if "panel" in name)
        else:
            assert pictures == {"compass", "hammer_and_wrench", "buoy", "sos"}
            assert gate["left_panel_upper_left"][0] < gate["right_panel_upper_left"][0]
            assert the(labels, "compass").box[0] < the(labels, "sos").box[0]


def test_what_is_hidden_or_out_of_the_picture_does_not_count_as_seen():
    board = props.torpedo_board(GAME, "v1", rng()).at(8, 8, -1.2, 0.0)
    view = synth.view_from("front", (6.0, 8.0, -1.2), 0.0)
    corners = the(seen(pool_with(board), view)[1], "torpedo_board").keypoints
    assert (corners[:, 2] == 2).all()
    # Something dark before its left half
    sheet = props.sheet(props.hanging((7.0, 8.4, -1.2), 0.7, 2.0), "white", props.BLACK)
    labels = seen(pool_with(board, props.Prop("stranger", [sheet])), view)[1]
    hidden = the(labels, "torpedo_board")
    assert dict(zip(CORNERS, hidden.keypoints[:, 2], strict=True)) == {
        "upper_left": 0, "upper_right": 2, "lower_right": 2, "lower_left": 0
    }  # fmt: skip
    assert not {"fire", "ambulance"} & {x.label for x in labels}
    # Half of it out of the picture
    aside = synth.view_from("front", (6.0, 8.0, -1.2), -0.62)
    cut = the(seen(pool_with(board), aside)[1], "torpedo_board")
    assert cut.box[0] == 0.0 or cut.box[2] == view.size[0]
    assert set(cut.keypoints[:, 2]) == {0.0, 2.0}


def test_a_marker_starts_at_the_end_higher_in_the_picture():
    made = pool_with(props.path(GAME, rng()).at(8, 8, -1.7, 0.4))
    for yaw in np.arange(0.2, 6.2, 1.0):
        _, labels = seen(made, synth.view_from("down", (8.0, 8.0, -0.4), yaw))
        corners = the(labels, "path").keypoints[:, :2]
        assert corners[:2, 1].mean() < corners[2:, 1].mean()
        across, along = corners[1] - corners[0], corners[2] - corners[1]
        assert across[0] * along[1] > across[1] * along[0]  # clockwise, as CORNERS are
        assert np.linalg.norm(across) < np.linalg.norm(along)


def test_a_rims_corners_go_round_clockwise_from_below_too():
    it = next(c for c in GAME.crates if c.rim > 0.8)
    crate = props.crate(GAME, it, rng(), 0.9, True).at(8, 8, -2.1, 0.3)
    thing = next(t for t in crate.things if t.label == "crate")
    for z in (-0.6, -1.7):
        view = synth.view_from("front", (6.6, 8.2, z), 0.1, 0.4 if z > -1.0 else -0.3)
        # With nothing in front, as if one saw through its walls
        x, y, there = synth._keypoints(render.Canvas(view, CLEAR), thing).T
        assert there.all()
        assert (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() > 0.0
        assert y[:2].mean() < y[2:].mean()


def test_nothing_faint_is_asked_for():
    board = props.torpedo_board(GAME, "v1", rng()).at(12, 8, -1.2, 0.0)
    view = synth.view_from("front", (6.0, 8.0, -1.2), 0.0)
    assert "torpedo_board" in {x.label for x in seen(pool_with(board), view)[1]}
    murky = render.Water(*(np.full(3, v) for v in (1.5, 1.5, 0.2, 0.1)))
    assert not seen(pool_with(board, water=murky), view)[1]


def facing(prop: props.Prop, thing: props.Thing):
    """A view of it as near as a mission gets."""
    x, y, z = thing.outline.mean(axis=0)
    if prop.kind not in ("gate", "slalom", "torpedo_board", "octagon"):
        return synth.view_from("down", (x, y, min(z + 1.1, -0.15)), 0.3)
    way = 0.0 if thing.normal is None else math.atan2(-thing.normal[1], -thing.normal[0])
    away = {"gate": 4.5, "slalom": 1.6, "octagon": 0.9}.get(prop.kind, 1.0)
    at = x - away * math.cos(way), y - away * math.sin(way), min(z + 0.02, -0.2)
    return synth.view_from("front", at, way)


def test_every_label_can_be_drawn():
    """And every keypoint seen, in pictures made as the training set's are."""
    found, points = set(), {name: np.zeros(len(k), bool) for name, k in KEYPOINTS.items()}
    made, _ = synth.world(np.random.default_rng((5, 0)), GAME)
    for prop in made.props:
        for thing in prop.things:
            if thing.label in found and points[thing.label].all():
                continue
            canvas = made.see(facing(prop, thing))
            for label in synth.label(made, canvas, EYE.develop(canvas.light)):
                found.add(label.label)
                if label.keypoints is not None:
                    points[label.label] |= label.keypoints[:, 2] > 0
    assert found == set(LABELS)
    # These are only on the torpedo board, where a picture has no square of its own
    unseen = {name for name, there in points.items() if not there.all()}
    assert unseen == {"fire_truck", "ambulance"}


def test_same_seed_same_pictures(tmp_path):
    def files(name: str, *more: str) -> dict:
        synth.main([str(tmp_path / name), "--worlds", "2", "--views", "2", "--seed", "4", *more])
        return {
            p.relative_to(tmp_path / name).as_posix(): p.read_bytes()
            for p in (tmp_path / name).rglob("*.*")
            if p.name != "data.yaml"
        }

    first = files("a")
    assert len([f for f in first if f.endswith(".jpg")]) == 4
    assert files("b") == first
    # A set can also grow
    files("c", "--worlds", "1")
    assert files("c", "--worlds", "1", "--first", "1") == first


def test_a_drive_ends_at_its_prop():
    task = synth.Task(None, 3, 0, 40, approach="torpedo_board", rate=1.0)
    _, sessions, pictures = synth.make(task)
    [session] = sessions.values()
    frames = [frame for _, frame in pictures]
    assert len(frames) >= 8
    # Its odom is a run's: sub_vision takes the gate to be straight ahead of where that starts, and
    # counts the slalom's rows from there
    x, y, _, yaw = session.props["gate"]
    np.testing.assert_allclose((x, y, yaw), (GATE_AHEAD, 0.0, 0.0), atol=1e-9)
    distances = [math.dist(f.view.position[:2], session.props["torpedo_board"][:2]) for f in frames]
    assert distances[-1] < 2.0 < distances[0]
    # The labels are where the map says
    last = the(frames[-1].labels, "torpedo_board")
    middle = np.array(session.props["torpedo_board"][:3]) - frames[-1].view.position
    x, y, z = middle @ frames[-1].view.rotation
    u, v = frames[-1].view.matrix[:2] @ (x / z, y / z, 1.0)
    assert last.box[0] < u < last.box[2]
    assert last.box[1] - 1 < v < last.box[3] + 1


def test_the_props_go_into_real_pictures(tmp_path):
    real = np.full((720, 1280, 3), (150, 110, 20), np.uint8)
    real[400:] = (210, 190, 60)
    cv2.imwrite(str(tmp_path / "empty.png"), real)
    _, _, pictures = synth.make(synth.Task(None, 6, 0, 4, backgrounds=(tmp_path / "empty.png",)))
    front = [(image, frame) for image, frame in pictures if frame.camera == "front"]
    assert front
    # Its water is still the picture's
    usual = [np.median(image.reshape(-1, 3), axis=0) for image, _ in front]
    colours = (150, 110, 20), (210, 190, 60)
    assert any(np.abs(median - colour).max() < 40 for median in usual for colour in colours)


def test_the_textures_are_the_games_art():
    """The art's middle and size on its square are what the game file says, so the boxes are
    right."""
    for where, name in (("gate", None), ("bins", "bin {}"), ("octagon", "{}")):
        for art, (x, y, width, _) in GAME.art[where].items():
            look = GAME.role_of[art] if name is None else name.format(art)
            image = props.textures()[look].levels[0].astype(int)
            size = image.shape[0]
            coloured = (np.ptp(image, axis=2) > 12) | (image.min(axis=2) < 235)
            edge = [*range(size // 60), *range(-(size // 60), 0)]
            coloured[edge], coloured[:, edge] = False, False
            if where == "gate":  # the other picture of the role is there too
                rows = slice(0, size // 2) if y > 0 else slice(size // 2, size)
                part = np.zeros_like(coloured)
                part[rows] = coloured[rows]
                half = slice(0, size // 2) if x < 0 else slice(size // 2, size)
                columns = np.flatnonzero(part[:, half].sum(axis=0) > size // 200) + half.start
            else:
                part = coloured
                columns = np.flatnonzero(part.sum(axis=0) > size // 200)
            middle = (columns.min() + columns.max()) / 2.0 / size - 0.5
            if where != "gate":
                assert np.ptp(columns) / size == pytest.approx(width, abs=0.04), (where, art)
            assert middle == pytest.approx(x, abs=0.04), (where, art)


def test_labels_survive_the_disk(tmp_path):
    made = pool_with(
        props.gate(GAME, "SEARCH", rng()).at(8, 8, -0.2, 0.0),
        props.slalom(GAME, rng(), 1.0).at(9, 8, -1.2, 0.1),
    )
    view = synth.view_from("front", (4.0, 8.3, -0.9), 0.05)
    image, labels = seen(made, view)
    frame = dataset.Frame("images/s/0.jpg", "s", "front", view.size, labels, view, 2.5)
    line = dataset.write(tmp_path, frame, cv2.imencode(".jpg", image)[1].tobytes())
    facts = {"gate": {"left_panel": "SEARCH"}}
    session = dataset.Session({"gate": (8.0, 8.0, -0.2, 0.0)}, facts)
    dataset.save(tmp_path, [line], {"s": session})
    [again], sessions = dataset.read(tmp_path)
    assert sessions["s"].props["gate"] == [8.0, 8.0, -0.2, 0.0]
    assert again.stamp == 2.5
    np.testing.assert_allclose(again.view.rotation, view.rotation, atol=1e-5)
    # And as Ultralytics' text, which is all that other tools give
    (tmp_path / "frames.jsonl").unlink()
    [plain], _ = dataset.read(tmp_path)
    assert plain.view is None
    for a, b, c in zip(labels, again.labels, plain.labels, strict=True):
        assert a.label == b.label == c.label
        np.testing.assert_allclose(a.box, b.box, atol=0.01)
        np.testing.assert_allclose(a.keypoints, b.keypoints, atol=0.01)
        np.testing.assert_allclose(a.keypoints, c.keypoints, atol=0.01)
        if "pole" in a.label:  # padded for the network
            assert c.box[2] - c.box[0] >= 15.9
        else:
            np.testing.assert_allclose(a.box, c.box, atol=0.01)


def test_the_sun_does_not_shine_through_the_props():
    """The board's shadow is on the floor, away from the sun."""
    made = pool_with(props.torpedo_board(GAME, "v1", rng()).at(8, 8, -1.2, 0.0))
    made = replace(made, contrast=0.05).build(np.random.default_rng(1))
    shade = made.room[1][0][1].shade.levels[0]
    size = pool.SHADE_PIXEL
    x, y = 8.0 + 0.3 * 0.95, 8.0 + 0.1 * 0.95
    assert shade[round((16.0 - y) / size), round(x / size)] < 100
    assert shade[round((16.0 - 4.0) / size), round(4.0 / size)] > 240
