"""Which labels cannot be right."""

import check
import cv2
import dataset
import numpy as np
import pytest
import synth
from dataset import Label


def square(x, y, size):
    return [(x, y, 2), (x + size, y, 2), (x + size, y + size, 2), (x, y + size, 2)]


def gate() -> Label:
    corners = [(100, 100, 2), (400, 100, 2), (400, 260, 2), (100, 260, 2)]
    points = np.array([*corners, *square(170, 102, 30), *square(330, 102, 30)], float)
    return Label("gate", np.array([100.0, 100.0, 400.0, 260.0]), points)


def changed(label: Label, order: list[int]) -> Label:
    return Label(label.label, label.box, label.keypoints[order])


def test_corners_in_a_wrong_order_are_named():
    panels = [8, 9, 10, 11, 4, 5, 6, 7]
    assert not check.wrong_with(gate(), "front")
    for order, said in (
        ([0, 1, 2, 3, *panels], "left panel is right"),
        ([1, 0, 3, 2, *range(4, 12)], "its corners do not go round clockwise"),
        ([*range(4), 7, 4, 5, 6, *range(8, 12)], "upper left panel corners are not above"),
        ([*range(8), 10, 11, 8, 9], "upper right panel corners are not above"),
    ):
        assert said in check.wrong_with(changed(gate(), order), "front")


def test_what_lies_may_be_turned_any_way_but_not_mirrored():
    blood = Label(
        "blood", np.array([110.0, 110.0, 150.0, 150.0]), np.array(square(100, 100, 60), float)
    )
    for turn in range(4):
        assert not check.wrong_with(changed(blood, np.roll(range(4), turn).tolist()), "down")
    assert "clockwise" in check.wrong_with(changed(blood, [1, 0, 3, 2]), "down")
    away = Label("blood", blood.box + 300.0, blood.keypoints)
    assert "not where its box is" in check.wrong_with(away, "down")
    pole = Label(
        "red_pole", np.array([50.0, 10.0, 60.0, 200.0]), np.array([(55, 200, 2), (55, 10, 2)])
    )
    assert "top is below" in check.wrong_with(pole, "front")


def test_our_own_labels_are_right_and_can_be_looked_at(tmp_path, capsys):
    root, sheet, flat = tmp_path / "set", tmp_path / "sheet.jpg", tmp_path / "flat.jpg"
    synth.main(
        [str(root), "--worlds", "2", "--seed", "21", "--rate", "1", "--approach", "gate", "bins"]
    )
    assert check.main([str(root), "--sheet", str(sheet), "--flat", str(flat)]) == 0
    said = capsys.readouterr().out
    assert " pictures of 2 sessions, " in said and "blood, down" in said
    assert cv2.imread(str(sheet)) is not None and cv2.imread(str(flat)) is not None
    name = next((root / "labels").rglob("*.txt"))
    name.write_text("99 0.5 0.5 0.1 0.1\n")
    with pytest.raises(SystemExit, match="no class 99"):
        check.main([str(root)])


def test_a_folder_of_pictures_is_made_ready_for_the_tool(tmp_path, capsys):
    folder = tmp_path / "gopro/images/dive-1"
    with pytest.raises(SystemExit, match="no folder images"):
        check.main([str(tmp_path / "gopro")])
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "1.jpg"), np.zeros((108, 192, 3), np.uint8))
    with pytest.raises(SystemExit, match="no labelled pictures"):
        check.main([str(tmp_path / "gopro")])
    assert "classes and corners" in capsys.readouterr().out
    dataset.check_names(tmp_path / "gopro")
    labels = tmp_path / "gopro/labels/dive-1"
    labels.mkdir(parents=True)
    (labels / "1.txt").write_text("")
    assert check.main([str(tmp_path / "gopro")]) == 0
    assert "1 pictures of 1 sessions, 1 empty" in capsys.readouterr().out
