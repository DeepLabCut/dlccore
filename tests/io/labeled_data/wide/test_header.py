#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/dlccore
#
# Contributors:
# https://github.com/DeepLabCut/dlccore/graphs/contributors
#
# Licensed under GNU Lesser General Public License v3.0
#


from dlccore.io.labeled_data._wide.header import (
    LabeledDataHeader,
    LabeledDataHeaderShape,
    classify_labeled_data_header,
)
from dlccore.io.labeled_data.model import BodypartScope

MULTI_ANIMAL = ("scorer", "individuals", "bodyparts", "coords")


def _rebuilt_columns(header: LabeledDataHeader) -> list[tuple[str, ...]]:
    columns: dict[int, tuple[str, ...]] = {}

    for placed in header.keypoints:
        keypoint = placed.identifier

        for coord, position in zip(placed.coords, placed.positions, strict=True):
            if header.shape is LabeledDataHeaderShape.SINGLE_ANIMAL:
                columns[position] = (keypoint.scorer, keypoint.bodypart, coord)
            else:
                columns[position] = (keypoint.scorer, keypoint.individual, keypoint.bodypart, coord)

    return [columns[position] for position in sorted(columns)]


def _multi_animal(columns: list[tuple[str, str, str, str]]) -> LabeledDataHeader:
    return classify_labeled_data_header(MULTI_ANIMAL, columns)


def test_a_name_containing_single_is_an_individual() -> None:
    header = _multi_animal([("Sc", "single_mouse", "nose", "x"), ("Sc", "single_mouse", "nose", "y")])

    assert header.keypoints[0].identifier.scope is BodypartScope.INDIVIDUAL


def test_reordered_columns_give_the_same_keypoints_at_other_positions() -> None:
    columns = [("Sc", "a", "nose", "x"), ("Sc", "a", "nose", "y"), ("Sc", "b", "nose", "x"), ("Sc", "b", "nose", "y")]
    reordered = [columns[2], columns[0], columns[3], columns[1]]

    in_order, shuffled = _multi_animal(columns), _multi_animal(reordered)

    assert {(k.identifier, k.coords) for k in in_order.keypoints} == {
        (k.identifier, k.coords) for k in shuffled.keypoints
    }
    assert [k.positions for k in in_order.keypoints] != [k.positions for k in shuffled.keypoints]


def test_a_missing_pair_is_absent_not_padded() -> None:
    header = _multi_animal([("Sc", "a", "nose", "x"), ("Sc", "a", "tail", "x"), ("Sc", "b", "nose", "x")])

    assert [(placed.identifier.individual, placed.identifier.bodypart) for placed in header.keypoints] == [
        ("a", "nose"),
        ("a", "tail"),
        ("b", "nose"),
    ]


def test_a_duplicated_column_is_kept() -> None:
    header = _multi_animal([("Sc", "a", "nose", "x"), ("Sc", "a", "nose", "x")])

    (keypoint,) = header.keypoints

    assert (keypoint.coords, keypoint.positions) == (("x", "x"), (0, 1))


def test_coordinates_are_classified_whatever_they_are() -> None:
    header = _multi_animal([("Sc", "a", "nose", "z")])

    assert header.keypoints[0].coords == ("z",)


def test_unrecognised_level_names_keep_the_columns_and_raise_nothing() -> None:
    columns = [("Sc", "nose", "x", "extra")]

    header = classify_labeled_data_header(("scorer", "bodyparts", "coords", "extra"), columns)

    assert (header.shape, header.keypoints, header.unrecognised_columns) == (
        LabeledDataHeaderShape.UNRECOGNISED,
        (),
        (("Sc", "nose", "x", "extra"),),
    )
