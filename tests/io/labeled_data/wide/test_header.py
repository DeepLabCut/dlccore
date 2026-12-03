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

from dataclasses import replace
from pathlib import Path

import pytest

from dlccore.io.labeled_data import KeypointDataFields, LabeledDataDescriptor
from dlccore.io.labeled_data._wide.h5 import read_labeled_data_h5
from dlccore.io.labeled_data._wide.header import (
    DEFAULT_INDIVIDUAL,
    LabeledDataHeader,
    WideHeader,
    classify_labeled_data_header,
    descriptor_of,
)
from dlccore.io.labeled_data._wide.table import classify_labeled_data_read
from dlccore.io.labeled_data.model import BodypartScope

FIXTURES_DIR = Path(__file__).parents[2] / "fixtures" / "labeled_data"
FIXTURES = sorted(path.name for path in FIXTURES_DIR.glob("*.h5"))
SINGLE_ANIMAL = ("scorer", "bodyparts", "coords")
MULTI_ANIMAL = ("scorer", "individuals", "bodyparts", "coords")
HUMAN = KeypointDataFields.make_2d(with_likelihood=False)


def _rebuilt_columns(header: LabeledDataHeader) -> list[tuple[str, ...]]:
    columns: dict[int, tuple[str, ...]] = {}

    for placed in header.keypoints:
        keypoint = placed.identifier

        for coord, position in zip(placed.coords, placed.positions, strict=True):
            if header.wide_header is WideHeader.THREE_LEVELS:
                columns[position] = (keypoint.scorer, keypoint.bodypart, coord)
            else:
                columns[position] = (keypoint.scorer, keypoint.individual, keypoint.bodypart, coord)

    return [columns[position] for position in sorted(columns)]


def _multi_animal(columns: list[tuple[str, str, str, str]]) -> LabeledDataHeader:
    return classify_labeled_data_header(MULTI_ANIMAL, columns)


@pytest.mark.parametrize("filename", FIXTURES)
def test_every_fixture_header_is_rebuilt_from_its_keypoints(filename: str) -> None:
    df = read_labeled_data_h5(FIXTURES_DIR / filename).dataframe

    header, _row_index = classify_labeled_data_read(read_labeled_data_h5(FIXTURES_DIR / filename))

    assert header.shape is not LabeledDataHeaderShape.UNRECOGNISED
    assert _rebuilt_columns(header) == list(df.columns)


def test_the_rebuild_sees_a_tampered_keypoint() -> None:
    # Control: a rebuild that ignored the keypoints would pass every fixture above.
    header, _row_index = classify_labeled_data_read(read_labeled_data_h5(FIXTURES_DIR / "single_animal_human.h5"))
    first = header.keypoints[0]
    moved = replace(first, identifier=replace(first.identifier, bodypart="elsewhere"))
    tampered = replace(header, keypoints=(moved, *header.keypoints[1:]))

    assert _rebuilt_columns(tampered) != _rebuilt_columns(header)


def test_unique_bodyparts_are_unique_and_never_an_individual() -> None:
    header, _row_index = classify_labeled_data_read(
        read_labeled_data_h5(FIXTURES_DIR / "multi_animal_unique_bodyparts.h5")
    )

    keypoints = [placed.identifier for placed in header.keypoints]

    assert [(keypoint.individual, keypoint.bodypart, keypoint.scope) for keypoint in keypoints] == [
        ("animalA", "snout", BodypartScope.INDIVIDUAL),
        ("animalA", "tail", BodypartScope.INDIVIDUAL),
        ("animalB", "snout", BodypartScope.INDIVIDUAL),
        ("animalB", "tail", BodypartScope.INDIVIDUAL),
        ("single", "feeder", BodypartScope.UNIQUE),
    ]


def test_a_name_containing_single_is_an_individual() -> None:
    header = _multi_animal([("Sc", "single_mouse", "nose", "x"), ("Sc", "single_mouse", "nose", "y")])

    assert header.keypoints[0].identifier.scope is BodypartScope.INDIVIDUAL


def test_a_single_animal_header_has_individual_keypoints_without_a_name() -> None:
    header, _row_index = classify_labeled_data_read(read_labeled_data_h5(FIXTURES_DIR / "single_animal_human.h5"))

    assert header.shape is LabeledDataHeaderShape.SINGLE_ANIMAL
    assert {(placed.identifier.individual, placed.identifier.scope) for placed in header.keypoints} == {
        (None, BodypartScope.INDIVIDUAL)
    }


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

    assert (header.wide_header, header.keypoints, header.unrecognised_columns) == (
        None,
        (),
        (("Sc", "nose", "x", "extra"),),
    )


def _columns(*keypoints: tuple[str, ...], coords: tuple[str, ...] = ("x", "y")) -> list[tuple[str, ...]]:
    return [(*keypoint, coord) for keypoint in keypoints for coord in coords]


def test_a_single_animal_header_describes_its_bodyparts_under_the_default_individual() -> None:
    header = classify_labeled_data_header(SINGLE_ANIMAL, _columns(("Sc", "nose"), ("Sc", "tail")))

    assert descriptor_of(header) == LabeledDataDescriptor(
        scorer="Sc", bodyparts=("nose", "tail"), individuals=(DEFAULT_INDIVIDUAL,), data_fields=HUMAN
    )


def test_single_becomes_unique_bodyparts_and_no_individual() -> None:
    header = _multi_animal(_columns(("Sc", "a", "nose"), ("Sc", "b", "nose"), ("Sc", "single", "led")))

    assert descriptor_of(header) == LabeledDataDescriptor(
        scorer="Sc", bodyparts=("nose",), individuals=("a", "b"), unique_bodyparts=("led",), data_fields=HUMAN
    )


def test_a_machine_header_describes_its_likelihood() -> None:
    header = _multi_animal(_columns(("Sc", "a", "nose"), coords=("x", "y", "likelihood")))

    assert descriptor_of(header).data_fields.has_likelihood


def test_coordinates_stored_in_another_order_describe_the_same_data_fields() -> None:
    header = _multi_animal([("Sc", "a", "nose", "y"), ("Sc", "a", "nose", "x"), *_columns(("Sc", "a", "tail"))])

    assert descriptor_of(header).data_fields == HUMAN


def test_an_interleaved_header_describes_the_same_labels() -> None:
    by_individual = _columns(("Sc", "a", "nose"), ("Sc", "a", "tail"), ("Sc", "b", "nose"), ("Sc", "b", "tail"))
    by_bodypart = _columns(("Sc", "a", "nose"), ("Sc", "b", "nose"), ("Sc", "a", "tail"), ("Sc", "b", "tail"))
    assert by_individual != by_bodypart  # control: the order differs

    assert descriptor_of(_multi_animal(by_bodypart)) == descriptor_of(_multi_animal(by_individual))


def test_names_stored_as_integers_are_described_as_text() -> None:
    header = _multi_animal(_columns((123, 1, 10), (123, 2, 10), (123, "single", 99)))  # type: ignore[arg-type]

    assert descriptor_of(header) == LabeledDataDescriptor(
        scorer="123", bodyparts=("10",), individuals=("1", "2"), unique_bodyparts=("99",), data_fields=HUMAN
    )


def test_individuals_are_described_in_first_seen_order() -> None:
    header = _multi_animal(_columns(("Sc", "b", "nose"), ("Sc", "a", "nose")))

    assert descriptor_of(header).individuals == ("b", "a")


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (_columns(("Sc", "a", "nose"), ("Other", "a", "tail")), "2 scorers"),
        (_columns(("Sc", "a", "nose"), ("Sc", "a", "tail"), ("Sc", "b", "nose")), r"1 \(individual, bodypart\) pairs"),
        (
            [*_columns(("Sc", "a", "nose")), *_columns(("Sc", "a", "tail"), coords=("x", "y", "likelihood"))],
            "different",
        ),
        (_columns(("Sc", "a", "nose"), coords=("x", "y", "z")), "not supported"),
        (_columns(("Sc", "a", "nose"), coords=("x", "x", "y")), "not supported"),
        (_columns(("Sc", "single", "led")), "individuals is empty"),
        (_columns(("Sc", "a", "nose"), ("Sc", "single", "nose")), "both a bodypart and a unique bodypart"),
        ([], "no keypoints"),
        (_columns(("Sc", "a", 1.5)), "neither text nor an integer"),
        (_columns(("Sc", "a", 1), ("Sc", "a", "1")), "appears 2 times"),
    ],
    ids=[
        "scorers",
        "ragged",
        "mixed_fields",
        "unsupported_fields",
        "duplicated_column",
        "only_single",
        "both",
        "empty",
        "float_name",
        "integer_and_text_name",
    ],
)
def test_a_header_no_descriptor_can_hold_raises(columns: list[tuple[str, ...]], match: str) -> None:
    header = _multi_animal(columns)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=match):
        descriptor_of(header)


def test_an_unrecognised_header_raises() -> None:
    header = classify_labeled_data_header(("scorer", "bodyparts", "coords", "extra"), [("Sc", "nose", "x", "e")])

    with pytest.raises(ValueError, match="not DeepLabCut's"):
        descriptor_of(header)
