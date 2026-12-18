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

import pytest

from dlccore.io.labeled_data import KeypointDataFields, LabeledDataDescriptor
from dlccore.io.labeled_data._wide.descriptor import descriptor_of
from dlccore.io.labeled_data._wide.header import DEFAULT_INDIVIDUAL, LabeledDataHeader, classify_labeled_data_header

SINGLE_ANIMAL = ("scorer", "bodyparts", "coords")
MULTI_ANIMAL = ("scorer", "individuals", "bodyparts", "coords")
HUMAN = KeypointDataFields.make_2d(with_likelihood=False)


def _multi_animal(columns: list[tuple[str, ...]]) -> LabeledDataHeader:
    return classify_labeled_data_header(MULTI_ANIMAL, columns)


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
            "others do not",
        ),
        (_columns(("Sc", "a", "nose"), coords=("x", "y", "z")), "optionally likelihood"),
        (_columns(("Sc", "a", "nose"), coords=("x", "x", "y")), "each once"),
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
