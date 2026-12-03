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


import pandas as pd
import pytest

from dlccore.io.labeled_data import LabeledData
from dlccore.io.labeled_data._checks.file import (
    frames_of_other_depth,
    frames_with_unnamed_parts,
    has_no_frames,
    header_is_unrecognised,
    keypoints_missing_likelihood,
    keypoints_with_unrecognised_coords,
    non_numeric_columns,
    row_index_is_unrecognised,
)
from dlccore.io.labeled_data._wide.header import LabeledDataHeader, classify_labeled_data_header
from dlccore.io.labeled_data._wide.identifiers import KeypointIdentifier
from dlccore.io.labeled_data._wide.row_index import LabeledDataRowIndex, classify_labeled_data_row_index

SINGLE_ANIMAL_LEVELS = ["scorer", "bodyparts", "coords"]
MULTI_ANIMAL_LEVELS = ["scorer", "individuals", "bodyparts", "coords"]


def _labels(keypoints: list[tuple[str, ...]], coords: tuple[str, ...] = ("x", "y")) -> LabeledData:
    names = MULTI_ANIMAL_LEVELS if len(keypoints[0]) == 3 else SINGLE_ANIMAL_LEVELS
    columns = pd.MultiIndex.from_tuples([(*k, c) for k in keypoints for c in coords], names=names)
    return LabeledData.from_wide_df(
        pd.DataFrame([[1.0] * len(columns)], columns=columns, index=["labeled-data/s1/img0.png"])
    )


def _individual(scorer: str, individual: str, bodypart: str) -> KeypointIdentifier:
    return KeypointIdentifier(scorer, individual, bodypart)


WITH_LIKELIHOOD = _labels([("Sc", "nose")], coords=("x", "y", "likelihood"))


def _parts(frames: list[tuple[object, ...]], names: tuple[object, ...] = ()) -> LabeledDataRowIndex:
    return classify_labeled_data_row_index(names, frames, is_multi_index=True)


def test_frames_of_other_than_three_parts_are_found_by_row() -> None:
    frames = [("labeled-data", "s1", "img0.png"), ("s1", "img1.png"), ("labeled-data", "s1", "extra", "img2.png")]

    assert frames_of_other_depth(_parts(frames)) == (1, 2)


def test_frames_of_three_parts_are_not_found() -> None:
    assert frames_of_other_depth(_parts([("labeled-data", "s1", "img0.png"), ("labeled-data", 2019, "img1.png")])) == ()


def test_frames_with_a_part_naming_nothing_are_found_by_row() -> None:
    frames = [("labeled-data", "s1", "img0.png"), ("labeled-data", 2019.5, "img1.png"), ("labeled-data", True, "a")]

    assert frames_with_unnamed_parts(_parts(frames)) == (1, 2)


def test_frames_of_text_and_integer_parts_are_not_found() -> None:
    frames = [("labeled-data", "s1", "img0.png"), ("labeled-data", 2019, "img1.png")]

    assert frames_with_unnamed_parts(_parts(frames)) == ()


def test_a_table_without_rows_has_no_frames_and_one_with_rows_has() -> None:
    assert has_no_frames(classify_labeled_data_row_index((None,), (), is_multi_index=False))
    assert not has_no_frames(_parts([("labeled-data", "s1", "img0.png")]))


def test_a_row_index_of_numbers_is_unrecognised_and_one_of_paths_is_not() -> None:
    assert row_index_is_unrecognised(classify_labeled_data_row_index((None,), (0, 1), is_multi_index=False))
    assert not row_index_is_unrecognised(
        classify_labeled_data_row_index((None,), ("labeled-data/s1/img0.png",), is_multi_index=False)
    )


def _header(coords_by_bodypart: dict[str, tuple[str, ...]], levels: tuple[str, ...] = ()) -> LabeledDataHeader:
    columns = [("Sc", bodypart, coord) for bodypart, coords in coords_by_bodypart.items() for coord in coords]
    return classify_labeled_data_header(levels or SINGLE_ANIMAL_LEVELS, columns)


def test_a_header_with_other_level_names_is_unrecognised_and_deeplabcuts_is_not() -> None:
    assert header_is_unrecognised(_header({"nose": ("x", "y")}, levels=("scorer", "bodypart", "coord")))
    assert not header_is_unrecognised(_header({"nose": ("x", "y")}))


@pytest.mark.parametrize(
    "coords", [("x", "y", "z"), ("x",), ("x", "y", "y"), ("x", "x", "y")], ids=["xyz", "x_only", "y_twice", "x_twice"]
)
def test_coordinates_other_than_x_y_likelihood_once_each_are_found(coords: tuple[str, ...]) -> None:
    header = _header({"nose": ("x", "y"), "tail": coords})

    assert [columns.identifier.bodypart for columns in keypoints_with_unrecognised_coords(header)] == ["tail"]


@pytest.mark.parametrize("coords", [("x", "y"), ("y", "x"), ("x", "y", "likelihood")], ids=["xy", "yx", "xyl"])
def test_x_y_and_an_optional_likelihood_in_any_order_are_not_found(coords: tuple[str, ...]) -> None:
    assert keypoints_with_unrecognised_coords(_header({"nose": coords})) == ()


def test_a_keypoint_without_the_likelihood_another_stores_is_found() -> None:
    header = _header({"nose": ("x", "y", "likelihood"), "tail": ("x", "y"), "ear": ("x", "y", "likelihood")})

    assert [columns.identifier.bodypart for columns in keypoints_missing_likelihood(header)] == ["tail"]


@pytest.mark.parametrize("coords", [("x", "y"), ("x", "y", "likelihood")], ids=["none_store_one", "all_store_one"])
def test_keypoints_that_agree_on_a_likelihood_are_not_found(coords: tuple[str, ...]) -> None:
    assert keypoints_missing_likelihood(_header({"nose": coords, "tail": coords})) == ()


@pytest.mark.parametrize("value", ["1.0", True, 1 + 2j], ids=["text", "bool", "complex"])
def test_a_column_of_values_that_are_not_real_numbers_is_found(value: object) -> None:
    table = pd.DataFrame({("Sc", "nose", "x"): [value], ("Sc", "nose", "y"): [2.0]})

    assert non_numeric_columns(table) == (("Sc", "nose", "x"),)


def test_integer_and_float_columns_are_not_found() -> None:
    assert non_numeric_columns(pd.DataFrame({("Sc", "nose", "x"): [1], ("Sc", "nose", "y"): [float("nan")]})) == ()
