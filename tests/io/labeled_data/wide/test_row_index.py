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


import numpy as np
import pandas as pd
import pytest

from dlccore.io.labeled_data._wide.row_index import (
    RowIndexShape,
    classify_labeled_data_row_index,
    frame_part_as_text,
    split_frame_path,
)


def test_both_separators_split_alike() -> None:
    row_index = classify_labeled_data_row_index(
        [None], [r"labeled-data\vid1\img1.png", "labeled-data/vid1/img2.png"], is_multi_index=False
    )

    assert row_index.frames == (("labeled-data", "vid1", "img1.png"), ("labeled-data", "vid1", "img2.png"))


def test_a_ragged_index_stays_ragged() -> None:
    row_index = classify_labeled_data_row_index(
        [None], ["labeled-data/vid1/img1.png", "img2.png"], is_multi_index=False
    )

    assert row_index.frames == (("labeled-data", "vid1", "img1.png"), ("img2.png",))


def test_a_numeric_index_is_unrecognised_and_kept() -> None:
    row_index = classify_labeled_data_row_index([None], [0, 1], is_multi_index=False)

    assert (row_index.shape, row_index.entries, row_index.frames) == (RowIndexShape.UNRECOGNISED, (0, 1), ())


@pytest.mark.parametrize(
    "index",
    [pd.RangeIndex(0), pd.Index([], dtype=object), pd.MultiIndex.from_tuples([], names=[None, None, None])],
    ids=["range", "object", "multi"],
)
def test_an_index_without_entries_is_empty_whatever_its_type(index: pd.Index) -> None:
    row_index = classify_labeled_data_row_index(index.names, index, is_multi_index=isinstance(index, pd.MultiIndex))

    assert (row_index.shape, row_index.entries, row_index.frames) == (RowIndexShape.EMPTY, (), ())


def test_a_numeric_folder_is_not_stringified() -> None:
    index = pd.MultiIndex.from_tuples([("labeled-data", 2019, "img1.png")])

    row_index = classify_labeled_data_row_index(index.names, index, is_multi_index=True)

    assert row_index.frames == (("labeled-data", 2019, "img1.png"),)


def test_split_frame_path_keeps_empty_components() -> None:
    assert split_frame_path("labeled-data//img1.png") == ("labeled-data", "", "img1.png")


@pytest.mark.parametrize(
    ("part", "text"),
    [("s1", "s1"), ("007", "007"), (2019, "2019"), (np.int64(2019), "2019")],
    ids=["text", "zero_padded_text", "int", "numpy_int"],
)
def test_a_frame_part_with_a_name_is_read_as_that_text(part: object, text: str) -> None:
    assert frame_part_as_text(part) == text


@pytest.mark.parametrize("part", [2019.0, True, np.True_, None], ids=["float", "bool", "numpy_bool", "none"])
def test_a_frame_part_naming_no_folder_has_no_text(part: object) -> None:
    # A float or bool would become a folder name that never existed.
    assert frame_part_as_text(part) is None
