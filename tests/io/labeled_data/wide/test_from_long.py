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

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dlccore.io.labeled_data import KeypointDataFields, LabeledDataArrays, LabeledDataDescriptor, WideHeader
from dlccore.io.labeled_data._wide.from_long import long_to_wide
from dlccore.io.labeled_data._wide.header import DEFAULT_INDIVIDUAL
from dlccore.io.labeled_data._wide.storage import read_wide_labeled_data
from dlccore.io.labeled_data._wide.to_long import wide_df_to_long, wide_to_long
from dlccore.io.labeled_data.long.model import LabeledData

FIXTURES_DIR = Path(__file__).parents[2] / "fixtures" / "labeled_data"
FIXTURES = sorted(path.name for path in FIXTURES_DIR.glob("*") if path.suffix in {".h5", ".csv"})
THREE_LEVEL_NAMES = WideHeader.THREE_LEVELS.level_names
FOUR_LEVEL_NAMES = WideHeader.FOUR_LEVELS.level_names
PARTS = pd.MultiIndex.from_tuples([("labeled-data", "s1", "img0.png"), ("labeled-data", "s1", "img1.png")])


def _labels(columns: list[tuple[str, ...]], rows: list[list[float]], index: object, names: list[str]) -> LabeledData:
    df = pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(columns, names=names), index=index)
    return wide_df_to_long(df)


def _single_animal_columns(coords: tuple[str, ...] = ("x", "y")) -> list[tuple[str, ...]]:
    return [("Sc", bodypart, coord) for bodypart in ("nose", "tail") for coord in coords]


def test_every_fixture_is_found() -> None:
    # Control: an empty glob would let the parametrized test below pass by running nothing.
    assert len(FIXTURES) == 10


@pytest.mark.parametrize("name", FIXTURES)
def test_every_fixture_round_trips_through_wide(name: str) -> None:
    storage = read_wide_labeled_data(FIXTURES_DIR / name)
    long = wide_to_long(storage.dataframe, storage.header, storage.row_index)

    header = storage.header.wide_header
    assert header is not None

    wide = long_to_wide(long, header=header)
    pd.testing.assert_frame_equal(wide_df_to_long(wide).to_long_df(), long.to_long_df())
    assert wide.columns.names == list(storage.dataframe.columns.names)


def test_the_wide_table_is_deeplabcuts_current_form() -> None:
    # Control for the tests below: the table DeepLabCut writes, built by hand, with coordinates as float32.
    rows = [[1.0, 2.0, 3.0, np.nan], [5.0, 6.0, 7.0, 8.0]]
    expected = pd.DataFrame(
        rows,
        index=PARTS,
        columns=pd.MultiIndex.from_tuples(_single_animal_columns(), names=THREE_LEVEL_NAMES),
        dtype="float32",
    )

    wide = long_to_wide(
        _labels(_single_animal_columns(), rows, PARTS, THREE_LEVEL_NAMES), header=WideHeader.THREE_LEVELS
    )

    pd.testing.assert_frame_equal(wide, expected)


def test_levels_are_plain_text_never_categorical() -> None:
    wide = long_to_wide(
        _labels(_single_animal_columns(), [[1.0, 2.0, 3.0, 4.0]] * 2, PARTS, THREE_LEVEL_NAMES),
        header=WideHeader.THREE_LEVELS,
    )

    levels = [*wide.index.levels, *wide.columns.levels]

    assert not any(isinstance(level.dtype, pd.CategoricalDtype) for level in levels)
    assert all(isinstance(value, str) for level in levels for value in level)


def test_flat_paths_are_written_as_path_parts() -> None:
    flat = ["labeled-data/s1/img0.png", "labeled-data/s1/img1.png"]

    wide = long_to_wide(
        _labels(_single_animal_columns(), [[1.0, 2.0, 3.0, 4.0]] * 2, flat, THREE_LEVEL_NAMES),
        header=WideHeader.THREE_LEVELS,
    )

    assert wide.index.equals(PARTS)


def test_a_reordered_header_is_written_one_keypoint_at_a_time_in_coordinate_order() -> None:
    columns = [("Sc", "nose", "y"), ("Sc", "tail", "x"), ("Sc", "nose", "x"), ("Sc", "tail", "y")]

    wide = long_to_wide(
        _labels(columns, [[2.0, 3.0, 1.0, 4.0]], PARTS[:1], THREE_LEVEL_NAMES), header=WideHeader.THREE_LEVELS
    )

    assert list(wide.columns) == _single_animal_columns()
    assert wide.to_numpy().tolist() == [[1.0, 2.0, 3.0, 4.0]]


def test_multi_animal_labels_with_likelihood_get_four_levels_and_three_coordinates() -> None:
    columns = [("Sc", "mouse1", "nose", coord) for coord in ("x", "y", "likelihood")]
    columns += [("Sc", "single", "box", coord) for coord in ("x", "y", "likelihood")]

    wide = long_to_wide(
        _labels(columns, [[1.0, 2.0, 0.5, 3.0, 4.0, 0.25]], PARTS[:1], FOUR_LEVEL_NAMES),
        header=WideHeader.FOUR_LEVELS,
    )

    assert tuple(wide.columns.names) == FOUR_LEVEL_NAMES
    assert list(wide.columns) == columns
    assert wide.to_numpy().tolist() == [[1.0, 2.0, 0.5, 3.0, 4.0, 0.25]]


def test_unique_bodyparts_go_back_under_single_and_round_trip() -> None:
    columns = [
        ("Sc", individual, bodypart, coord)
        for individual, bodypart in [("m1", "nose"), ("m2", "nose"), ("single", "led")]
        for coord in ("x", "y")
    ]
    labels = _labels(columns, [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], PARTS[:1], FOUR_LEVEL_NAMES)

    wide = long_to_wide(labels, header=WideHeader.FOUR_LEVELS)

    assert list(wide.columns) == columns
    assert wide_df_to_long(wide).descriptor == labels.descriptor
    pd.testing.assert_frame_equal(wide_df_to_long(wide).to_long_df(), labels.to_long_df())


def test_labels_of_unique_bodyparts_only_are_refused_as_their_individuals_would_be_lost() -> None:
    # Written, the header would hold only "single" and read back as labels without individuals.
    descriptor = LabeledDataDescriptor(
        scorer="Sc",
        bodyparts=(),
        individuals=("m1",),
        unique_bodyparts=("led",),
        data_fields=KeypointDataFields.make_2d(with_likelihood=False),
    )
    labels = LabeledData.from_arrays(
        LabeledDataArrays(
            frames=(("labeled-data", "s1", "img0.png"),),
            descriptor=descriptor,
            xy=np.ones((1, 1, 2), dtype="float32"),
            likelihood=None,
        )
    )

    with pytest.raises(ValueError, match=r"Cannot write a wide table: individuals \('m1',\) have no bodyparts"):
        long_to_wide(labels, header=WideHeader.FOUR_LEVELS)


def _multi_animal_labels(individuals: tuple[str, ...], *, unique: bool = False) -> LabeledData:
    keypoints = [(individual, bodypart) for individual in individuals for bodypart in ("nose", "tail")]
    keypoints += [("single", "led")] if unique else []
    columns = [("Sc", individual, bodypart, coord) for individual, bodypart in keypoints for coord in ("x", "y")]
    return _labels(columns, [[float(i) for i in range(len(columns))]], PARTS[:1], FOUR_LEVEL_NAMES)


def test_the_header_is_always_given() -> None:
    with pytest.raises(TypeError, match="header"):
        _multi_animal_labels(("m1",)).to_wide_df()  # type: ignore[call-arg]


def test_three_levels_drop_the_one_individuals_name_and_keep_the_values() -> None:
    labels = _multi_animal_labels(("m1",))

    wide = labels.to_wide_df(header=WideHeader.THREE_LEVELS)

    assert tuple(wide.columns.names) == THREE_LEVEL_NAMES
    assert list(wide.columns) == [("Sc", bodypart, coord) for bodypart in ("nose", "tail") for coord in ("x", "y")]
    np.testing.assert_array_equal(wide_df_to_long(wide).to_arrays().xy, labels.to_arrays().xy)


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        (_multi_animal_labels(("m1", "m2")), r"the labels have 2 \('m1', 'm2'\)\. Write four levels\."),
        (_multi_animal_labels(("m1",), unique=True), r"unique bodyparts \('led',\) are stored under the individual"),
    ],
    ids=["two_individuals", "unique_bodyparts"],
)
def test_three_levels_refuse_labels_they_cannot_hold(labels: LabeledData, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        labels.to_wide_df(header=WideHeader.THREE_LEVELS)


def test_single_animal_labels_are_written_with_four_levels_under_their_individual() -> None:
    labels = _labels(_single_animal_columns(), [[1.0, 2.0, 3.0, 4.0]], PARTS[:1], THREE_LEVEL_NAMES)

    wide = labels.to_wide_df(header=WideHeader.FOUR_LEVELS)

    assert tuple(wide.columns.names) == FOUR_LEVEL_NAMES
    assert set(wide.columns.get_level_values("individuals")) == {DEFAULT_INDIVIDUAL}
    assert wide_df_to_long(wide).descriptor == labels.descriptor
    pd.testing.assert_frame_equal(wide_df_to_long(wide).to_long_df(), labels.to_long_df())


def test_single_animal_labels_written_with_three_levels_read_back_the_same() -> None:
    labels = _labels(_single_animal_columns(), [[1.0, 2.0, 3.0, 4.0]], PARTS[:1], THREE_LEVEL_NAMES)

    wide = labels.to_wide_df(header=WideHeader.THREE_LEVELS)

    assert wide_df_to_long(wide).descriptor == labels.descriptor
    pd.testing.assert_frame_equal(wide_df_to_long(wide).to_long_df(), labels.to_long_df())


@pytest.mark.xfail(
    raises=pytest.fail.Exception,
    reason="Writing THREE_LEVELS stays until the latest DeepLabCut release reads labels through dlccore.",
)
def test_four_levels_are_the_only_header_written() -> None:
    labels = _labels(_single_animal_columns(), [[1.0, 2.0, 3.0, 4.0]], PARTS[:1], THREE_LEVEL_NAMES)

    with pytest.raises(ValueError):
        long_to_wide(labels, header=WideHeader.THREE_LEVELS)
