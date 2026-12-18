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

import pandas as pd
import pytest

from dlccore.io.errors import UnreadableFileError
from dlccore.io.labeled_data import LabeledData, LabeledDataFile, WideHeader, read_labeled_data, write_labeled_data
from dlccore.io.labeled_data._wide.descriptor import descriptor_of
from dlccore.io.labeled_data._wide.storage import WideLabeledDataStorage, read_wide_labeled_data

FIXTURES_DIR = Path(__file__).parents[1] / "fixtures" / "labeled_data"
FIXTURES = sorted(path.name for path in FIXTURES_DIR.glob("*") if path.suffix in {".h5", ".csv"})


def _wide_columns() -> pd.MultiIndex:
    return pd.MultiIndex.from_product([["Sc"], ["nose", "tail"], ["x", "y"]], names=["scorer", "bodyparts", "coords"])


def test_every_fixture_is_found() -> None:
    # Control: an empty glob would let the parametrized test below pass by running nothing.
    assert len(FIXTURES) == 10


@pytest.mark.parametrize("filename", FIXTURES)
def test_every_fixture_reads_as_its_wide_storage_interprets_it(filename: str) -> None:
    path = FIXTURES_DIR / filename

    labels = read_labeled_data(path)
    storage = read_wide_labeled_data(path)

    assert labels.path == path
    assert isinstance(labels._stored, WideLabeledDataStorage)
    assert labels.descriptor == descriptor_of(storage.header)
    assert labels.frames == storage.frames
    assert labels.frames is not None


@pytest.mark.parametrize("filename", FIXTURES)
def test_the_file_descriptor_is_the_descriptor_of_its_model_and_arrays(filename: str) -> None:
    labels = read_labeled_data(FIXTURES_DIR / filename)

    assert labels.descriptor is not None
    assert labels.descriptor == labels.labeled_data.descriptor == labels.labeled_data.to_arrays().descriptor


def test_a_file_without_frames_still_has_its_keypoints(tmp_path: Path) -> None:
    labels = _read_written(tmp_path, pd.DataFrame(columns=_wide_columns(), dtype=float))

    assert labels.descriptor is not None
    assert labels.descriptor.bodyparts == ("nose", "tail")
    assert not labels.descriptor.data_fields.has_likelihood


def test_keypoints_disagreeing_on_a_likelihood_have_none(tmp_path: Path) -> None:
    columns = pd.MultiIndex.from_tuples(
        [
            ("Sc", "nose", "x"),
            ("Sc", "nose", "y"),
            ("Sc", "nose", "likelihood"),
            ("Sc", "tail", "x"),
            ("Sc", "tail", "y"),
        ],
        names=["scorer", "bodyparts", "coords"],
    )
    agreeing = _read_written(tmp_path, pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=_wide_columns()))
    assert agreeing.descriptor is not None  # control: the same header with no likelihood at all

    labels = _read_written(tmp_path, pd.DataFrame([[1.0, 2.0, 0.9, 3.0, 4.0]], columns=columns))

    assert labels.descriptor is None


def _read_written(tmp_path: Path, df: pd.DataFrame) -> LabeledDataFile:
    path = tmp_path / "CollectedData_Sc.h5"
    df.to_hdf(path, key="df_with_missing", mode="w")
    return read_labeled_data(path)


@pytest.mark.parametrize(
    ("columns", "reason"),
    [
        ([("Sc", "m1", "nose"), ("Other", "m1", "tail")], "2 scorers"),
        ([("Sc", "m1", "nose"), ("Sc", "m1", "tail"), ("Sc", "m2", "nose")], "no columns for 1"),
    ],
    ids=["several_scorers", "ragged"],
)
def test_a_header_with_no_descriptor_is_read_and_has_no_model(
    tmp_path: Path, columns: list[tuple[str, str, str]], reason: str
) -> None:
    header = pd.MultiIndex.from_tuples(
        [(*keypoint, coord) for keypoint in columns for coord in ("x", "y")],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    df = pd.DataFrame([[1.0] * len(header)], columns=header, index=["labeled-data/v1/img0.png"])

    labels = _read_written(tmp_path, df)

    assert labels.descriptor is None
    assert labels.frames == (("labeled-data", "v1", "img0.png"),)
    pd.testing.assert_frame_equal(labels.to_raw_wide_df(), df)
    with pytest.raises(ValueError, match=reason):
        _ = labels.labeled_data


def test_frames_are_kept_when_the_header_is_unrecognised(tmp_path: Path) -> None:
    df = pd.DataFrame([[1.0, 2.0]], columns=["nose_x", "nose_y"], index=["labeled-data/v1/img0.png"])

    labels = _read_written(tmp_path, df)

    assert labels.descriptor is None
    assert labels.frames == (("labeled-data", "v1", "img0.png"),)


def test_keypoints_are_kept_when_the_row_index_is_unrecognised(tmp_path: Path) -> None:
    labels = _read_written(tmp_path, pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=_wide_columns()))

    assert labels.frames is None
    assert labels.descriptor is not None
    assert labels.descriptor.bodyparts == ("nose", "tail")


def test_read_errors_propagate_unchanged(tmp_path: Path) -> None:
    with pytest.raises(UnreadableFileError):
        read_labeled_data(tmp_path / "missing.csv")
    with pytest.raises(ValueError, match=r"'\.txt'"):
        read_labeled_data(tmp_path / "CollectedData_Sc.txt")


def test_a_path_given_as_text_reads_and_writes_as_a_path(tmp_path: Path) -> None:
    source = FIXTURES_DIR / "single_animal_human.h5"

    from_text = read_labeled_data(str(source))
    target = tmp_path / "CollectedData_Sc.h5"
    write_labeled_data(from_text.labeled_data, str(target), header=WideHeader.THREE_LEVELS, replaces=None)

    assert from_text.path == source
    assert from_text.frames == read_labeled_data(source).frames
    assert read_labeled_data(target).frames == from_text.frames


def test_two_reads_of_one_file_are_distinct_and_hashable() -> None:
    first, second = (read_labeled_data(FIXTURES_DIR / "single_animal_human.h5") for _ in range(2))

    assert first != second
    assert len({first, second}) == 2


def test_a_labeled_data_file_yields_arrays_of_every_frame_and_keypoint() -> None:
    labels = read_labeled_data(FIXTURES_DIR / "single_animal_human.h5")

    arrays = labels.labeled_data.to_arrays()

    assert labels.frames is not None
    assert labels.descriptor is not None
    assert arrays.xy.shape == (len(labels.frames), len(labels.descriptor.keypoints()), 2)
    assert arrays.labeled.size == len(labels.frames) * len(labels.descriptor.keypoints()) > 0


def test_a_legacy_labeled_data_file_is_written_back_in_the_current_deeplabcut_form(tmp_path: Path) -> None:
    table = read_labeled_data(FIXTURES_DIR / "single_animal_human_legacy_index.h5").labeled_data

    path = tmp_path / "CollectedData_Sc.h5"
    write_labeled_data(table, path, header=WideHeader.THREE_LEVELS, replaces=None)

    with pd.HDFStore(path, mode="r") as store:
        assert list(store.keys()) == ["/df_with_missing"]
    written = pd.read_hdf(path, key="df_with_missing")
    assert written.columns.nlevels == 3
    assert isinstance(written.index, pd.MultiIndex)
    assert written.index[0] == ("labeled-data", "session-03", "img000.png")


H5_FIXTURES = [name for name in FIXTURES if name.endswith(".h5") and name != "ambiguous_multi_key.h5"]


def test_the_ambiguous_fixture_is_the_one_h5_left_out() -> None:
    # Control: keyless read_hdf refuses a file with several keys, so the comparison below cannot include it.
    with pytest.raises(ValueError, match="key must be provided"):
        pd.read_hdf(FIXTURES_DIR / "ambiguous_multi_key.h5")
    assert len(H5_FIXTURES) == 7


@pytest.mark.parametrize("filename", H5_FIXTURES)
def test_the_raw_wide_view_is_what_read_hdf_returns(filename: str) -> None:
    # The swap-in guarantee: replacing pd.read_hdf(path) with read_labeled_data(path).to_raw_wide_df() changes nothing.
    path = FIXTURES_DIR / filename

    pd.testing.assert_frame_equal(read_labeled_data(path).to_raw_wide_df(), pd.read_hdf(path), check_exact=True)


def test_the_raw_wide_view_is_a_copy() -> None:
    labels = read_labeled_data(FIXTURES_DIR / "single_animal_human.h5")

    view = labels.to_raw_wide_df()
    view.iloc[0, 0] = -99.0

    assert labels.to_raw_wide_df().iloc[0, 0] != -99.0


@pytest.mark.parametrize("filename", FIXTURES)
def test_every_fixture_has_labeled_data_with_one_row_per_frame_and_keypoint(filename: str) -> None:
    labels = read_labeled_data(FIXTURES_DIR / filename)

    assert labels.frames is not None
    assert labels.descriptor is not None
    assert len(labels.labeled_data.to_long_df()) == len(labels.frames) * len(labels.descriptor.keypoints())


def test_a_file_without_a_model_names_itself_and_the_reason(tmp_path: Path) -> None:
    index = pd.MultiIndex.from_tuples([("labeled-data", "v1", "extra", "img0.png")])
    labels = _read_written(tmp_path, pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=index, columns=_wide_columns()))

    with pytest.raises(ValueError, match=r"CollectedData_Sc\.h5: .*has 4 parts"):
        _ = labels.labeled_data
    assert labels.to_raw_wide_df().shape == (1, 4)


def test_the_package_exports_the_long_model() -> None:
    from dlccore.io.labeled_data.long.model import LabeledData as Model

    assert LabeledData is Model


@pytest.mark.parametrize("filename", FIXTURES)
def test_the_raw_table_and_the_written_table_both_give_back_the_read_labels(filename: str) -> None:
    # from_wide_df interprets any wide form as a read does: the raw table as found, and the converged one written.
    labels = read_labeled_data(FIXTURES_DIR / filename)
    model = labels.labeled_data.to_long_df()

    from_raw = LabeledData.from_wide_df(labels.to_raw_wide_df()).to_long_df()
    assert labels.wide_header is not None
    from_written = LabeledData.from_wide_df(labels.labeled_data.to_wide_df(header=labels.wide_header)).to_long_df()

    pd.testing.assert_frame_equal(from_raw, model)
    pd.testing.assert_frame_equal(from_written, model)


def test_a_wide_table_without_a_model_is_refused_with_the_facts() -> None:
    columns = pd.MultiIndex.from_tuples([("Sc", "nose", "x")], names=["scorer", "bodypart", "coord"])

    with pytest.raises(ValueError, match="Header levels"):
        LabeledData.from_wide_df(pd.DataFrame([[1.0]], index=["labeled-data/v1/img0.png"], columns=columns))


@pytest.mark.parametrize("filename", ["single_animal_human.h5", "multi_animal_unique_bodyparts.csv"])
def test_a_file_exposes_its_stored_facts_read_only(filename: str) -> None:
    labels = read_labeled_data(FIXTURES_DIR / filename)
    stored = labels._stored

    assert labels._key_selection is stored.key_selection
    assert (labels.writer_stamp, labels.writer_stamp_error) == (stored.writer_stamp, stored.writer_stamp_error)
    assert (labels._raw_header, labels._raw_row_index) == (stored.header, stored.row_index)
    with pytest.raises(AttributeError):
        labels._raw_header = stored.header  # type: ignore[misc]


@pytest.mark.parametrize(
    ("filename", "header"),
    [("single_animal_human.h5", WideHeader.THREE_LEVELS), ("multi_animal_human.h5", WideHeader.FOUR_LEVELS)],
    ids=["three_levels", "four_levels"],
)
def test_a_file_tells_the_header_it_is_stored_with(filename: str, header: WideHeader) -> None:
    assert read_labeled_data(FIXTURES_DIR / filename).wide_header is header


def test_a_file_with_an_unrecognised_header_has_no_wide_header(tmp_path: Path) -> None:
    columns = pd.MultiIndex.from_tuples([("Sc", "nose", "x")], names=["scorer", "bodypart", "coord"])
    path = tmp_path / "CollectedData_Sc.h5"
    pd.DataFrame([[1.0]], columns=columns, index=["labeled-data/s1/img0.png"]).to_hdf(path, key="df_with_missing")

    assert read_labeled_data(path).wide_header is None


def test_an_h5_file_has_a_key_selection_and_a_csv_none() -> None:
    # Control for the identity checks above: a fact that differs by container is not trivially None.
    assert read_labeled_data(FIXTURES_DIR / "single_animal_human.h5")._key_selection is not None
    assert read_labeled_data(FIXTURES_DIR / "multi_animal_unique_bodyparts.csv")._key_selection is None
