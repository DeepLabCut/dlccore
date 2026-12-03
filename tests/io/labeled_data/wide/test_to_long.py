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

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dlccore.io.labeled_data import KeypointDataFields, LabeledDataDescriptor, WideHeader
from dlccore.io.labeled_data._wide.storage import read_wide_labeled_data
from dlccore.io.labeled_data._wide.to_long import wide_df_to_long, wide_to_long
from dlccore.io.labeled_data.long.model import LabeledData

FIXTURES_DIR = Path(__file__).parents[2] / "fixtures" / "labeled_data"
FIXTURES = sorted(path.name for path in FIXTURES_DIR.glob("*") if path.suffix in {".h5", ".csv"})
THREE_LEVEL_NAMES = WideHeader.THREE_LEVELS.level_names
FOUR_LEVEL_NAMES = WideHeader.FOUR_LEVELS.level_names


def _long(columns: list[tuple[str, ...]], rows: list[list[object]], index: object, names: list[str]) -> LabeledData:
    # Built in memory: what is under test is the conversion, not a container.
    df = pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(columns, names=names), index=index)
    return wide_df_to_long(df)


def _single_animal(rows: list[list[object]], index: object, coords: tuple[str, ...] = ("x", "y")) -> LabeledData:
    columns = [("Sc", bodypart, coord) for bodypart in ("nose", "tail") for coord in coords]
    return _long(columns, rows, index, THREE_LEVEL_NAMES)


FLAT = ["labeled-data/s1/img0.png", "labeled-data/s1/img1.png"]


def test_every_fixture_is_found() -> None:
    # Control: an empty glob would let the parametrized test below pass by running nothing.
    assert len(FIXTURES) == 10


@pytest.mark.parametrize("name", FIXTURES)
def test_every_fixture_has_a_model_with_one_row_per_frame_and_keypoint(name: str) -> None:
    storage = read_wide_labeled_data(FIXTURES_DIR / name)

    long = wide_to_long(storage.dataframe, storage.header, storage.row_index).to_long_df()

    assert storage.identifiers is not None
    assert len(long) == len(storage.dataframe) * len(storage.identifiers)


def test_values_are_taken_frame_major_and_as_stored() -> None:
    long = _single_animal([[1.0, 2.0, 3.0, np.nan], [5.0, 6.0, 7.0, 8.0]], FLAT).to_long_df()

    assert long[["image", "bodypart"]].astype(str).values.tolist() == [
        ["img0.png", "nose"],
        ["img0.png", "tail"],
        ["img1.png", "nose"],
        ["img1.png", "tail"],
    ]
    np.testing.assert_array_equal(long[["x", "y"]].to_numpy(), [[1.0, 2.0], [3.0, np.nan], [5.0, 6.0], [7.0, 8.0]])


def test_a_reordered_header_gives_the_same_model() -> None:
    # Columns are taken by classified position, never by level values.
    ordered = _single_animal([[1.0, 2.0, 3.0, 4.0]], FLAT[:1]).to_long_df()
    columns = [("Sc", "nose", "x"), ("Sc", "tail", "y"), ("Sc", "nose", "y"), ("Sc", "tail", "x")]

    reordered = _long(columns, [[1.0, 4.0, 2.0, 3.0]], FLAT[:1], THREE_LEVEL_NAMES).to_long_df()

    pd.testing.assert_frame_equal(reordered, ordered)


def test_bodyparts_under_single_become_unique_bodyparts_with_no_individual() -> None:
    columns = [("Sc", "mouse1", "nose", "x"), ("Sc", "mouse1", "nose", "y"), ("Sc", "single", "box", "x")]
    columns.append(("Sc", "single", "box", "y"))

    labels = _long(columns, [[1.0, 2.0, 3.0, 4.0]], FLAT[:1], FOUR_LEVEL_NAMES)

    assert labels.descriptor == LabeledDataDescriptor(
        scorer="Sc",
        bodyparts=("nose",),
        individuals=("mouse1",),
        unique_bodyparts=("box",),
        data_fields=KeypointDataFields.make_2d(with_likelihood=False),
    )
    individuals = labels.to_long_df()["individual"]
    assert individuals.iloc[0] == "mouse1"
    assert pd.isna(individuals.iloc[1])


def test_keypoints_are_in_the_descriptors_order_whatever_the_headers() -> None:
    # Unique bodyparts first and individuals interleaved, as a hand-edited file may store them.
    columns = [
        ("Sc", individual, bodypart, coord)
        for individual, bodypart in [("single", "box"), ("m1", "nose"), ("m2", "nose"), ("m1", "tail"), ("m2", "tail")]
        for coord in ("x", "y")
    ]
    rows = [[float(value) for value in range(10)]]

    long = _long(columns, rows, FLAT[:1], FOUR_LEVEL_NAMES).to_long_df()

    individuals = [None if pd.isna(i) else i for i in long["individual"]]
    assert list(zip(individuals, long["bodypart"], strict=True)) == [
        ("m1", "nose"),
        ("m1", "tail"),
        ("m2", "nose"),
        ("m2", "tail"),
        (None, "box"),
    ]
    assert long["x"].tolist() == [2.0, 6.0, 4.0, 8.0, 0.0]


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        (
            [
                ("Sc", "m1", "nose", "x"),
                ("Sc", "m1", "nose", "y"),
                ("Other", "m1", "tail", "x"),
                ("Other", "m1", "tail", "y"),
            ],
            "2 scorers",
        ),
        (
            [
                ("Sc", individual, bodypart, coord)
                for individual, bodypart in [("m1", "nose"), ("m1", "tail"), ("m2", "nose")]
                for coord in ("x", "y")
            ],
            "pairs",
        ),
        (
            [("Sc", individual, "nose", coord) for individual in ("m1", "") for coord in ("x", "y")],
            "every individual has a name",
        ),
    ],
    ids=["several_scorers", "ragged", "empty_individual"],
)
def test_a_header_with_no_descriptor_has_no_model(columns: list[tuple[str, ...]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _long(columns, [[1.0] * len(columns)], FLAT[:1], FOUR_LEVEL_NAMES)


def test_a_likelihood_is_kept_when_every_keypoint_stores_one() -> None:
    labels = _single_animal([[1.0, 2.0, 0.5, 3.0, 4.0, 0.25]], FLAT[:1], coords=("x", "y", "likelihood"))

    assert labels.descriptor.data_fields.has_likelihood
    assert labels.to_long_df()["likelihood"].tolist() == [0.5, 0.25]


def test_path_parts_and_flat_paths_give_the_same_frames() -> None:
    parts = pd.MultiIndex.from_tuples([tuple(path.split("/")) for path in FLAT])
    rows = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]

    pd.testing.assert_frame_equal(_single_animal(rows, parts).to_long_df(), _single_animal(rows, FLAT).to_long_df())


def test_an_integer_frame_part_becomes_text() -> None:
    # A dataset folder named by a number; DeepLabCut's guarantee_multiindex_rows casts it the same way.
    index = pd.MultiIndex.from_tuples([("labeled-data", 2019, "img0.png")])

    long = _single_animal([[1.0, 2.0, 3.0, 4.0]], index).to_long_df()

    assert long["dataset"].astype(str).tolist() == ["2019", "2019"]


def test_names_stored_as_integers_become_text_and_keep_their_values() -> None:
    columns = [
        (123, individual, bodypart, coord) for individual, bodypart in ((1, 10), (2, 10)) for coord in ("x", "y")
    ]

    labels = _long(columns, [[1.0, 2.0, 3.0, 4.0]], FLAT[:1], FOUR_LEVEL_NAMES)  # type: ignore[arg-type]

    long = labels.to_long_df()
    assert (labels.descriptor.scorer, labels.descriptor.individuals) == ("123", ("1", "2"))
    assert long["individual"].astype(str).tolist() == ["1", "2"]
    assert long[["x", "y"]].to_numpy().tolist() == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.parametrize(
    "index",
    [
        pd.MultiIndex.from_tuples([("labeled-data", "s1", "img0.png")] * 2),
        ["labeled-data/s1/img0.png", "labeled-data\\s1\\img0.png"],
        pd.MultiIndex.from_tuples([("labeled-data", 2019, "img0.png"), ("labeled-data", "2019", "img0.png")]),
    ],
    ids=["same_parts", "flat_paths_with_either_separator", "integer_and_text_part"],
)
def test_a_table_listing_a_frame_twice_has_no_model(index: object) -> None:
    # Compared once read as frames: a separator or an integer part is how a frame is stored, not which it is.
    with pytest.raises(ValueError, match=r"is at frame_positions \[0, 1\]; each frame is listed once"):
        _single_animal([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], index)


def test_storage_frames_and_the_long_model_agree_on_an_integer_frame_part(tmp_path: Path) -> None:
    # Both read frame parts through frame_part_as_text: one policy, so the two can never disagree on a frame.
    index = pd.MultiIndex.from_tuples([("labeled-data", 2019, "img0.png")])
    df = pd.DataFrame(
        [[1.0, 2.0]],
        index=index,
        columns=pd.MultiIndex.from_tuples([("Sc", "nose", "x"), ("Sc", "nose", "y")], names=THREE_LEVEL_NAMES),
    )
    df.to_hdf(tmp_path / "CollectedData_Sc.h5", key="df_with_missing", mode="w")
    storage = read_wide_labeled_data(tmp_path / "CollectedData_Sc.h5")

    long = wide_to_long(storage.dataframe, storage.header, storage.row_index).to_long_df()

    assert storage.frames == (tuple(long.loc[0, ["folder", "dataset", "image"]].astype(str)),)


def test_a_header_with_no_rows_is_a_model_holding_the_headers_keypoints() -> None:
    labels = _single_animal([], pd.Index([], dtype=object))

    assert labels.descriptor.bodyparts == ("nose", "tail")
    assert labels.to_long_df().empty
    assert labels.to_arrays().xy.shape == (0, 2, 2)


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (pd.MultiIndex.from_tuples([("labeled-data", "s1", "extra", "img0.png")]), "4 parts"),
        (pd.MultiIndex.from_tuples([("labeled-data", 2019.5, "img0.png")]), "neither text nor an integer"),
        (pd.MultiIndex.from_tuples([("labeled-data", True, "img0.png")]), "neither text nor an integer"),
        (pd.Index([0]), "entry 0 is not text"),
    ],
    ids=["four_parts", "float_part", "bool_part", "integer_index"],
)
def test_a_row_index_without_three_text_parts_has_no_model(index: object, message: str) -> None:
    rows = [[1.0, 2.0, 3.0, 4.0]] * len(index)

    with pytest.raises(ValueError, match=message):
        _single_animal(rows, index)


@pytest.mark.parametrize(
    ("coords", "rows", "message"),
    [
        (("x", "y", "z"), [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], "coordinates"),
        (("x", "y"), [["a", 2.0, 3.0, 4.0]], "not numeric"),
    ],
    ids=["triangulated_xyz", "text_value"],
)
def test_values_that_are_not_x_y_likelihood_numbers_have_no_model(
    coords: tuple[str, ...], rows: list[list[object]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _single_animal(rows, FLAT[:1], coords=coords)


def test_a_likelihood_on_some_keypoints_only_has_no_model() -> None:
    columns = [("Sc", "nose", "x"), ("Sc", "nose", "y"), ("Sc", "nose", "likelihood"), ("Sc", "tail", "x")]
    columns.append(("Sc", "tail", "y"))

    with pytest.raises(ValueError, match="likelihood") as raised:
        _long(columns, [[1.0, 2.0, 0.5, 3.0, 4.0]], FLAT[:1], THREE_LEVEL_NAMES)

    assert "'nose'" in str(raised.value)
    assert "'tail'" in str(raised.value)


def test_an_unrecognised_header_has_no_model() -> None:
    with pytest.raises(ValueError, match="Header levels"):
        _long([("Sc", "nose", "x")], [[1.0]], FLAT[:1], ["scorer", "bodypart", "coord"])


def _stored_as(
    dtypes: dict[tuple[str, str], str], coords: tuple[str, ...] = ("x", "y"), *, missing: bool = True
) -> pd.DataFrame:
    """Single-animal labels, two frames, every column float64 unless ``dtypes`` gives ``(bodypart, coord)`` another.

    The second frame is unlabeled (NaN) when ``missing``; integers cannot hold NaN.
    """
    columns = [("Sc", bodypart, coord) for bodypart in ("nose", "tail") for coord in coords]
    rows = [[1.0 + i for i in range(len(columns))], [np.nan if missing else 0.0] * len(columns)]
    df = pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(columns, names=THREE_LEVEL_NAMES), index=FLAT)
    if "likelihood" in coords:
        df.iloc[0, 2::3] = 0.5
    return df.astype({("Sc", *key): dtype for key, dtype in dtypes.items()})


def _every(coord: str, dtype: str) -> dict[tuple[str, str], str]:
    return {(bodypart, coord): dtype for bodypart in ("nose", "tail")}


XYL = ("x", "y", "likelihood")


@pytest.mark.parametrize(
    "dtypes",
    [
        _every("x", "float32") | _every("y", "float32") | _every("likelihood", "float32"),
        {},
        {("nose", "x"): "float32", ("tail", "likelihood"): "float32"},
    ],
    ids=["float32", "float64", "mixed"],
)
def test_float32_or_float64_values_are_read_as_each_columns_type_quietly(
    dtypes: dict[tuple[str, str], str],
) -> None:
    stored = _stored_as(dtypes, coords=XYL)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        labels = wide_df_to_long(stored)

    assert [str(t) for t in labels.to_long_df()[list(XYL)].dtypes] == ["float32", "float32", "float64"]
    arrays = labels.to_arrays()
    assert (arrays.xy.dtype, arrays.likelihood.dtype) == ("float32", "float64")
    # The wide view holds each column's type; values are unchanged, as each fits in float32.
    column_types = {column: "float64" if column[-1] == "likelihood" else "float32" for column in stored.columns}
    pd.testing.assert_frame_equal(
        labels.to_wide_df(header=WideHeader.THREE_LEVELS).reset_index(drop=True),
        stored.astype(column_types).reset_index(drop=True),
        check_exact=True,
    )


@pytest.mark.parametrize(
    ("dtypes", "missing"),
    [(_every("x", "float16") | _every("y", "float16"), True), (_every("x", "int64") | _every("y", "int64"), False)],
    ids=["float16", "integers"],
)
def test_float16_or_integer_values_are_read_as_each_columns_type_with_a_warning(
    dtypes: dict[tuple[str, str], str], missing: bool
) -> None:
    stored = _stored_as(dtypes, missing=missing)
    stored_type = next(iter(dtypes.values()))

    with pytest.warns(UserWarning) as warned:
        labels = wide_df_to_long(stored)

    assert [str(w.message) for w in warned] == [
        f"Coordinate {c!r}: stored as ['{stored_type}']; read as float32." for c in ("x", "y")
    ]

    assert [str(t) for t in labels.to_long_df()[["x", "y"]].dtypes] == ["float32", "float32"]
    np.testing.assert_array_equal(labels.to_arrays().xy[0], stored.iloc[0].to_numpy(dtype="float32").reshape(2, 2))
