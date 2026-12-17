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

import re
import warnings
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from dlccore.io.labeled_data import KeypointDataFields, LabeledDataArrays, LabeledDataDescriptor
from dlccore.io.labeled_data.long.model import LABELED_DATA_LONG_VERSION, LabeledData

TEXT_COLUMNS = ("folder", "dataset", "image", "individual", "bodypart", "scope")
# What each long-format version holds, multi-animal with likelihood: columns in order, with their dtypes.
LONG_FORMATS = {
    "0.0": [
        *((column, "category") for column in TEXT_COLUMNS),
        ("x", "float32"),
        ("y", "float32"),
        ("likelihood", "float64"),
        ("frame_position", "int64"),
        ("keypoint_position", "int64"),
    ],
}


def _descriptor(*, multi: bool = False, likelihood: bool = False, unique: bool = False) -> LabeledDataDescriptor:
    return LabeledDataDescriptor(
        scorer="Sc",
        bodyparts=("nose", "tail"),
        individuals=("mouse1",) if multi else (),
        unique_bodyparts=("led",) if unique else (),
        data_fields=KeypointDataFields.make_2d(with_likelihood=likelihood),
    )


def _long(*, multi: bool = False, likelihood: bool = False, unique: bool = False) -> pd.DataFrame:
    """Two frames by the descriptor's keypoints, frame-major, with text columns categorical as the contract requires."""

    rows = []
    for frame_position, image in enumerate(("img0.png", "img1.png")):
        for keypoint_position, keypoint in enumerate(_descriptor(multi=multi, unique=unique).keypoints()):
            row = {
                "folder": "labeled-data",
                "dataset": "s1",
                "image": image,
                "individual": keypoint.individual,
                "bodypart": keypoint.bodypart,
                "scope": keypoint.scope.value,
                "x": 1.0 + frame_position,
                "y": np.nan,
                "likelihood": 0.5,
                "frame_position": frame_position,
                "keypoint_position": keypoint_position,
            }
            rows.append(row)
    df = pd.DataFrame(rows).astype({"x": "float32", "y": "float32"})
    if not multi:
        df = df.drop(columns="individual")
    if not likelihood:
        df = df.drop(columns="likelihood")
    for column in TEXT_COLUMNS:
        if column in df.columns:
            df[column] = df[column].astype("category")
    df["scope"] = df["scope"].astype(pd.CategoricalDtype(["individual", "unique"]))
    return df


def _labels(*, multi: bool = False, likelihood: bool = False, unique: bool = False) -> LabeledData:
    return LabeledData.from_long_df(
        _long(multi=multi, likelihood=likelihood, unique=unique),
        descriptor=_descriptor(multi=multi, likelihood=likelihood, unique=unique),
    )


@pytest.mark.parametrize("multi", [False, True], ids=["single", "multi"])
@pytest.mark.parametrize("likelihood", [False, True], ids=["xy", "likelihood"])
def test_a_table_holding_the_contract_is_wrapped_unchanged(*, multi: bool, likelihood: bool) -> None:
    # Control for every refusal below.
    df = _long(multi=multi, likelihood=likelihood)

    labels = LabeledData.from_long_df(df, descriptor=_descriptor(multi=multi, likelihood=likelihood))

    assert labels.descriptor == _descriptor(multi=multi, likelihood=likelihood)
    pd.testing.assert_frame_equal(labels.to_long_df(), df[labels.to_long_df().columns])


def test_the_descriptor_is_always_given() -> None:
    with pytest.raises(TypeError, match="descriptor"):
        LabeledData.from_long_df(_long())  # type: ignore[call-arg]


def test_rows_in_any_order_come_back_ordered_by_frame_then_keypoint() -> None:
    df = _long()

    labels = LabeledData.from_long_df(df.iloc[::-1], descriptor=_descriptor())

    pd.testing.assert_frame_equal(labels.to_long_df(), df[labels.to_long_df().columns])


def test_the_table_cannot_be_changed_through_its_view_or_its_attributes() -> None:
    labels = _labels()

    view = labels.to_long_df()
    view.loc[0, "x"] = 99.0

    assert labels.to_long_df().loc[0, "x"] == 1.0
    with pytest.raises(FrozenInstanceError):
        labels._df = _long()  # type: ignore[misc]


def test_constructing_directly_checks_the_contract_too() -> None:
    with pytest.raises(ValueError, match="Columns"):
        LabeledData(_long().drop(columns="bodypart"), _descriptor())


def test_categories_are_canonical_whatever_the_caller_built() -> None:
    # One dataset, one representation: unused categories dropped, the rest sorted.
    canonical = _labels().to_long_df()
    df = _long()
    df["bodypart"] = df["bodypart"].cat.add_categories(["ghost"]).cat.reorder_categories(["tail", "ghost", "nose"])

    built = LabeledData.from_long_df(df, descriptor=_descriptor()).to_long_df()

    pd.testing.assert_frame_equal(built, canonical)
    assert list(built["bodypart"].cat.categories) == ["nose", "tail"]


def _drop_column(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns="bodypart")


def _add_column(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(scorer=pd.Categorical(["Sc"] * len(df)))


def _text_as_object(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(image=df["image"].astype(object))


def _numeric_categories(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(dataset=pd.Categorical([1, 1, 1, 1]))


def _missing_text(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(bodypart=df["bodypart"].where(df.index != 0))


def _integer_values(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(x=df["x"].astype("int64"))


def _float64_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    # The long table is not cast: only the wide reader and from_arrays read other types as the column's.
    return df.assign(x=df["x"].astype("float64"))


def _float_order(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(frame_position=df["frame_position"].astype("float64"))


def _row_missing(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(index=3)


def _row_repeated(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([df, df.iloc[[0]]])


def _index_skipped(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(frame_position=df["frame_position"] * 2)


def _keypoint_out_of_range(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(keypoint_position=df["keypoint_position"] + 1)


def _frame_parts_disagree(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(image=pd.Categorical(["img0.png", "other.png", "img1.png", "img1.png"]))


def _keypoint_names_disagree(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(bodypart=pd.Categorical(["nose", "tail", "ear", "tail"]))


def _two_indices_one_keypoint(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(bodypart=pd.Categorical(["nose"] * 4))


def _drop_scope(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns="scope")


def _scope_as_object(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(scope=df["scope"].astype(object))


def _missing_scope(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(scope=df["scope"].where(df.index != 0))


def _scope_disagrees(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(scope=pd.Categorical(["individual", "unique", "individual", "individual"]))


@pytest.mark.parametrize(
    ("break_contract", "message"),
    [
        (_drop_column, "Columns"),
        (_add_column, "Columns"),
        (_text_as_object, "categorical"),
        (_numeric_categories, "categorical"),
        (_missing_text, "missing at row 0"),
        (_integer_values, "Column 'x' is int64; it must be float32."),
        (_float64_coordinates, "Column 'x' is float64; it must be float32."),
        (_float_order, "int64"),
        (_row_missing, re.escape("missing (1, 1)")),
        (_row_repeated, re.escape("repeated (0, 0)")),
        (_index_skipped, re.escape("missing (1, 0); out of range (2, 0)")),
        (_keypoint_out_of_range, re.escape("missing (0, 0); out of range (0, 2)")),
        (_frame_parts_disagree, re.escape("frame_position 0 disagree on ['image']")),
        (_keypoint_names_disagree, "Row 2 has bodypart 'ear'; keypoint_position 0 is"),
        (_two_indices_one_keypoint, "Row 1 has bodypart 'nose'; keypoint_position 1 is"),
        (_drop_scope, "Columns"),
        (_scope_as_object, "Column 'scope' is object; it must be categorical"),
        (_missing_scope, "Column 'scope' is missing at row 0"),
        (_scope_disagrees, "Row 1 has scope 'unique'; keypoint_position 1 is"),
    ],
)
def test_a_table_breaking_the_contract_is_refused_with_the_rule(
    break_contract: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        LabeledData.from_long_df(break_contract(_long()), descriptor=_descriptor())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"bodyparts": ("tail", "nose")}, "Row 0 has bodypart 'nose'; keypoint_position 0 is"),
        ({"bodyparts": ("nose", "ear")}, "Row 1 has bodypart 'tail'; keypoint_position 1 is"),
        ({"individuals": ("mouse2",)}, "Row 0 has individual 'mouse1'; keypoint_position 0 is"),
        ({"unique_bodyparts": ("corner",)}, "Row 2 has bodypart 'led'; keypoint_position 2 is"),
        ({"unique_bodyparts": ()}, re.escape("out of range (0, 2)")),
        ({"data_fields": KeypointDataFields.make_2d(with_likelihood=True)}, "Columns"),
        ({"individuals": (), "unique_bodyparts": ()}, "Columns"),
    ],
    ids=["bodyparts_order", "bodyparts", "individuals", "unique_bodyparts", "no_unique", "data_fields", "single"],
)
def test_a_descriptor_disagreeing_with_the_rows_is_refused(changes: dict[str, object], message: str) -> None:
    descriptor = replace(_descriptor(multi=True, unique=True), **changes)

    with pytest.raises(ValueError, match=message):
        LabeledData.from_long_df(_long(multi=True, unique=True), descriptor=descriptor)


def test_a_unique_bodypart_naming_the_individual_scope_is_refused() -> None:
    df = _long(multi=True, unique=True)
    df["scope"] = pd.Categorical(["individual"] * len(df))

    with pytest.raises(ValueError, match="Row 2 has scope 'individual'; keypoint_position 2 is"):
        LabeledData.from_long_df(df, descriptor=_descriptor(multi=True, unique=True))


@pytest.mark.parametrize(("multi", "unique"), [(False, False), (True, True)], ids=["single", "multi_unique"])
def test_scope_always_holds_every_scope_as_categories_in_declaration_order(*, multi: bool, unique: bool) -> None:
    # A closed vocabulary: tables from any labels concatenate without widening the categories.
    df = _long(multi=multi, unique=unique)
    df["scope"] = df["scope"].cat.set_categories(["unique", "ghost", "individual"])

    long = LabeledData.from_long_df(df, descriptor=_descriptor(multi=multi, unique=unique)).to_long_df()

    assert list(long["scope"].cat.categories) == ["individual", "unique"]
    assert LabeledData.without_frames(_descriptor()).to_long_df()["scope"].cat.categories.tolist() == [
        "individual",
        "unique",
    ]


def test_a_unique_bodypart_has_no_individual() -> None:
    labels = _labels(multi=True, unique=True)
    long = labels.to_long_df()

    assert long.loc[long["bodypart"] == "led", "individual"].isna().all()
    assert long.loc[long["bodypart"] != "led", "individual"].notna().all()
    assert "scorer" not in long.columns


def test_a_missing_individual_is_refused_where_the_descriptor_names_an_animal() -> None:
    df = _long(multi=True, unique=True)
    df["individual"] = df["individual"].where(df.index != 0)

    with pytest.raises(ValueError, match="Row 0 has individual None; keypoint_position 0 is"):
        LabeledData.from_long_df(df, descriptor=_descriptor(multi=True, unique=True))


def test_a_unique_bodypart_naming_an_individual_is_refused() -> None:
    df = _long(multi=True, unique=True)
    df["individual"] = df["individual"].fillna("mouse1")

    with pytest.raises(ValueError, match="Row 2 has individual 'mouse1'; keypoint_position 2 is"):
        LabeledData.from_long_df(df, descriptor=_descriptor(multi=True, unique=True))


def _distinct_values(labels: LabeledData) -> LabeledData:
    """The labels with a different x, y and likelihood at every frame and keypoint, so a misplaced value shows."""

    arrays = labels.to_arrays()
    xy = np.arange(arrays.xy.size, dtype="float32").reshape(arrays.xy.shape)
    likelihood = arrays.likelihood
    if likelihood is not None:
        likelihood = -np.arange(likelihood.size, dtype="float64").reshape(likelihood.shape)
    return LabeledData.from_arrays(replace(arrays, xy=xy, likelihood=likelihood))


def test_selecting_bodyparts_by_scope_splits_the_keypoints_and_keeps_the_frames() -> None:
    labels = _distinct_values(_labels(multi=True, unique=True, likelihood=True))
    arrays = labels.to_arrays()
    n_per_individual = len(labels.descriptor.individuals) * len(labels.descriptor.bodyparts)

    per_individual, unique = labels.select_bodyparts_with_individuals(), labels.select_unique_bodyparts()

    assert per_individual.descriptor == replace(labels.descriptor, unique_bodyparts=())
    assert unique.descriptor == replace(labels.descriptor, bodyparts=())
    assert per_individual.frames == unique.frames == labels.frames
    np.testing.assert_array_equal(per_individual.to_arrays().xy, arrays.xy[:, :n_per_individual])
    np.testing.assert_array_equal(unique.to_arrays().xy, arrays.xy[:, n_per_individual:])
    np.testing.assert_array_equal(unique.to_arrays().likelihood, arrays.likelihood[:, n_per_individual:])


@pytest.mark.parametrize("multi", [False, True], ids=["single", "multi"])
def test_labels_without_unique_bodyparts_are_all_bodyparts_with_individuals(multi: bool) -> None:
    labels = _labels(multi=multi)

    assert labels.select_bodyparts_with_individuals().descriptor == labels.descriptor
    pd.testing.assert_frame_equal(labels.select_bodyparts_with_individuals().to_long_df(), labels.to_long_df())
    with pytest.raises(ValueError, match="no unique bodyparts"):
        labels.select_unique_bodyparts()


def test_labels_of_unique_bodyparts_only_have_no_bodyparts_with_individuals() -> None:
    labels = _labels(multi=True, unique=True).select_unique_bodyparts()

    with pytest.raises(ValueError, match=re.escape("no bodyparts per individual, only unique bodyparts ('led',)")):
        labels.select_bodyparts_with_individuals()


def test_splitting_labels_without_frames_keeps_the_split_descriptors() -> None:
    labels = LabeledData.without_frames(_descriptor(multi=True, unique=True))

    assert labels.select_bodyparts_with_individuals().descriptor == replace(labels.descriptor, unique_bodyparts=())
    assert labels.select_unique_bodyparts().descriptor == replace(labels.descriptor, bodyparts=())
    assert labels.select_unique_bodyparts().frames == ()


def _three_mice() -> LabeledData:
    descriptor = replace(_descriptor(multi=True, unique=True), individuals=("mouse1", "mouse2", "mouse3"))
    arrays = LabeledDataArrays(
        frames=(FRAME_0, FRAME_1),
        descriptor=descriptor,
        xy=np.arange(2 * len(descriptor.keypoints()) * 2, dtype="float32").reshape(2, -1, 2),
        likelihood=None,
    )
    return LabeledData.from_arrays(arrays)


def test_renaming_individuals_keeps_the_others_their_order_and_the_values() -> None:
    labels = _three_mice()

    renamed = labels.rename_individuals({"mouse2": "rat"})

    assert renamed.descriptor == replace(labels.descriptor, individuals=("mouse1", "rat", "mouse3"))
    np.testing.assert_array_equal(renamed.to_arrays().xy, labels.to_arrays().xy)
    long = renamed.to_long_df()
    assert long.loc[long["scope"] == "unique", "individual"].isna().all()
    assert list(long["individual"].cat.categories) == ["mouse1", "mouse3", "rat"]


def test_individuals_can_swap_names() -> None:
    labels = _three_mice()

    swapped = labels.rename_individuals({"mouse1": "mouse2", "mouse2": "mouse1"})

    assert swapped.descriptor.individuals == ("mouse2", "mouse1", "mouse3")
    np.testing.assert_array_equal(swapped.to_arrays().xy, labels.to_arrays().xy)


def test_renaming_no_individual_gives_the_same_labels() -> None:
    labels = _three_mice()

    pd.testing.assert_frame_equal(labels.rename_individuals({}).to_long_df(), labels.to_long_df())


def test_renaming_individuals_of_labels_without_frames_renames_the_descriptor() -> None:
    labels = LabeledData.without_frames(_descriptor(multi=True, unique=True))

    assert labels.rename_individuals({"mouse1": "rat"}).descriptor.individuals == ("rat",)


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ({"mouse9": "rat"}, "Individuals ['mouse9'] are not in the labels"),
        ({"mouse1": "mouse2"}, "individuals lists 'mouse2' 2 times"),
        ({"mouse1": ""}, "individuals has an empty name at position 0"),
        ({"mouse1": "single"}, "'single' cannot name an individual"),
    ],
    ids=["unknown", "collision", "empty", "single"],
)
def test_renaming_individuals_to_names_the_descriptor_refuses_is_refused(mapping: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        _three_mice().rename_individuals(mapping)


def test_grouping_on_identity_columns_keeps_the_unique_bodyparts() -> None:
    long = _labels(multi=True, unique=True).to_long_df()

    dropped = long.groupby(["individual", "bodypart"], observed=True).size()
    kept = long.groupby(["individual", "bodypart"], observed=True, dropna=False).size()

    assert len(dropped) == 2  # control: pandas' default drops the unique bodypart
    assert len(kept) == 3


def test_a_table_with_no_rows_is_labels_without_frames() -> None:
    labels = LabeledData.from_long_df(_long().iloc[:0], descriptor=_descriptor())

    assert labels.descriptor == _descriptor()
    assert labels.to_long_df().empty


@pytest.mark.parametrize(("multi", "likelihood"), [(False, False), (True, False), (False, True), (True, True)])
def test_labels_without_frames_have_the_full_tables_columns_and_no_rows(multi: bool, likelihood: bool) -> None:
    full = _labels(multi=multi, likelihood=likelihood)

    empty = LabeledData.without_frames(full.descriptor)

    assert empty.descriptor == full.descriptor
    assert empty.to_long_df().empty

    def schema(labels: LabeledData) -> list[tuple[str, str]]:
        return [(column, str(dtype)) for column, dtype in labels.to_long_df().dtypes.items()]

    assert schema(empty) == schema(full)


FRAME_0 = ("labeled-data", "s1", "img0.png")
FRAME_1 = ("labeled-data", "s1", "img1.png")


def test_frames_are_the_frame_paths_in_frame_order() -> None:
    labels = _labels()

    assert labels.frames == (FRAME_0, FRAME_1)
    assert LabeledData.without_frames(labels.descriptor).frames == ()


def test_selecting_frames_keeps_them_in_the_order_given_with_their_values() -> None:
    labels = _labels(multi=True, likelihood=True)

    selected = labels.select_frames(positions=[1, 0])

    assert selected.frames == (FRAME_1, FRAME_0)
    assert selected.descriptor == labels.descriptor
    np.testing.assert_array_equal(selected.to_arrays().xy, labels.to_arrays().xy[[1, 0]])


@pytest.mark.parametrize("likelihood", [False, True], ids=["xy", "likelihood"])
def test_selecting_no_frame_keeps_the_descriptor(likelihood: bool) -> None:
    labels = _labels(multi=True, likelihood=likelihood)

    selected = labels.select_frames(positions=[])

    assert selected.frames == ()
    assert selected.descriptor == labels.descriptor


def _listing_frame_0_twice(build: str) -> LabeledData:
    if build == "from_long_df":
        df = _long()
        df["image"] = pd.Categorical(["img0.png"] * len(df))
        return LabeledData.from_long_df(df, descriptor=_descriptor())
    return LabeledData.from_arrays(replace(_labels().to_arrays(), frames=(FRAME_0, FRAME_0)))


@pytest.mark.parametrize("build", ["from_long_df", "from_arrays"])
def test_labels_listing_a_frame_twice_have_no_model(build: str) -> None:
    # As dropduplicatesinannotatinfiles would repair: keeping one copy picks its values, which the model never does.
    with pytest.raises(ValueError, match=re.escape(f"Frame {FRAME_0} is at frame_positions [0, 1]")):
        _listing_frame_0_twice(build)


def test_frames_are_the_same_only_when_their_parts_are_equal_as_text() -> None:
    # On a case-insensitive filesystem both may name one image; that is a project fact, not the labels'.
    df = _long()
    df["image"] = pd.Categorical(df["image"].astype(str).replace({"img1.png": "IMG0.png"}))

    labels = LabeledData.from_long_df(df, descriptor=_descriptor())

    assert labels.frames == (FRAME_0, ("labeled-data", "s1", "IMG0.png"))


@pytest.mark.parametrize(
    ("positions", "message"),
    [([2], "Frame positions [2] are out of range"), ([-1], "[-1] are out of range"), ([0, 0], "[0] are given more")],
)
def test_selecting_a_frame_that_is_not_there_or_twice_is_refused(positions: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        _labels().select_frames(positions=positions)


@pytest.mark.parametrize(
    ("multi", "unique", "likelihood"),
    [(False, False, False), (False, False, True), (True, False, False), (True, True, True)],
    ids=["single", "single_likelihood", "multi", "multi_unique_likelihood"],
)
def test_labels_from_their_arrays_are_the_same_labels(*, multi: bool, unique: bool, likelihood: bool) -> None:
    labels = _labels(multi=multi, unique=unique, likelihood=likelihood)

    rebuilt = LabeledData.from_arrays(labels.to_arrays())

    assert rebuilt.descriptor == labels.descriptor
    pd.testing.assert_frame_equal(rebuilt.to_long_df(), labels.to_long_df())


def test_arrays_with_no_frames_are_labels_without_frames() -> None:
    labels = LabeledData.without_frames(_descriptor(multi=True, unique=True, likelihood=True))

    rebuilt = LabeledData.from_arrays(labels.to_arrays())

    assert rebuilt.descriptor == labels.descriptor
    pd.testing.assert_frame_equal(rebuilt.to_long_df(), labels.to_long_df())


@pytest.mark.parametrize(
    ("frame", "message"),
    [(("s1", "img0.png"), "has 2 parts"), (("labeled-data", "s1", 0), "must be categorical with text categories")],
    ids=["two_parts", "number"],
)
def test_arrays_whose_frames_are_not_text_paths_are_refused(frame: tuple[object, ...], message: str) -> None:
    arrays = _labels().to_arrays()

    with pytest.raises(ValueError, match=message):
        LabeledData.from_arrays(replace(arrays, frames=(FRAME_0, frame)))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_float_arrays_give_each_columns_type_quietly(dtype: str) -> None:
    arrays = _labels(likelihood=True).to_arrays()
    as_dtype = replace(arrays, xy=arrays.xy.astype(dtype), likelihood=arrays.likelihood.astype(dtype))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rebuilt = LabeledData.from_arrays(as_dtype)

    assert [str(t) for t in rebuilt.to_long_df()[["x", "y", "likelihood"]].dtypes] == ["float32", "float32", "float64"]
    assert (rebuilt.to_arrays().xy.dtype, rebuilt.to_arrays().likelihood.dtype) == ("float32", "float64")


def test_selecting_frames_keeps_each_columns_type() -> None:
    selected = _labels(likelihood=True).select_frames(positions=[0]).to_arrays()

    assert (selected.xy.dtype, selected.likelihood.dtype) == ("float32", "float64")


@pytest.mark.parametrize("dtype", ["int64", "float16"])
def test_integer_or_float16_arrays_give_each_columns_type_with_a_warning(dtype: str) -> None:
    arrays = _labels().to_arrays()

    with pytest.warns(UserWarning) as warned:
        rebuilt = LabeledData.from_arrays(replace(arrays, xy=np.nan_to_num(arrays.xy).astype(dtype)))

    assert [str(w.message) for w in warned] == [
        f"Coordinate {c!r}: stored as ['{dtype}']; read as float32." for c in ("x", "y")
    ]
    assert rebuilt.to_arrays().xy.dtype == "float32"


@pytest.mark.parametrize("dtype", ["complex128", "bool"])
def test_arrays_of_a_type_labels_do_not_read_are_refused(dtype: str) -> None:
    arrays = _labels().to_arrays()

    with pytest.raises(ValueError, match=rf"stored as \['{dtype}'\]"):
        LabeledData.from_arrays(replace(arrays, xy=arrays.xy.astype(dtype)))


def test_the_long_format_changes_only_with_its_version() -> None:
    held = _labels(multi=True, likelihood=True).to_long_df()

    assert [(column, str(dtype)) for column, dtype in held.dtypes.items()] == LONG_FORMATS[LABELED_DATA_LONG_VERSION]
