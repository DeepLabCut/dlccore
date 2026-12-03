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

"""``LabeledData``: every keypoint in every frame as one long table, and the contract it holds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import pandas as pd

from dlccore.io.labeled_data.model import LIKELIHOOD_COORD, POSITION_COORDS, Keypoint, LabeledDataKeypoints

if TYPE_CHECKING:
    from dlccore.io.labeled_data.arrays.from_long import LabeledDataArrays

FRAME_COLUMNS = ("folder", "dataset", "image")
SINGLE_ANIMAL_KEYPOINT_COLUMNS = ("scorer", "bodypart")
MULTI_ANIMAL_KEYPOINT_COLUMNS = ("scorer", "individual", "bodypart")
ORDER_COLUMNS = ("frame_index", "keypoint_index")

# 0.x carries no compatibility promise.
LabeledDataLongVersion = Literal["0.0"]
LABELED_DATA_LONG_VERSION: LabeledDataLongVersion = "0.0"


@dataclass(frozen=True, eq=False)
class LabeledData:
    """Every keypoint in every frame, one row each: dense, NaN where unlabeled, frozen.

    Stores its keypoints separately from the table, so labels with no frames keep their header's keypoints.
    When the table has rows, each frame lists exactly these keypoints, labeled or not, in the same order.
    Construction rejects a table with wrong columns, wrong dtypes or inconsistent keypoints, but never checks the
    coordinate values themselves: NaN (unlabeled) and infinite values are kept as given.
    Every method returns a new object, and the table itself is private.
    Compared and hashed by identity, as a DataFrame has neither value
    equality nor a hash.

    Methods convert only to forms built from core dependencies (the wide DataFrame, arrays). A format that needs an
    optional extra is converted by free functions in that format's own module, so this class never imports one.
    """

    _df: pd.DataFrame = field(repr=False)
    _keypoints: LabeledDataKeypoints | None = None

    def __post_init__(self) -> None:
        """Check the table against the contract, keeping a copy in frame then keypoint order, and its keypoints.

        Raises:
            ValueError: on the first broken rule: columns, dtypes, density, or identities; or keypoints that are
                missing for a table with no rows, or that disagree with the rows.
        """

        checked = _checked(self._df)
        object.__setattr__(self, "_df", checked)
        object.__setattr__(self, "_keypoints", _checked_keypoints(checked, self._keypoints))

    @classmethod
    def from_long_df(cls, df: pd.DataFrame, *, keypoints: LabeledDataKeypoints | None = None) -> LabeledData:
        """Wrap a long table holding the contract.

        Args:
            df: One row per frame and keypoint, in either schema; any column and row order.
            keypoints: The table's keypoints. Required when ``df`` has no rows, which cannot name them; otherwise
                checked against the rows. Code that selects frames passes them, so selecting none keeps them.

        Raises:
            ValueError: on the first broken rule: columns, dtypes, density, or identities; if ``df`` has no rows
                and ``keypoints`` is not given; or if ``keypoints`` disagrees with ``df``.
        """

        return cls(df, keypoints)

    @classmethod
    def without_frames(cls, keypoints: LabeledDataKeypoints) -> LabeledData:
        """Labels with these keypoints and no frames, as a labels file holding only its header.

        Args:
            keypoints: The keypoints, which also say whether a likelihood is stored.
        """

        identities = MULTI_ANIMAL_KEYPOINT_COLUMNS if keypoints.multi_animal else SINGLE_ANIMAL_KEYPOINT_COLUMNS
        values = POSITION_COORDS + ((LIKELIHOOD_COORD,) if keypoints.has_likelihood else ())
        empty = {name: pd.Categorical([], categories=pd.Index([], dtype=object)) for name in FRAME_COLUMNS + identities}
        empty |= {name: pd.Series([], dtype="float64") for name in values}
        empty |= {name: pd.Series([], dtype="int64") for name in ORDER_COLUMNS}

        return cls(pd.DataFrame(empty), keypoints)

    @classmethod
    def from_wide_df(cls, df: pd.DataFrame) -> LabeledData:
        """Build labels from a wide DataFrame, converting it as reading a file does.

        Args:
            df: A wide DataFrame in any layout DeepLabCut reads.

        Raises:
            ValueError: If ``df`` cannot be converted; see ``wide.to_long.wide_to_long`` for the cases.
        """

        from dlccore.io.labeled_data._wide.to_long import wide_df_to_long

        return wide_df_to_long(df)

    @property
    def keypoints(self) -> LabeledDataKeypoints:
        """The keypoints, in order, also for labels with no frames. ``to_arrays().keypoints`` is this object."""

        return cast("LabeledDataKeypoints", self._keypoints)

    def to_arrays(self) -> LabeledDataArrays:
        from dlccore.io.labeled_data.arrays.from_long import long_to_arrays

        return long_to_arrays(self)

    def to_wide_df(self) -> pd.DataFrame:
        from dlccore.io.labeled_data._wide.from_long import long_to_wide

        return long_to_wide(self)

    def to_long_df(self) -> pd.DataFrame:
        """A copy of the table, rows ordered by frame then keypoint."""
        return self._df.copy()


def identity_columns(df: pd.DataFrame) -> tuple[str, ...]:
    """The columns naming a keypoint: the only place that branches on single- or multi-animal."""

    return MULTI_ANIMAL_KEYPOINT_COLUMNS if "individual" in df.columns else SINGLE_ANIMAL_KEYPOINT_COLUMNS


def identity_values(keypoints: Sequence[Keypoint], *, multi_animal: bool) -> dict[str, list[str | None]]:
    """The identity columns of ``keypoints``, one value per keypoint: the only place attributes become columns."""

    values = {
        "scorer": [k.scorer for k in keypoints],
        "individual": [k.individual for k in keypoints],
        "bodypart": [k.bodypart for k in keypoints],
    }
    columns = MULTI_ANIMAL_KEYPOINT_COLUMNS if multi_animal else SINGLE_ANIMAL_KEYPOINT_COLUMNS
    return {name: values[name] for name in columns}


def keypoints_of(identities: pd.DataFrame) -> tuple[Keypoint, ...]:
    """One ``Keypoint`` per row of a table holding the identity columns, in row order."""

    columns = {name: identities[name].astype(str).tolist() for name in identity_columns(identities)}
    individuals = columns.get("individual", [None] * len(identities))
    return tuple(
        Keypoint(scorer=s, individual=i, bodypart=b)
        for s, i, b in zip(columns["scorer"], individuals, columns["bodypart"], strict=True)
    )


def _checked(df: pd.DataFrame) -> pd.DataFrame:
    keypoint_columns = identity_columns(df)
    text_columns = FRAME_COLUMNS + keypoint_columns
    value_columns = POSITION_COORDS + ((LIKELIHOOD_COORD,) if LIKELIHOOD_COORD in df.columns else ())
    expected = text_columns + value_columns + ORDER_COLUMNS

    if sorted(df.columns) != sorted(expected):
        raise ValueError(f"Columns are {sorted(df.columns)}; this schema needs exactly {sorted(expected)}.")

    for column in text_columns:
        dtype = df[column].dtype
        if not isinstance(dtype, pd.CategoricalDtype) or not all(isinstance(c, str) for c in dtype.categories):
            raise ValueError(f"Column {column!r} is {dtype}; it must be categorical with text categories.")
        if df[column].isna().any():
            row = df.index[df[column].isna()][0]
            raise ValueError(f"Column {column!r} is missing at row {row}; every row names its frame and keypoint.")
    for column in value_columns:
        if df[column].dtype != "float64":
            raise ValueError(f"Column {column!r} is {df[column].dtype}; it must be float64.")
    for column in ORDER_COLUMNS:
        if df[column].dtype != "int64":
            raise ValueError(f"Column {column!r} is {df[column].dtype}; it must be int64.")
    checked = df[list(expected)].sort_values(list(ORDER_COLUMNS)).reset_index(drop=True)
    _check_dense(checked)

    for index, identity in (("frame_index", FRAME_COLUMNS), ("keypoint_index", keypoint_columns)):
        disagreeing = checked.groupby(index, observed=True)[list(identity)].nunique() > 1
        if disagreeing.any(axis=None):
            value = disagreeing.any(axis=1).idxmax()
            columns = list(disagreeing.columns[disagreeing.loc[value]])
            raise ValueError(f"Rows with {index} {int(value)} disagree on {columns}.")

    keypoints = checked.drop_duplicates("keypoint_index")
    repeated = keypoints[keypoints.duplicated(list(keypoint_columns), keep=False)]
    if not repeated.empty:
        groups = repeated.groupby(list(keypoint_columns), observed=True)["keypoint_index"].apply(list)
        raise ValueError(f"keypoint_index values {groups.iloc[0]} all name the keypoint {groups.index[0]}.")

    # One representation per dataset: only the categories in use, in sorted order.
    for column in text_columns:
        used = checked[column].cat.remove_unused_categories()
        checked[column] = used.cat.reorder_categories(sorted(used.cat.categories))

    return checked


def _checked_keypoints(df: pd.DataFrame, given: LabeledDataKeypoints | None) -> LabeledDataKeypoints:
    """Return the keypoints of a checked table: ``given`` if it agrees with the rows, else those the rows name.

    Raises:
        ValueError: If ``df`` has no rows and nothing is given, or ``given`` disagrees with the table on its keypoints,
            their order, individuals or likelihood.
    """

    has_likelihood = LIKELIHOOD_COORD in df.columns
    multi_animal = identity_columns(df) == MULTI_ANIMAL_KEYPOINT_COLUMNS

    if given is None:
        if df.empty:
            raise ValueError("The table has no rows, so it cannot name its keypoints; pass them as keypoints.")
        return LabeledDataKeypoints(
            keypoints_of(df.iloc[: df["keypoint_index"].nunique()]), has_likelihood=has_likelihood
        )

    if given.has_likelihood is not has_likelihood:
        raise ValueError(
            f"The keypoints {'store' if given.has_likelihood else 'do not store'} a likelihood; "
            f"the table {'has' if has_likelihood else 'has no'} likelihood column."
        )
    if given and given.multi_animal is not multi_animal:
        raise ValueError(
            f"The keypoints {'name' if given.multi_animal else 'do not name'} individuals; "
            f"the table {'has' if multi_animal else 'has no'} individual column."
        )
    if not df.empty:
        named = keypoints_of(df.iloc[: df["keypoint_index"].nunique()])
        if named != given.keypoints:
            first = next((i for i, (a, b) in enumerate(zip(named, given.keypoints, strict=False)) if a != b), None)
            detail = (
                f"{len(named)} keypoints in the table, {len(given)} given"
                if first is None
                else f"keypoint_index {first} is {named[first]} in the table, {given[first]} given"
            )
            raise ValueError(f"The keypoints disagree with the table: {detail}.")
    return given


def _check_dense(df: pd.DataFrame) -> None:
    """Raise naming the first repeated, missing or out-of-range (frame_index, keypoint_index) pair, if any."""

    n_frames, n_keypoints = df["frame_index"].nunique(), df["keypoint_index"].nunique()
    dense = pd.MultiIndex.from_product([range(n_frames), range(n_keypoints)], names=list(ORDER_COLUMNS))
    actual = pd.MultiIndex.from_frame(df[list(ORDER_COLUMNS)])

    if actual.equals(dense):
        return

    offenders = (
        ("repeated", actual[actual.duplicated()]),
        ("missing", dense.difference(actual)),
        ("out of range", actual.difference(dense)),
    )
    first = "; ".join(f"{kind} {tuple(int(i) for i in pairs[0])}" for kind, pairs in offenders if len(pairs))
    raise ValueError(
        f"Rows must be dense, each frame_index 0..{n_frames - 1} with each keypoint_index 0..{n_keypoints - 1} exactly "
        f"once; first (frame_index, keypoint_index) {first}."
    )
