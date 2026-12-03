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

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import pandas as pd

from dlccore.io.labeled_data._wide.identifiers import KeypointIdentifier, KeypointIdentifiers
from dlccore.io.labeled_data.model import LIKELIHOOD_COORD, FramePath, KeypointDataFields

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
    _identifiers: KeypointIdentifiers | None = None

    def __post_init__(self) -> None:
        """Check the table against the contract, keeping a copy in frame then keypoint order, and its identifiers.

        Raises:
            ValueError: on the first broken rule: columns, dtypes, density, or identities; or identifiers that are
                missing for a table with no rows, or that disagree with the rows.
        """

        checked = _checked(self._df)
        object.__setattr__(self, "_df", checked)
        object.__setattr__(self, "_identifiers", _checked_identifiers(checked, self._identifiers))

    @classmethod
    def from_long_df(cls, df: pd.DataFrame, *, identifiers: KeypointIdentifiers | None = None) -> LabeledData:
        """Wrap a long table holding the contract.

        The data fields are always the table's value columns, so only the identifiers can be given.

        Args:
            df: One row per frame and keypoint, in either schema; any column and row order.
            identifiers: The table's keypoint identifiers. Required when ``df`` has no rows, which cannot name them;
                otherwise checked against the rows. Code that selects frames passes them, so selecting none keeps
                them.

        Raises:
            ValueError: on the first broken rule: columns, dtypes, density, or identities; if ``df`` has no rows
                and ``identifiers`` is not given; or if ``identifiers`` disagrees with ``df``.
        """

        return cls(df, identifiers)

    @classmethod
    def without_frames(cls, identifiers: KeypointIdentifiers, data_fields: KeypointDataFields) -> LabeledData:
        """Labels with these keypoints and no frames, as a labels file holding only its header.

        Args:
            identifiers: The keypoints' identifiers.
            data_fields: What each keypoint stores; with no table, nothing else can say.
        """

        identities = MULTI_ANIMAL_KEYPOINT_COLUMNS if identifiers.multi_animal else SINGLE_ANIMAL_KEYPOINT_COLUMNS
        empty = {name: pd.Categorical([], categories=pd.Index([], dtype=object)) for name in FRAME_COLUMNS + identities}
        empty |= {name: pd.Series([], dtype="float64") for name in data_fields.names}
        empty |= {name: pd.Series([], dtype="int64") for name in ORDER_COLUMNS}

        return cls(pd.DataFrame(empty), identifiers)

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
    def identifiers(self) -> KeypointIdentifiers:
        """The keypoints' identifiers, in order, also for labels with no frames; ``to_arrays().identifiers``."""

        return cast("KeypointIdentifiers", self._identifiers)

    @property
    def data_fields(self) -> KeypointDataFields:
        """What each keypoint stores: the table's value columns, also for labels with no frames."""

        return KeypointDataFields.make_2d(with_likelihood=LIKELIHOOD_COORD in self._df.columns)

    @property
    def frames(self) -> tuple[FramePath, ...]:
        """Each frame's path, in frame order; empty for labels with no frames. Two frames may share a path."""

        starts = self._df.drop_duplicates("frame_index")
        return tuple(zip(*(starts[name].astype(str) for name in FRAME_COLUMNS), strict=True))

    def select(self, *, frame_positions: Sequence[int]) -> LabeledData:
        """Labels for the selected frames in the order requested. Identifiers and data fields are unchanged.

        Args:
            frame_positions: Requested positions in ``frames``, each at most once.

        Raises:
            ValueError: If a position is out of range or given twice.
        """

        positions = list(frame_positions)
        n_frames = self._df["frame_index"].nunique()
        if outside := [p for p in positions if not 0 <= p < n_frames]:
            raise ValueError(f"Frame positions {outside} are out of range; the labels have {n_frames} frames.")
        if repeated := sorted(p for p, count in Counter(positions).items() if count > 1):
            raise ValueError(f"Frame positions {repeated} are given more than once; a frame is selected once.")

        renumbered = pd.Series(range(len(positions)), index=positions, dtype="int64")
        df = self._df[self._df["frame_index"].isin(positions)].copy()
        df["frame_index"] = df["frame_index"].map(renumbered).astype("int64")
        return LabeledData.from_long_df(df, identifiers=self.identifiers)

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


def identity_values(identifiers: Sequence[KeypointIdentifier], *, multi_animal: bool) -> dict[str, list[str | None]]:
    """The identity columns of ``identifiers``, one value per keypoint: the only place attributes become columns."""

    values = {
        "scorer": [k.scorer for k in identifiers],
        "individual": [k.individual for k in identifiers],
        "bodypart": [k.bodypart for k in identifiers],
    }
    columns = MULTI_ANIMAL_KEYPOINT_COLUMNS if multi_animal else SINGLE_ANIMAL_KEYPOINT_COLUMNS
    return {name: values[name] for name in columns}


def identifiers_of(identities: pd.DataFrame) -> tuple[KeypointIdentifier, ...]:
    """One ``KeypointIdentifier`` per row of a table holding the identity columns, in row order."""

    columns = {name: identities[name].astype(str).tolist() for name in identity_columns(identities)}
    individuals = columns.get("individual", [None] * len(identities))
    return tuple(
        KeypointIdentifier(scorer=s, individual=i, bodypart=b)
        for s, i, b in zip(columns["scorer"], individuals, columns["bodypart"], strict=True)
    )


def _checked(df: pd.DataFrame) -> pd.DataFrame:
    keypoint_columns = identity_columns(df)
    text_columns = FRAME_COLUMNS + keypoint_columns
    value_columns = KeypointDataFields.make_2d(with_likelihood=LIKELIHOOD_COORD in df.columns).names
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


def _checked_identifiers(df: pd.DataFrame, given: KeypointIdentifiers | None) -> KeypointIdentifiers:
    """Return the identifiers of a checked table: ``given`` if it agrees with the rows, else those the rows name.

    Raises:
        ValueError: If ``df`` has no rows and nothing is given, or ``given`` disagrees with the table on its keypoints,
            their order or individuals.
    """

    multi_animal = identity_columns(df) == MULTI_ANIMAL_KEYPOINT_COLUMNS

    if given is None:
        if df.empty:
            raise ValueError("The table has no rows, so it cannot name its keypoints; pass them as identifiers.")
        return KeypointIdentifiers(identifiers_of(df.iloc[: df["keypoint_index"].nunique()]))

    if given and given.multi_animal is not multi_animal:
        raise ValueError(
            f"The identifiers {'name' if given.multi_animal else 'do not name'} individuals; "
            f"the table {'has' if multi_animal else 'has no'} individual column."
        )
    if not df.empty:
        named = identifiers_of(df.iloc[: df["keypoint_index"].nunique()])
        if named != given.identifiers:
            first = next((i for i, (a, b) in enumerate(zip(named, given.identifiers, strict=False)) if a != b), None)
            detail = (
                f"{len(named)} keypoints in the table, {len(given)} given"
                if first is None
                else f"keypoint_index {first} is {named[first]} in the table, {given[first]} given"
            )
            raise ValueError(f"The identifiers disagree with the table: {detail}.")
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
