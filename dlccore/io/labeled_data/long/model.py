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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from dlccore.io.labeled_data.model import (
    LIKELIHOOD_COORD,
    POSITION_COORDS,
    VALUE_DTYPES,
    BodypartScope,
    FramePath,
    KeypointName,
    LabeledDataDescriptor,
    value_dtype,
)

if TYPE_CHECKING:
    from dlccore.io.labeled_data._wide.header import WideHeader
    from dlccore.io.labeled_data.arrays.from_long import LabeledDataArrays

FRAME_COLUMNS = ("folder", "dataset", "image")
SINGLE_ANIMAL_KEYPOINT_COLUMNS = ("bodypart", "scope")
MULTI_ANIMAL_KEYPOINT_COLUMNS = ("individual", "bodypart", "scope")
SCOPE_DTYPE = pd.CategoricalDtype([scope.value for scope in BodypartScope])  # Closed vocabulary. Uses pandas for now.

# Positions in this collection, 0..n-1: in ``frames`` and in ``descriptor.keypoints()``.
# A property of the labels as they are in memory.
# Does not refer to a specific frame or keypoint, as an operation returning new labels renumbers them.
ORDER_COLUMNS = ("frame_position", "keypoint_position")

# 0.x carries no compatibility promise.
LabeledDataLongVersion = Literal["0.0"]
LABELED_DATA_LONG_VERSION: LabeledDataLongVersion = "0.0"


@dataclass(frozen=True, eq=False)
class LabeledData:
    """Every keypoint in every frame, one row each: dense, NaN where unlabeled, frozen.

    Stores its descriptor separately from the table, so labels with no frames keep their header's keypoints.
    When the table has rows, each frame lists exactly ``descriptor.keypoints()``, labeled or not, in that order.
    Construction rejects a table with wrong columns, wrong dtypes, inconsistent keypoints or a frame listed twice
    (the same ``(folder, dataset, image)``, compared exactly), but never checks the
    coordinate values themselves: NaN (unlabeled) and infinite values are kept as given.
    Every method returns a new object, and the table itself is private.
    Compared and hashed by identity, as a DataFrame has neither value
    equality nor a hash.

    Methods convert only to forms built from core dependencies (the wide DataFrame, arrays). A format that needs an
    optional extra is converted by free functions in that format's own module, so this class never imports one.
    """

    _df: pd.DataFrame = field(repr=False)
    _descriptor: LabeledDataDescriptor

    def __post_init__(self) -> None:
        """Check the table against the contract and the descriptor, keeping a copy in frame then keypoint order.

        Raises:
            ValueError: on the first broken rule: columns, dtypes, density, keypoints that disagree with the
                descriptor, or a frame listed twice.
        """

        object.__setattr__(self, "_df", _checked(self._df, self._descriptor))

    @classmethod
    def from_long_df(cls, df: pd.DataFrame, *, descriptor: LabeledDataDescriptor) -> LabeledData:
        """Wrap a long table holding the contract.

        The table names no scorer, so the descriptor is always given; the rows are checked against it.

        Args:
            df: One row per frame and keypoint, in the descriptor's schema; any column and row order.
            descriptor: The labels' identity and data fields.
                For each row, ``individual`` / ``bodypart`` / ``scope`` must match
                ``descriptor.keypoints()[keypoint_position]``.

        Raises:
            ValueError: on the first broken rule: columns, dtypes, density, keypoints that disagree with
                ``descriptor``, or a frame listed twice.
        """

        return cls(df, descriptor)

    @classmethod
    def without_frames(cls, descriptor: LabeledDataDescriptor) -> LabeledData:
        """Labels with these keypoints and no frames, as a labels file holding only its header.

        Args:
            descriptor: The labels' identity and data fields.
        """

        identities = MULTI_ANIMAL_KEYPOINT_COLUMNS if descriptor.multi_animal else SINGLE_ANIMAL_KEYPOINT_COLUMNS
        empty = {name: pd.Categorical([], categories=pd.Index([], dtype=object)) for name in FRAME_COLUMNS + identities}
        empty |= {name: pd.Series([], dtype=VALUE_DTYPES[name]) for name in descriptor.data_fields.names}
        empty |= {name: pd.Series([], dtype="int64") for name in ORDER_COLUMNS}

        return cls(pd.DataFrame(empty), descriptor)

    @classmethod
    def from_arrays(cls, arrays: LabeledDataArrays) -> LabeledData:
        """Labels holding the arrays' values: the inverse of ``to_arrays()``.

        Each array's type is chosen by ``value_dtype``.

        Args:
            arrays: Frames, descriptor and values; NaN where unlabeled.

        Raises:
            ValueError: If a frame is not ``(folder, dataset, image)``, a frame part is not text, a frame is listed
                twice, or an array's type is one labels do not read (see ``value_dtype``).
        """

        if wrong := next((frame for frame in arrays.frames if len(frame) != len(FRAME_COLUMNS)), None):
            raise ValueError(f"Frame {wrong} has {len(wrong)} parts; a frame is {FRAME_COLUMNS}.")

        keypoints = arrays.descriptor.keypoints()
        frame_position = np.repeat(np.arange(len(arrays.frames), dtype="int64"), len(keypoints))
        keypoint_position = np.tile(np.arange(len(keypoints), dtype="int64"), len(arrays.frames))

        def text(values: Sequence[str | None]) -> pd.Categorical:
            categories = pd.Index(list(dict.fromkeys(v for v in values if v is not None)), dtype=object)
            return pd.Categorical(values, categories=categories)

        df = {name: text([frame[i] for frame in arrays.frames])[frame_position] for i, name in enumerate(FRAME_COLUMNS)}
        identities = identity_values(keypoints, multi_animal=arrays.descriptor.multi_animal)
        df |= {name: text(values)[keypoint_position] for name, values in identities.items()}
        xy_dtypes = {name: value_dtype(name, [arrays.xy.dtype]) for name in POSITION_COORDS}
        df |= {name: arrays.xy[..., i].astype(xy_dtypes[name]).ravel() for i, name in enumerate(POSITION_COORDS)}
        if arrays.likelihood is not None:
            likelihood_dtype = value_dtype(LIKELIHOOD_COORD, [arrays.likelihood.dtype])
            df[LIKELIHOOD_COORD] = arrays.likelihood.astype(likelihood_dtype).ravel()
        df |= {"frame_position": frame_position, "keypoint_position": keypoint_position}

        return cls(pd.DataFrame(df), arrays.descriptor)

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
    def descriptor(self) -> LabeledDataDescriptor:
        """Scorer, keypoints and data fields, also for labels with no frames; ``to_arrays().descriptor``."""

        return self._descriptor

    @property
    def frames(self) -> tuple[FramePath, ...]:
        """Each frame's path, in frame order, each listed once; empty for labels with no frames."""

        starts = self._df.drop_duplicates("frame_position")
        return tuple(zip(*(starts[name].astype(str) for name in FRAME_COLUMNS), strict=True))

    def select_frames(self, *, positions: Sequence[int]) -> LabeledData:
        """Labels for the selected frames in the order requested. The descriptor is unchanged.

        The selected frames are renumbered ``0..n-1`` in that order: ``positions[i]`` here is frame ``i`` there.

        Args:
            positions: Requested positions in ``frames``, each at most once.

        Raises:
            ValueError: If a position is out of range or given twice.
        """

        positions = list(positions)
        n_frames = self._df["frame_position"].nunique()
        if outside := [p for p in positions if not 0 <= p < n_frames]:
            raise ValueError(f"Frame positions {outside} are out of range; the labels have {n_frames} frames.")
        if repeated := sorted(p for p, count in Counter(positions).items() if count > 1):
            raise ValueError(f"Frame positions {repeated} are given more than once; a frame is selected once.")

        renumbered = pd.Series(range(len(positions)), index=positions, dtype="int64")
        df = self._df[self._df["frame_position"].isin(positions)].copy()
        df["frame_position"] = df["frame_position"].map(renumbered).astype("int64")
        return LabeledData.from_long_df(df, descriptor=self.descriptor)

    def select_bodyparts_with_individuals(self) -> LabeledData:
        """Labels for the bodyparts labeled for an individual. No unique bodyparts, frames unchanged.

        The descriptor keeps individuals and bodyparts, with ``unique_bodyparts`` empty.

        Raises:
            ValueError: If the labels have no bodyparts per individual, only unique bodyparts.
        """

        if not self.descriptor.bodyparts:
            raise ValueError(
                "The labels have no bodyparts per individual, only unique bodyparts "
                f"{self.descriptor.unique_bodyparts}."
            )
        df = self._df[self._df["scope"] == BodypartScope.INDIVIDUAL.value]
        return LabeledData.from_long_df(df, descriptor=replace(self.descriptor, unique_bodyparts=()))

    def select_unique_bodyparts(self) -> LabeledData:
        """Labels for the unique bodyparts. No bodyparts labeled per individual, frames unchanged.

        The descriptor keeps individuals and unique bodyparts, with ``bodyparts`` empty.

        Raises:
            ValueError: If the labels have no unique bodyparts.
        """

        if not self.descriptor.unique_bodyparts:
            raise ValueError("The labels have no unique bodyparts.")
        df = self._df[self._df["scope"] == BodypartScope.UNIQUE.value].copy()
        # Unique bodyparts follow every per-individual keypoint in descriptor.keypoints().
        df["keypoint_position"] -= len(self.descriptor.keypoints()) - len(self.descriptor.unique_bodyparts)
        return LabeledData.from_long_df(df, descriptor=replace(self.descriptor, bodyparts=()))

    def rename_individuals(self, mapping: Mapping[str, str]) -> LabeledData:
        """Provide new names for some individuals; the others are not changed, nor is the order.

        Args:
            mapping: From a current individual's name to its new name.

        Raises:
            ValueError: If a name in ``mapping`` is not an individual from the labels, or the descriptor refuses the
                new names (e.g. two individuals sharing one name,
                an empty name, or the ``UNIQUE_BODYPARTS_INDIVIDUAL`` sentinel).
        """

        if unknown := [name for name in mapping if name not in self.descriptor.individuals]:
            raise ValueError(
                f"Individuals {unknown} are not in the labels; their individuals are {self.descriptor.individuals}."
            )
        descriptor = replace(self.descriptor, individuals=tuple(mapping.get(n, n) for n in self.descriptor.individuals))
        if not mapping:
            return LabeledData.from_long_df(self._df, descriptor=descriptor)
        df = self._df.copy()
        df["individual"] = df["individual"].cat.rename_categories(dict(mapping))
        return LabeledData.from_long_df(df, descriptor=descriptor)

    def to_arrays(self) -> LabeledDataArrays:
        from dlccore.io.labeled_data.arrays.from_long import long_to_arrays

        return long_to_arrays(self)

    def to_wide_df(self, *, header: WideHeader) -> pd.DataFrame:
        """The wide table with the column header given.

        Args:
            header: ``THREE_LEVELS`` drops the individual's name; ``FOUR_LEVELS`` keeps every individual.

        Raises:
            ValueError: If the labels do not fit ``header``; see ``WideHeader``.
        """

        from dlccore.io.labeled_data._wide.from_long import long_to_wide

        return long_to_wide(self, header=header)

    def to_long_df(self) -> pd.DataFrame:
        """A copy of the table, rows ordered by frame then keypoint.

        The table does not include a scorer; the scorer and the rest of the identity are in ``descriptor``,
        so keep it beside the table if needed.
        In a multi-animal table, ``individual`` is missing exactly at the unique bodyparts
        (``scope`` ``"unique"``) and missing entries read as ``nan``.
        ``scope`` uses the ``BodypartScope`` categorical enumeration.

        ``frame_position`` and ``keypoint_position`` are positions in ``frames`` and ``descriptor.keypoints()``, as
        these labels hold them; operations returning new labels, such as ``select_frames``, renumber them. They are not
        identities: a frame is its ``(folder, dataset, image)``, a keypoint its identity columns.
        """
        return self._df.copy()


def identity_values(keypoints: Sequence[KeypointName], *, multi_animal: bool) -> dict[str, list[str | None]]:
    """The identity columns of ``keypoints``, one value per keypoint: the only place attributes become columns."""

    values = {
        "individual": [k.individual for k in keypoints],
        "bodypart": [k.bodypart for k in keypoints],
        "scope": [k.scope.value for k in keypoints],
    }
    columns = MULTI_ANIMAL_KEYPOINT_COLUMNS if multi_animal else SINGLE_ANIMAL_KEYPOINT_COLUMNS
    return {name: values[name] for name in columns}


def _checked(df: pd.DataFrame, descriptor: LabeledDataDescriptor) -> pd.DataFrame:
    keypoints = descriptor.keypoints()
    keypoint_columns = MULTI_ANIMAL_KEYPOINT_COLUMNS if descriptor.multi_animal else SINGLE_ANIMAL_KEYPOINT_COLUMNS
    text_columns = FRAME_COLUMNS + keypoint_columns
    value_columns = descriptor.data_fields.names
    expected = text_columns + value_columns + ORDER_COLUMNS

    if sorted(df.columns) != sorted(expected):
        raise ValueError(f"Columns are {sorted(df.columns)}; this schema needs exactly {sorted(expected)}.")

    for column in text_columns:
        dtype = df[column].dtype
        if not isinstance(dtype, pd.CategoricalDtype) or not all(isinstance(c, str) for c in dtype.categories):
            raise ValueError(f"Column {column!r} is {dtype}; it must be categorical with text categories.")
        # A missing individual marks a unique bodypart; whether it is one is checked against the descriptor below.
        if column != "individual" and df[column].isna().any():
            row = df.index[df[column].isna()][0]
            raise ValueError(f"Column {column!r} is missing at row {row}; every row names its frame and keypoint.")
    for column in value_columns:
        if df[column].dtype != VALUE_DTYPES[column]:
            raise ValueError(f"Column {column!r} is {df[column].dtype}; it must be {VALUE_DTYPES[column]}.")
    for column in ORDER_COLUMNS:
        if df[column].dtype != "int64":
            raise ValueError(f"Column {column!r} is {df[column].dtype}; it must be int64.")
    checked = df[list(expected)].sort_values(list(ORDER_COLUMNS)).reset_index(drop=True)
    _check_dense(checked, n_keypoints=len(keypoints))

    disagreeing = checked.groupby("frame_position", observed=True)[list(FRAME_COLUMNS)].nunique() > 1
    if disagreeing.any(axis=None):
        value = disagreeing.any(axis=1).idxmax()
        columns = list(disagreeing.columns[disagreeing.loc[value]])
        raise ValueError(f"Rows with frame_position {int(value)} disagree on {columns}.")

    _check_frames_listed_once(checked)
    _check_keypoints(checked, keypoints, identity_values(keypoints, multi_animal=descriptor.multi_animal))

    # One representation per dataset: names keep only the categories in use, in sorted order; scope keeps all.
    for column in text_columns:
        if column == "scope":
            checked[column] = checked[column].cat.set_categories(SCOPE_DTYPE.categories)
            continue
        used = checked[column].cat.remove_unused_categories()
        checked[column] = used.cat.reorder_categories(sorted(used.cat.categories))

    return checked


def _check_frames_listed_once(df: pd.DataFrame) -> None:
    """Raise naming the first frame whose ``(folder, dataset, image)`` is at several frame positions, if any.

    Parts are compared exactly as text: no case folding, no path normalisation.
    """

    starts = df.drop_duplicates("frame_position")
    repeats = starts[starts.duplicated(list(FRAME_COLUMNS), keep=False)]
    if repeats.empty:
        return
    parts = repeats[list(FRAME_COLUMNS)]
    first = parts.iloc[0]
    positions = repeats.loc[(parts == first).all(axis=1), "frame_position"].tolist()
    frame = tuple(str(part) for part in first)
    raise ValueError(f"Frame {frame} is at frame_positions {positions}; each frame is listed once.")


def _check_keypoints(
    df: pd.DataFrame, keypoints: Sequence[KeypointName], identities: dict[str, list[str | None]]
) -> None:
    """Raise for rows where a keypoint is not ``keypoints[keypoint_position]``.

    ``identities`` holds keypoint identity columns, as provided by ``identity_values``.
    """

    positions = df["keypoint_position"].to_numpy()
    for column, values in identities.items():
        expected = np.array(values, dtype=object)[positions]
        actual = df[column].astype(object).where(df[column].notna(), None).to_numpy()
        if wrong := np.flatnonzero(actual != expected).tolist():
            row = wrong[0]
            raise ValueError(
                f"Row {row} has {column} {actual[row]!r}; keypoint_position {positions[row]} is "
                f"{keypoints[positions[row]]} in the descriptor."
            )


def _check_dense(df: pd.DataFrame, *, n_keypoints: int) -> None:
    """Raise naming the first repeated, missing or out-of-range (frame_position, keypoint_position) pair, if any."""

    n_frames = df["frame_position"].nunique()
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
        f"Rows must be dense, each frame_position 0..{n_frames - 1} with each keypoint_position "
        f"0..{n_keypoints - 1} exactly once; first (frame_position, keypoint_position) {first}."
    )
