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

"""Checks on a labeled-data file as stored: H5 keys, header, row index and values.

Each check takes one intermediate result of reading the file, e.g. the H5 key selection.
Any problematic items are returnedas as a truthy value.
When there is nothing to report, it returns a falsy value.
"""

from __future__ import annotations

import pandas as pd

from dlccore.io.labeled_data._wide.header import KeypointColumns, LabeledDataHeader, LabeledDataHeaderShape
from dlccore.io.labeled_data._wide.row_index import (
    LabeledDataRowIndex,
    RowIndexShape,
    frame_part_as_text,
)
from dlccore.io.labeled_data.long.model import FRAME_COLUMNS
from dlccore.io.labeled_data.model import LIKELIHOOD_COORD, POSITION_COORDS

_COORDINATES = frozenset({*POSITION_COORDS, LIKELIHOOD_COORD})


def header_is_unrecognised(header: LabeledDataHeader) -> bool:
    """Return whether the header matches neither DeepLabCut layout (single- or multi-animal)."""

    return header.shape is LabeledDataHeaderShape.UNRECOGNISED


def keypoints_with_unrecognised_coords(header: LabeledDataHeader) -> tuple[KeypointColumns, ...]:
    """Return the keypoints whose coordinate columns are not ``x``, ``y`` and optionally ``likelihood``.

    A keypoint is returned if it lacks ``x`` or ``y``, has any other coordinate, or repeats one.
    """

    return tuple(
        columns
        for columns in header.keypoints
        if len(set(columns.coords)) != len(columns.coords)
        or not set(POSITION_COORDS) <= set(columns.coords) <= _COORDINATES
    )


def keypoints_missing_likelihood(header: LabeledDataHeader) -> tuple[KeypointColumns, ...]:
    """Return the keypoints with no ``likelihood`` column when at least one other keypoint has one.

    Empty when every keypoint has a likelihood (machine labels) or none does (human labels).
    """

    without = tuple(columns for columns in header.keypoints if LIKELIHOOD_COORD not in columns.coords)
    return without if len(without) < len(header.keypoints) else ()


def non_numeric_columns(df: pd.DataFrame) -> tuple[object, ...]:
    """Return the labels of the columns of a wide DataFrame holding text, bool or complex values.

    Empty columns are skipped.
    """

    return tuple(label for label, column in df.items() if not (column.empty or _is_real(column)))


def _is_real(column: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(column)
        and not pd.api.types.is_bool_dtype(column)
        and not pd.api.types.is_complex_dtype(column)
    )


def has_no_frames(row_index: LabeledDataRowIndex) -> bool:
    """Return whether the row index has no rows."""

    return row_index.shape is RowIndexShape.EMPTY


def row_index_is_unrecognised(row_index: LabeledDataRowIndex) -> bool:
    """Return whether the row index is neither a MultiIndex of path parts nor flat path strings."""

    return row_index.shape is RowIndexShape.UNRECOGNISED


def frames_of_other_depth(row_index: LabeledDataRowIndex) -> tuple[int, ...]:
    """Return the positions of the rows whose frame path is not three parts (folder, dataset, image)."""

    return tuple(row for row, frame in enumerate(row_index.frames) if len(frame) != len(FRAME_COLUMNS))


def frames_with_unnamed_parts(row_index: LabeledDataRowIndex) -> tuple[int, ...]:
    """Return the positions of the rows whose frame path has a part that is neither text nor an integer (e.g. NaN)."""

    return tuple(
        row for row, frame in enumerate(row_index.frames) if any(frame_part_as_text(part) is None for part in frame)
    )
