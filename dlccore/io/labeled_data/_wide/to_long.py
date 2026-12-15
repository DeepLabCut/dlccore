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

"""Conversion of a wide DataFrame to ``LabeledData``.

Values are taken from the column positions the header classification found, never looked up by level values, so
duplicated or reordered columns cannot pick up the wrong values.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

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
from dlccore.io.labeled_data._wide.header import LabeledDataHeader, descriptor_of, identifier_as_text
from dlccore.io.labeled_data._wide.identifiers import wide_individual
from dlccore.io.labeled_data._wide.row_index import LabeledDataRowIndex, frame_part_as_text
from dlccore.io.labeled_data._wide.table import classify_wide_df
from dlccore.io.labeled_data.long.model import (
    FRAME_COLUMNS,
    LabeledData,
    identity_values,
)
from dlccore.io.labeled_data.model import LIKELIHOOD_COORD, POSITION_COORDS, VALUE_DTYPES, value_dtype


def wide_to_long(
    df: pd.DataFrame,
    header: LabeledDataHeader,
    row_index: LabeledDataRowIndex,
) -> LabeledData:
    """Convert a wide DataFrame, already classified, to ``LabeledData``: one row per frame and keypoint.

    Values are copied as stored, each column read as its type in ``VALUE_DTYPES`` (see ``value_dtype``). A frame path
    part stored as an integer (e.g. a folder named ``2019``) becomes text, as DeepLabCut's ``guarantee_multiindex_rows``
    does; ``row_index`` itself is not changed.
    Same as a name in the header (``descriptor_of``).

    Args:
        df: The wide DataFrame as read.
        header: The classified header of ``df``.
        row_index: The classified row index of ``df``.

    Raises:
        ValueError: On the first of these problems found:

            - Invalid header or row index;
            - A frame path is not three parts, or has a part that is neither text nor an integer;
            - A frame is listed twice;
            - A keypoint's coordinates are not ``x``, ``y`` and optionally ``likelihood``;
            - Some keypoints have a likelihood and others do not;
            - A value column is not numeric;
            - A coordinate's values are of a type labels do not read (see ``value_dtype``);
            - The header has no descriptor (see ``descriptor_of``), e.g. several scorers or a ragged header.
    """

    frames = _frame_parts(row_index)

    if header_is_unrecognised(header):
        raise ValueError(f"Header levels {list(header.level_names)} are not a header DeepLabCut writes.")

    stored = _value_positions(df, header)
    descriptor = descriptor_of(header)

    # Keypoints in the descriptor's order, whatever the header's; one scorer, so (individual, bodypart) is unique.
    # Names as the descriptor holds them: text.
    by_name = {
        (identifier.individual, identifier.bodypart): position
        for identifier, position in zip(
            (identifier_as_text(columns.identifier) for columns in header.keypoints), stored, strict=True
        )
    }
    keypoints = descriptor.keypoints()
    positions = [by_name[(wide_individual(k), k.bodypart)] for k in keypoints]
    n_frames, n_keypoints = len(frames), len(positions)

    def values(coordinate: str) -> np.ndarray:
        # Frame-major, matching the row order below.
        block = df.iloc[:, [position[coordinate] for position in positions]]
        if block.empty:  # No values to check a type for; a header-only table's columns are often object.
            return np.empty(0, dtype=VALUE_DTYPES[coordinate])
        dtype = value_dtype(coordinate, block.dtypes)
        return block.to_numpy(dtype=dtype).reshape(-1)

    long = {name: _expanded([frame[i] for frame in frames], repeat=n_keypoints) for i, name in enumerate(FRAME_COLUMNS)}
    long |= {
        name: _expanded(column, tile=n_frames)
        for name, column in identity_values(keypoints, multi_animal=descriptor.multi_animal).items()
    }
    long |= {name: values(name) for name in POSITION_COORDS}
    if positions and LIKELIHOOD_COORD in positions[0]:
        long[LIKELIHOOD_COORD] = values(LIKELIHOOD_COORD)
    long["frame_position"] = np.repeat(np.arange(n_frames, dtype=np.int64), n_keypoints)
    long["keypoint_position"] = np.tile(np.arange(n_keypoints, dtype=np.int64), n_frames)

    return LabeledData.from_long_df(pd.DataFrame(long), descriptor=descriptor)


def wide_df_to_long(df: pd.DataFrame) -> LabeledData:
    """Classify a wide DataFrame's header and row index, then convert it with ``wide_to_long``.

    Raises:
        ValueError: As ``wide_to_long``.
    """

    header, row_index = classify_wide_df(df)
    return wide_to_long(df, header, row_index)


def _value_positions(df: pd.DataFrame, header: LabeledDataHeader) -> list[dict[str, int]]:
    """Return each keypoint's column position per coordinate, in header order, or raise the first failed check."""

    if unrecognised := keypoints_with_unrecognised_coords(header):
        columns = unrecognised[0]
        raise ValueError(
            f"{columns.identifier} has coordinates {list(columns.coords)}; x, y and optionally likelihood are "
            "needed, each once."
        )
    if lacking := keypoints_missing_likelihood(header):
        stores = next(columns.identifier for columns in header.keypoints if LIKELIHOOD_COORD in columns.coords)
        raise ValueError(
            f"Some keypoints store a likelihood and others do not: {stores} does, {lacking[0].identifier} does not."
        )
    if not_numeric := non_numeric_columns(df):
        raise ValueError(f"Value columns {list(not_numeric)} are not numeric.")

    return [dict(zip(columns.coords, columns.positions, strict=True)) for columns in header.keypoints]


def _expanded(values: list[str], *, repeat: int = 1, tile: int = 1) -> pd.Categorical:
    """Return ``values`` repeated element-wise, then tiled, as a categorical built from integer codes.

    Only the codes are expanded to one per row; the text is hashed once per distinct value, never once per row.
    """

    codes, categories = pd.factorize(np.asarray(values, dtype=object), sort=True)
    return pd.Categorical.from_codes(np.tile(np.repeat(codes, repeat), tile), categories=categories)


def _frame_parts(row_index: LabeledDataRowIndex) -> list[tuple[str, ...]]:
    """Return each frame's three parts as text, none for a table with no rows, or raise."""

    if has_no_frames(row_index):
        return []
    if row_index_is_unrecognised(row_index):
        entry = next(entry for entry in row_index.entries if not isinstance(entry, str))
        raise ValueError(f"The row index is neither path parts nor path strings: entry {entry!r} is not text.")

    if other_depth := frames_of_other_depth(row_index):
        frame = row_index.frames[other_depth[0]]
        raise ValueError(f"Frame {frame} has {len(frame)} parts; the model needs {len(FRAME_COLUMNS)}.")
    if unnamed := frames_with_unnamed_parts(row_index):
        frame = row_index.frames[unnamed[0]]
        part = next(part for part in frame if frame_part_as_text(part) is None)
        raise ValueError(f"Frame {frame} has a part {part!r} that is neither text nor an integer.")
    return [tuple(cast("str", frame_part_as_text(part)) for part in frame) for frame in row_index.frames]
