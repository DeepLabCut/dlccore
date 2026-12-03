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

"""The wide labeled-data table as any container returns it, and its classification.

Containers (``h5``, ``csv``) only open files; everything about the table itself is decided here and in the modules
this one calls, once for every container.
"""

from __future__ import annotations

import pandas as pd

from dlccore.io.labeled_data._wide.header import LabeledDataHeader, classify_labeled_data_header
from dlccore.io.labeled_data._wide.row_index import LabeledDataRowIndex, classify_labeled_data_row_index


def classify_wide_df(df: pd.DataFrame) -> tuple[LabeledDataHeader, LabeledDataRowIndex]:
    """Classify the header and row index of a wide table, whether read from a file or built in memory."""

    columns = (column if isinstance(column, tuple) else (column,) for column in df.columns)

    return (
        classify_labeled_data_header(df.columns.names, columns),
        classify_labeled_data_row_index(df.index.names, df.index, is_multi_index=isinstance(df.index, pd.MultiIndex)),
    )
