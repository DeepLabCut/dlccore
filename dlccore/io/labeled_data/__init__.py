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

"""Labeled-data files. The public API is ``__all__``.

``__all__`` holds:
- File, model and views
- Arrays view
- Identity types
- Reader and writer
``model`` holds concepts common to all formats.
``_wide``, DeepLabCut's stored table, and ``_checks`` are internal to dlccore; validation reports condition as findings.

Imports no format eagerly, so no format's dependencies load until a file is read or written, or that format is
imported.
"""

# Future formats to consider:
# - NWB
# - NPZ

from dlccore.io.labeled_data.arrays.from_long import LabeledDataArrays
from dlccore.io.labeled_data.file import LabeledDataFile, read_labeled_data, write_labeled_data
from dlccore.io.labeled_data.long.model import LABELED_DATA_LONG_VERSION, LabeledData
from dlccore.io.labeled_data.model import (
    BodypartScope,
    FramePath,
    KeypointDataFields,
    KeypointIdentifier,
    KeypointIdentifiers,
)

__all__ = [
    "LABELED_DATA_LONG_VERSION",
    "BodypartScope",
    "FramePath",
    "KeypointDataFields",
    "KeypointIdentifier",
    "KeypointIdentifiers",
    "LabeledData",
    "LabeledDataArrays",
    "LabeledDataFile",
    "read_labeled_data",
    "write_labeled_data",
]
