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
``_checks`` is internal to dlccore; validation reports condition as findings.
``_wide``, DeepLabCut's stored table, is internal to dlccore:

- ``_wide.header``: classifies the column header (``LabeledDataHeader``).
- ``_wide.descriptor``: describes a header (``descriptor_of``), raising through the header checks in ``_checks``.
- ``_wide.identifiers``: ``KeypointIdentifier(s)``, one ``(scorer, individual, bodypart)`` per header keypoint,
  with unique bodyparts under the individual ``"single"`` (``model.UNIQUE_BODYPARTS_INDIVIDUAL``).
- ``_wide.row_index``: classifies the row index into frame paths (``LabeledDataRowIndex``).

Outside ``_wide``, labels are described by ``LabeledDataDescriptor``, which keeps unique bodyparts in
``unique_bodyparts`` and refuses ``model.UNIQUE_BODYPARTS_INDIVIDUAL`` as an individual.

Imports no format eagerly, so no format's dependencies load until a file is read or written, or that format is
imported.
"""

# Future formats to consider:
# - NWB
# - NPZ

from dlccore.io.labeled_data._wide.header import WideHeader
from dlccore.io.labeled_data.arrays.from_long import LabeledDataArrays
from dlccore.io.labeled_data.file import LabeledDataFile, read_labeled_data, write_labeled_data
from dlccore.io.labeled_data.long.model import LABELED_DATA_LONG_VERSION, LabeledData
from dlccore.io.labeled_data.model import (
    BodypartScope,
    FramePath,
    KeypointDataFields,
    KeypointName,
    LabeledDataDescriptor,
)

__all__ = [
    "LABELED_DATA_LONG_VERSION",
    "BodypartScope",
    "FramePath",
    "KeypointDataFields",
    "KeypointName",
    "LabeledData",
    "LabeledDataArrays",
    "LabeledDataDescriptor",
    "LabeledDataFile",
    "WideHeader",
    "read_labeled_data",
    "write_labeled_data",
]
