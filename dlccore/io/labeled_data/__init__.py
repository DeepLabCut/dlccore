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

``__all__`` holds the identity types. ``model`` holds concepts common to all formats.
``_wide``, DeepLabCut's stored table, is internal to dlccore:

- ``_wide.header``: classifies the column header (``LabeledDataHeader``) and describes it (``descriptor_of``).
- ``_wide.identifiers``: ``KeypointIdentifier(s)``, one ``(scorer, individual, bodypart)`` per header keypoint,
  with unique bodyparts under the individual ``"single"`` (``model.UNIQUE_BODYPARTS_INDIVIDUAL``).
- ``_wide.row_index``: classifies the row index into frame paths (``LabeledDataRowIndex``).

Outside ``_wide``, labels are described by ``LabeledDataDescriptor``, which keeps unique bodyparts in
``unique_bodyparts`` and refuses ``"single"`` as an individual.
"""

from dlccore.io.labeled_data.model import (
    BodypartScope,
    FramePath,
    KeypointDataFields,
    KeypointName,
    LabeledDataDescriptor,
)

__all__ = [
    "BodypartScope",
    "FramePath",
    "KeypointDataFields",
    "KeypointName",
    "LabeledDataDescriptor",
]
