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
``_wide``, DeepLabCut's stored table, is internal to dlccore.
"""

from dlccore.io.labeled_data.model import (
    BodypartScope,
    FramePath,
    KeypointDataFields,
    KeypointIdentifier,
    KeypointIdentifiers,
    KeypointName,
    LabeledDataDescriptor,
)

__all__ = [
    "BodypartScope",
    "FramePath",
    "KeypointDataFields",
    "KeypointIdentifier",
    "KeypointIdentifiers",
    "KeypointName",
    "LabeledDataDescriptor",
]
