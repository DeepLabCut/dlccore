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

"""Checks on the labels a file holds, using only ``LabeledData``'s public methods."""

from __future__ import annotations

from pathlib import PurePath
from typing import TYPE_CHECKING

from dlccore.io.labeled_data.model import KeypointName
from dlccore.io.suffixes import HUMAN_LABELS_PREFIX

if TYPE_CHECKING:
    from dlccore.io.labeled_data.long.model import LabeledData


def likelihood_in_human_labels(labels: LabeledData, path: PurePath) -> bool:
    """Return whether labels store a likelihood although their file is a human-labels file.

    Only machine labels have a likelihood. Human labels are stored in ``CollectedData_*`` files.

    Args:
        labels: The labels.
        path: The file they were read from, or are about to be written to.
    """

    return labels.descriptor.data_fields.has_likelihood and path.name.startswith(HUMAN_LABELS_PREFIX)


def keypoints_with_empty_individual(labels: LabeledData) -> tuple[KeypointName, ...]:
    """Return any keypoint with individual ``""``, in keypoint order.

    DeepLabCut never writes this, the header either names the individual or has no individuals level.
    napari-deeplabcut uses ``""`` for "no individual", but only in memory.
    Any data that shows this should be considered malformed.
    """

    return tuple(k for k in labels.descriptor.keypoints() if k.individual == "")
