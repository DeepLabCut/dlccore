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

"""``LabeledData`` as read-only arrays: axis 0 is the frame, axis 1 the keypoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from dlccore.io.labeled_data.model import LIKELIHOOD_COORD, POSITION_COORDS, FramePath, LabeledDataDescriptor

if TYPE_CHECKING:
    from dlccore.io.labeled_data.long.model import LabeledData

# TODO: 3D support, NPZ export


@dataclass(frozen=True, eq=False)
class LabeledDataArrays:
    """Canonical array view of labeled data as [frames, keypoints].

    Values are as stored, with no interpretation beyond "a coordinate pair is present". Compared and hashed by
    identity, since arrays have no single truth value.

    Attributes:
        frames: The frames, in frame order.
        descriptor: Scorer, keypoints and data fields. Column ``k`` of each array is ``descriptor.keypoints()[k]``;
            ``descriptor.data_fields`` says whether ``likelihood`` is present.
        xy: Shape ``(frames, keypoints, 2)``; values as stored, NaN where missing, one of ``ACTIVE_DTYPES`` as the
            labels hold them. ``per_individual()`` and ``unique()`` split axis 1 without copying.
        likelihood: Shape ``(frames, keypoints)``, NaN where missing, one of ``ACTIVE_DTYPES``; ``None`` when the labels
            store none.
    """

    frames: tuple[FramePath, ...]
    descriptor: LabeledDataDescriptor
    xy: np.ndarray
    likelihood: np.ndarray | None

    def __post_init__(self) -> None:
        """Refuse arrays that do not have one entry per frame and keypoint.

        Raises:
            ValueError: If ``xy`` is not ``(frames, keypoints, 2)``, ``likelihood`` not ``(frames, keypoints)``, or
                ``likelihood`` is present when ``descriptor.data_fields`` says it is not, or the reverse.
        """

        has_likelihood = self.descriptor.data_fields.has_likelihood
        if (self.likelihood is not None) != has_likelihood:
            raise ValueError(
                f"likelihood is {'present' if self.likelihood is not None else 'absent'}; "
                f"descriptor.data_fields.has_likelihood is {has_likelihood}."
            )

        shape = (len(self.frames), len(self.descriptor.keypoints()))
        if self.xy.shape != (*shape, 2):
            raise ValueError(
                f"xy has shape {self.xy.shape}; {shape[0]} frames and {shape[1]} keypoints need {(*shape, 2)}."
            )
        if self.likelihood is not None and self.likelihood.shape != shape:
            raise ValueError(
                f"likelihood has shape {self.likelihood.shape}; {shape[0]} frames and {shape[1]} keypoints need "
                f"{shape}."
            )

    @property
    def labeled(self) -> np.ndarray:
        """Where both coordinates are present, shape ``(frames, keypoints)``; their values are not judged."""

        return ~np.isnan(self.xy).any(axis=-1)

    def per_individual(self) -> np.ndarray | None:
        """``xy`` for the bodyparts labeled per individual, shape ``(frames, individuals, bodyparts, 2)``; a view.

        Axis 1 follows ``descriptor.individuals``, axis 2 ``descriptor.bodyparts``. ``None`` for single-animal
        labels, which have no individuals: their bodyparts are ``xy``. Unique bodyparts are in ``unique()``.
        """

        if not self.descriptor.multi_animal:
            return None
        individuals, bodyparts = len(self.descriptor.individuals), len(self.descriptor.bodyparts)
        return self.xy[:, : individuals * bodyparts].reshape(len(self.frames), individuals, bodyparts, 2)

    def unique(self) -> np.ndarray:
        """``xy`` for the unique bodyparts, shape ``(frames, unique_bodyparts, 2)``; a view.

        Axis 1 follows ``descriptor.unique_bodyparts``; empty when there are none.
        """

        return self.xy[:, self.xy.shape[1] - len(self.descriptor.unique_bodyparts) :]


def long_to_arrays(labels: LabeledData) -> LabeledDataArrays:
    """Return the labels as read-only arrays in frame then keypoint order, values as stored.

    Args:
        labels: The labels to view.
    """

    long = labels.to_long_df()
    descriptor = labels.descriptor
    n_frames, n_keypoints = long["frame_position"].nunique(), len(descriptor.keypoints())

    frames = labels.frames

    def values(coordinate: str) -> np.ndarray:
        return long[coordinate].to_numpy(copy=True).reshape(n_frames, n_keypoints)

    xy = np.stack([values(coordinate) for coordinate in POSITION_COORDS], axis=-1)
    likelihood = values(LIKELIHOOD_COORD) if descriptor.data_fields.has_likelihood else None

    return LabeledDataArrays(frames, descriptor, _read_only(xy), None if likelihood is None else _read_only(likelihood))


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array
