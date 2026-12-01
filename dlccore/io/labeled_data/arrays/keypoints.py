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

"""The keypoints of labeled-data arrays, in order: which keypoint each index of axis 1 is."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import overload

from dlccore.io.labeled_data.model import BodypartScope, Keypoint


@dataclass(frozen=True)
class LabeledDataKeypoints(Sequence[Keypoint]):
    """The keypoints of ``[frames, keypoints]`` arrays, in order, and whether they store a likelihood.

    Pass it with arrays that leave ``LabeledDataArrays``, such as tensors in a training dataset, so index ``k`` still
    names a keypoint. Selecting frames, train/test splits or batches keeps it unchanged: frames stay with the arrays.

    A sequence of ``Keypoint``: ``len()``, indexing and iteration go through ``keypoints``. Compared and hashed by
    value. For JSON, use ``pydantic.TypeAdapter(LabeledDataKeypoints)``.

    Attributes:
        keypoints: In array order.
        has_likelihood: Whether a likelihood array accompanies the coordinates.
    """

    keypoints: tuple[Keypoint, ...]
    has_likelihood: bool

    def __post_init__(self) -> None:
        """Refuse a repeated keypoint, and keypoints that mix named individuals with none.

        Raises:
            ValueError: If a keypoint appears twice, or only some keypoints name an individual.
        """

        object.__setattr__(self, "keypoints", tuple(self.keypoints))
        repeated = next((k for k, n in Counter(self.keypoints).items() if n > 1), None)
        if repeated is not None:
            raise ValueError(
                f"Keypoint {repeated} appears {self.keypoints.count(repeated)} times; each keypoint appears once."
            )
        unnamed = sum(keypoint.individual is None for keypoint in self.keypoints)
        if 0 < unnamed < len(self.keypoints):
            raise ValueError(
                f"{len(self.keypoints) - unnamed} of {len(self.keypoints)} keypoints are tied to an individual; "
                "either every keypoint has an individual, or none does."
            )

    @overload
    def __getitem__(self, index: int) -> Keypoint: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Keypoint, ...]: ...

    def __getitem__(self, index: int | slice) -> Keypoint | tuple[Keypoint, ...]:
        """The keypoint at ``index`` of axis 1, or a tuple of them for a slice."""

        return self.keypoints[index]

    def __len__(self) -> int:
        """The number of keypoints, the length of axis 1."""

        return len(self.keypoints)

    @property
    def multi_animal(self) -> bool:
        """Whether the keypoints name individuals."""

        return any(keypoint.individual is not None for keypoint in self.keypoints)

    @property
    def individuals(self) -> tuple[str, ...]:
        """Individuals in first-seen order, without DeepLabCut's unique-bodyparts bucket; empty for single-animal."""

        return _unique_in_order(k.individual for k in self._per_individual if k.individual is not None)

    @property
    def bodyparts(self) -> tuple[str, ...]:
        """Bodyparts labeled per individual, in first-seen order; every bodypart for single-animal labels."""

        return _unique_in_order(k.bodypart for k in self._per_individual)

    @property
    def unique_bodyparts(self) -> tuple[str, ...]:
        """Bodyparts labeled once per frame, DeepLabCut's ``uniquebodyparts``, in order."""

        return tuple(k.bodypart for k in self.keypoints if k.scope is BodypartScope.UNIQUE)

    @property
    def _per_individual(self) -> tuple[Keypoint, ...]:
        return tuple(k for k in self.keypoints if k.scope is BodypartScope.INDIVIDUAL)


def _unique_in_order(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))
