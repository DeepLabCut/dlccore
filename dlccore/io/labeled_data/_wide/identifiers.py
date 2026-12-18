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

"""Keypoints format for wide headers.

one ``(scorer, individual, bodypart)`` multi-index style tuple per keypoint, ``"single"`` included.

Internal to dlccore. The public identity is ``LabeledDataDescriptor``.
Note the unique bodypart sentinel ``"single"`` should only be used here,
not in other parts of the public API as a sentinel for unique bodyparts.
(only for rejection/filtering/validation).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import overload

from dlccore.io.labeled_data.model import UNIQUE_BODYPARTS_INDIVIDUAL, BodypartScope


@dataclass(frozen=True)
class KeypointIdentifier:
    """Keypoint properties.

    Identifies a keypoint; does not describe the data (see ``KeypointDataFields``).

    Attributes:
        scorer: As stored.
        individual: As stored; ``None`` when the source names no individual.
        bodypart: As stored.
    """

    scorer: str
    individual: str | None
    bodypart: str

    @property
    def scope(self) -> BodypartScope:
        """``UNIQUE`` exactly when the individual is DeepLabCut's unique-bodyparts bucket."""

        return BodypartScope.UNIQUE if self.individual == UNIQUE_BODYPARTS_INDIVIDUAL else BodypartScope.INDIVIDUAL


@dataclass(frozen=True)
class KeypointIdentifiers(Sequence[KeypointIdentifier]):
    """The identifiers of labeled data's keypoints, in keypoint order.

    Available as ``identifiers`` on:

    - ``LabeledDataFile``: read from the header; equal to the model's when the model can be built.
      For inspecting a file without building the model, or a file with no frames.
    - ``LabeledData``: available after construction (``from_wide_df``, ``from_long_df``, ``without_frames``).
    - ``LabeledDataArrays``: the model's. Column ``k`` of each array is keypoint ``k``, so the arrays can be used
      without the model.

    Pass it along with arrays that leave ``LabeledDataArrays``, such as tensors in a training dataset.
    Selecting frames, train/test splits or batches leaves it unchanged, since only frames are removed.
    Compared and hashed by value. For JSON, use ``pydantic.TypeAdapter(KeypointIdentifiers)``.

    Attributes:
        identifiers: In keypoint order.
    """

    identifiers: tuple[KeypointIdentifier, ...]

    def __post_init__(self) -> None:
        """Refuse a repeated identifier, and identifiers that mix named individuals with none.

        Raises:
            ValueError: If an identifier appears twice, or only some identifiers name an individual.
        """

        object.__setattr__(self, "identifiers", tuple(self.identifiers))
        repeated = next((k for k, n in Counter(self.identifiers).items() if n > 1), None)
        if repeated is not None:
            raise ValueError(
                f"Keypoint {repeated} appears {self.identifiers.count(repeated)} times; each keypoint appears once."
            )
        unnamed = sum(identifier.individual is None for identifier in self.identifiers)
        if 0 < unnamed < len(self.identifiers):
            raise ValueError(
                f"{len(self.identifiers) - unnamed} of {len(self.identifiers)} keypoints are tied to an individual; "
                "either every keypoint has an individual, or none does."
            )

    @overload
    def __getitem__(self, index: int) -> KeypointIdentifier: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[KeypointIdentifier, ...]: ...

    def __getitem__(self, index: int | slice) -> KeypointIdentifier | tuple[KeypointIdentifier, ...]:
        """The identifier at ``index`` of axis 1, or a tuple of them for a slice."""

        return self.identifiers[index]

    def __len__(self) -> int:
        """The number of keypoints, the length of axis 1."""

        return len(self.identifiers)

    @property
    def multi_animal(self) -> bool:
        """Whether the identifiers name individuals."""

        return any(identifier.individual is not None for identifier in self.identifiers)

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

        return tuple(k.bodypart for k in self.identifiers if k.scope is BodypartScope.UNIQUE)

    @property
    def _per_individual(self) -> tuple[KeypointIdentifier, ...]:
        return tuple(k for k in self.identifiers if k.scope is BodypartScope.INDIVIDUAL)


def _unique_in_order(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))
