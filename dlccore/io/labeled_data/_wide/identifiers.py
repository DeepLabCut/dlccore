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

from dlccore.io.labeled_data.model import UNIQUE_BODYPARTS_INDIVIDUAL, BodypartScope, KeypointName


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
    """The identifiers of a wide header's keypoints, in stored column order.

    ``descriptor_of`` (``_wide.descriptor``) reads ``individuals``, ``bodyparts`` and ``unique_bodyparts`` from it to
    build the header's ``LabeledDataDescriptor``.
    Outside ``_wide``, keypoints are described by that descriptor
    (``LabeledData.descriptor``, ``LabeledDataArrays.descriptor``), not by this type.

    Compared and hashed by value.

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


def wide_individual(keypoint: KeypointName) -> str | None:
    """The individual a wide header stores ``keypoint`` under: ``"single"`` for a unique bodypart."""

    return UNIQUE_BODYPARTS_INDIVIDUAL if keypoint.scope is BodypartScope.UNIQUE else keypoint.individual


def _unique_in_order(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))
