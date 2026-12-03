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

"""DeepLabCut's labeled-data model: what is true in any file format."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import overload

# Keypoint data: always x and y, and a likelihood for models
# NOTE: 3D support is obviously missing
POSITION_COORDS = ("x", "y")
LIKELIHOOD_COORD = "likelihood"

# In multi-animal project, this denotes keypoints that do not belong to any individual.
# Extra caution is needed as this is a sentinel value, make sure to treat it accordingly.
# TODO: needs improvement in handling as this is a major source of confusion and potential bugs.
# It should not be used in any other format than the wide table "legacy" format.
UNIQUE_BODYPARTS_INDIVIDUAL = "single"

FramePath = tuple[str, ...]
"""A frame's path components as stored, e.g. ``("labeled-data", "session-01", "img000.png")``."""


class BodypartScope(str, Enum):
    """Whether a bodypart is labeled once per individual, or once per frame as DeepLabCut's ``uniquebodyparts``."""

    INDIVIDUAL = "individual"
    UNIQUE = "unique"


@dataclass(frozen=True)
class KeypointIdentifier:
    """Which keypoint: one bodypart, of one individual or unique, from one scorer.

    Identifies a keypoint; never holds its values, which ``KeypointDataFields`` describes.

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
    """The identifiers of labeled data's keypoints, in keypoint order, and nothing else.

    Available as ``identifiers`` on:

    - ``LabeledDataFile``: read from the header; equal to the model's when the model can be built.
      For inspecting a file without building the model, or a file with no frames.
    - ``LabeledData``: available after construction (``from_wide_df``, ``from_long_df``, ``without_frames``).
    - ``LabeledDataArrays``: the model's. Column ``k`` of each array is keypoint ``k``, so the arrays can be used
      without the model.

    Pass it along with arrays that leave ``LabeledDataArrays``, such as tensors in a training dataset. Selecting
    frames, train/test splits or batches leaves it unchanged, since only frames are removed. What each keypoint
    stores is ``KeypointDataFields``, beside it.

    A sequence of ``KeypointIdentifier``: ``len()``, indexing and iteration go through ``identifiers``. Compared
    and hashed by value. For JSON, use ``pydantic.TypeAdapter(KeypointIdentifiers)``.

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


_ACCEPTED_DATA_FIELDS = (POSITION_COORDS, (*POSITION_COORDS, LIKELIHOOD_COORD))


@dataclass(frozen=True)
class KeypointDataFields:
    """The data fields of a keypoint: currently coordinates, and a likelihood if from a model.

    Describes the values, never holds them. Only DeepLabCut's 2D fields are accepted, ``("x", "y")`` and
    ``("x", "y", "likelihood")``; any other field is refused until something reads it. Compared and hashed by value.

    Attributes:
        names: The fields, in stored order.
    """

    names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Refuse fields other than DeepLabCut's 2D ones.

        Raises:
            ValueError: If ``names`` is neither ``("x", "y")`` nor ``("x", "y", "likelihood")``.
        """

        object.__setattr__(self, "names", tuple(self.names))
        if self.names not in _ACCEPTED_DATA_FIELDS:
            raise ValueError(
                f"Data fields {self.names} are not supported; only {' or '.join(map(str, _ACCEPTED_DATA_FIELDS))}."
            )

    @classmethod
    def make_2d(cls, *, with_likelihood: bool) -> KeypointDataFields:
        """The 2D fields, with a likelihood or without."""

        return cls((*POSITION_COORDS, LIKELIHOOD_COORD) if with_likelihood else POSITION_COORDS)

    @property
    def has_likelihood(self) -> bool:
        """Whether a likelihood accompanies the coordinates."""

        return LIKELIHOOD_COORD in self.names


def _unique_in_order(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))
