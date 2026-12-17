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

"""DeepLabCut's labeled-data model: what is true in any file format.

Single-animal labels are labels with one individual. Do not branch on single- versus multi-animal; use the number of
individuals. The split is DeepLabCut history, not a property of the data, and is being phased out.

It remains only where DeepLabCut's formats still require it today:
- Config ``multianimalproject`` (read by ``LabeledDataDescriptor.from_config``)
- The wide table's three-level header (``_wide``, ``WideHeader.THREE_LEVELS``)
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from dlccore.config import ProjectConfig

# Keypoint data: always x and y, and a likelihood for models
# NOTE: 3D support is obviously missing
POSITION_COORDS = ("x", "y")
LIKELIHOOD_COORD = "likelihood"

# Allowed dtype for each value column in labels.
# Decide per column. float32 resolves a coordinate to about 0.0005 px at 4096 px.
VALUE_DTYPES: Mapping[str, np.dtype] = MappingProxyType(
    {"x": np.dtype("float32"), "y": np.dtype("float32"), LIKELIHOOD_COORD: np.dtype("float64")}
)
# Stored types read as the column's type without a warning. For the float types DeepLabCut and pandas write.
CAST_QUIETLY = (np.dtype("float32"), np.dtype("float64"))
# Stored types read as the column's type with a warning as precision may be lost, or the values were not floats.
CAST_WITH_WARNING = (
    np.dtype("float16"),
    *(np.dtype(name) for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")),
)


def value_dtype(column: str, stored: Iterable[np.dtype], *, what: str | None = None) -> np.dtype:
    """Return ``VALUE_DTYPES[column]``, the type ``column`` is read as, after checking the types it is stored with.

    - ``CAST_QUIETLY``, alone or mixed, or no type (a column with no values): read as the column's type.
    - Any of ``CAST_WITH_WARNING``: read as the column's type, with a warning.
    - Anything else: refused.

    Args:
        column: A value column, e.g. ``"x"``.
        stored: The types the column's values are stored with, e.g. one per keypoint.
        what: Names the values in the messages; ``"Coordinate '<column>'"`` if not given.

    Raises:
        ValueError: ``column`` has no type in ``VALUE_DTYPES``, or a stored type is in neither cast list, e.g.
            longdouble, complex or bool.
    """

    if column not in VALUE_DTYPES:
        raise ValueError(f"Column {column!r} has no type in VALUE_DTYPES; each value column is given its own.")
    dtype, what = VALUE_DTYPES[column], what or f"Coordinate {column!r}"
    found = sorted({np.dtype(t) for t in stored}, key=str)
    names = [str(t) for t in found]
    if refused := [name for t, name in zip(found, names, strict=True) if t not in CAST_QUIETLY + CAST_WITH_WARNING]:
        readable = [str(t) for t in CAST_QUIETLY + CAST_WITH_WARNING]
        raise ValueError(f"{what}: stored as {refused}; labels read {readable}.")
    if any(t in CAST_WITH_WARNING for t in found):
        warnings.warn(f"{what}: stored as {names}; read as {dtype}.", stacklevel=3)
    return dtype


# In multi-animal project, this denotes keypoints that do not belong to any individual.
# Extra caution is needed as this is a sentinel value, make sure to treat it accordingly.
# TODO: do not reuse this pattern in new formats
# as it was a major source of confusion and potential bugs.
# It should not be used in any other format than the wide table "legacy" format.
# Defined here so that LabeledDataDescriptor can refuse it as an individual's name.
UNIQUE_BODYPARTS_INDIVIDUAL = "single"

FramePath = tuple[str, ...]
"""A frame's path components as stored, e.g. ``("labeled-data", "session-01", "img000.png")``."""


class BodypartScope(str, Enum):
    """Whether a bodypart is labeled once per individual, or once per frame as DeepLabCut's ``uniquebodyparts``."""

    INDIVIDUAL = "individual"
    UNIQUE = "unique"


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


class KeypointName(NamedTuple):
    """One entry of ``LabeledDataDescriptor.keypoints()``.

    ``individual`` is ``None`` exactly for unique bodyparts.
    ``scope`` indicates whether the keypoint belongs to an individual or is a unique bodypart.
    """

    individual: str | None
    bodypart: str
    scope: BodypartScope


@dataclass(frozen=True, kw_only=True)
class LabeledDataDescriptor:
    """``config.yaml``-style labeled data descriptor.

    Labels have one or more ``individuals``, every one labeled with a set of shared ``bodyparts``, and may have
    ``unique_bodyparts`` (``uniquebodyparts``), labeled once per frame and owned by no individual. Single-animal
    labels are labels with one individual.
    Compared and hashed by value.
    For JSON, use ``pydantic.TypeAdapter(LabeledDataDescriptor)``.

    Attributes:
        scorer: Who or what labeled the data.
        bodyparts: Bodyparts labeled per individual, in order; may be empty when there are unique bodyparts.
        individuals: In order; at least one.
        unique_bodyparts: In order.
        data_fields: What each keypoint stores.
    """

    scorer: str
    bodyparts: tuple[str, ...]
    individuals: tuple[str, ...]
    unique_bodyparts: tuple[str, ...] = ()
    data_fields: KeypointDataFields

    def __post_init__(self) -> None:
        """Refuse a description that no DeepLabCut labels file can hold.

        Raises:
            ValueError: If the scorer or a name is empty, a name repeats within a field, a bodypart is also a unique
                bodypart, there are no individuals, there are no keypoints, or an individual is
                named ``UNIQUE_BODYPARTS_INDIVIDUAL``.
        """

        for name in ("bodyparts", "individuals", "unique_bodyparts"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

        if not self.scorer:
            raise ValueError("The scorer is empty; labeled data names who labeled it.")
        for name in ("bodyparts", "individuals", "unique_bodyparts"):
            values: tuple[str, ...] = getattr(self, name)
            if "" in values:
                raise ValueError(f"{name} has an empty name at position {values.index('')}.")
            repeated = next((value for value, n in Counter(values).items() if n > 1), None)
            if repeated is not None:
                raise ValueError(f"{name} lists {repeated!r} {values.count(repeated)} times; each name appears once.")
        both = next((bodypart for bodypart in self.bodyparts if bodypart in self.unique_bodyparts), None)
        if both is not None:
            raise ValueError(f"{both!r} is both a bodypart and a unique bodypart; it can only be one.")
        if not self.individuals:
            raise ValueError("individuals is empty; labeled data has at least one individual.")
        if not self.bodyparts and not self.unique_bodyparts:
            raise ValueError(
                "bodyparts and unique_bodyparts are both empty; labeled data needs at least one bodypart or unique "
                "bodypart."
            )
        if UNIQUE_BODYPARTS_INDIVIDUAL in self.individuals:
            raise ValueError(
                f"{UNIQUE_BODYPARTS_INDIVIDUAL!r} cannot name an individual; DeepLabCut's wide format uses it for "
                "unique bodyparts, which are listed in unique_bodyparts."
            )

    @classmethod
    def from_config(cls, config: ProjectConfig) -> LabeledDataDescriptor:
        """The human labels a project's config describes: its scorer and keypoints, and ``x, y`` per keypoint.

        Multi-animal projects take ``individuals``, ``multianimalbodyparts`` and ``uniquebodyparts``; single-animal
        projects take their one individual and ``bodyparts``.

        Raises:
            ValueError: If the project lists no individuals, a single-animal project lists several, or the config
                describes no valid labels (see ``__post_init__``).
        """

        data_fields = KeypointDataFields.make_2d(with_likelihood=False)
        if not config.individuals:
            raise ValueError("The project lists no individuals.")
        if not config.multianimalproject:
            if len(config.individuals) > 1:
                raise ValueError(
                    f"The single-animal project lists {len(config.individuals)} individuals {config.individuals}; "
                    "it has one."
                )
            return cls(
                scorer=config.scorer,
                bodyparts=tuple(config.bodyparts),
                individuals=tuple(config.individuals),
                data_fields=data_fields,
            )
        return cls(
            scorer=config.scorer,
            bodyparts=tuple(config.multianimalbodyparts),
            individuals=tuple(config.individuals),
            unique_bodyparts=tuple(config.uniquebodyparts),
            data_fields=data_fields,
        )

    @property
    def multi_animal(self) -> bool:
        """Whether the labels name individuals."""

        return bool(self.individuals)

    @property
    def n_individuals(self) -> int | None:
        """Number of individuals in ``individuals``; ``None`` for single-animal labels, which have no individuals."""

        return len(self.individuals) if self.multi_animal else None

    @property
    def n_bodyparts(self) -> int:
        """Number of bodyparts for each individual.

        Unique bodyparts not included.
        """

        return len(self.bodyparts)

    @property
    def n_unique_bodyparts(self) -> int:
        """Number of unique bodyparts.

        Multi-animal only, not tied to an individual.
        0 for single-animal labels.
        """

        return len(self.unique_bodyparts)

    def keypoints(self) -> tuple[KeypointName, ...]:
        """Every keypoint, in the canonical order of tables and arrays.

        For multi-animal labels, each individual's bodyparts, then the unique bodyparts.
        For single-animal labels, the bodyparts directly.
        e.g. individuals ``mouse1, mouse2``, bodyparts ``nose, tail``, unique ``led``:
        ``(mouse1, nose), (mouse1, tail), (mouse2, nose), (mouse2, tail), (None, led)``.
        """

        if not self.multi_animal:
            return tuple(KeypointName(None, bodypart, BodypartScope.INDIVIDUAL) for bodypart in self.bodyparts)
        return (
            *(
                KeypointName(individual, bodypart, BodypartScope.INDIVIDUAL)
                for individual in self.individuals
                for bodypart in self.bodyparts
            ),
            *(KeypointName(None, bodypart, BodypartScope.UNIQUE) for bodypart in self.unique_bodyparts),
        )
