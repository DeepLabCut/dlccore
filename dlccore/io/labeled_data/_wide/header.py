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

"""DeepLabCut's wide labeled-data column header, grouped into keypoints without dropping any column."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

from dlccore.io.labeled_data._wide.identifiers import KeypointIdentifier, KeypointIdentifiers
from dlccore.io.labeled_data._wide.row_index import frame_part_as_text
from dlccore.io.labeled_data.model import (
    LIKELIHOOD_COORD,
    POSITION_COORDS,
    KeypointDataFields,
    LabeledDataDescriptor,
)

# Default value for a single-animal project with no defined individual.
# This is a default value, not a sentinel.
# Use it only where a three-level header is read.
# Never compare against it since it is also allowed in multi-animal projects.
# It does not mean "read from a three-level file" or "single-animal".
# A caller with an individual name from the project config should rename it (``LabeledData.rename_individuals``).

# TODO @C-Achard 2026-12-18 It differs from ``ProjectConfig``'s default individual, ``individual_1``:
# see the strict xfail ``test_a_single_animal_config_and_labels_share_the_same_default_individual``.
DEFAULT_INDIVIDUAL = "animal"

_T = TypeVar("_T")


class WideHeader(str, Enum):
    """The column header of DeepLabCut's wide table: picked by writers, recognised by readers.

    ``THREE_LEVELS`` is ``(scorer, bodyparts, coords)``: one individual and no unique bodyparts.
    ``FOUR_LEVELS`` is ``(scorer, individuals, bodyparts, coords)``.
    """

    # TODO: Once the latest DeepLabCut release reads labels through dlccore, single-animal labels are written with
    # four levels and writers refuse THREE_LEVELS. The member stays: readers still recognise three-level files.
    THREE_LEVELS = "three_levels"  # Legacy single-animal format
    FOUR_LEVELS = "four_levels"  # Legacy multi-animal format

    @property
    def level_names(self) -> tuple[str, ...]:
        """The header's level names, outermost first."""

        return _LEVEL_NAMES[self]

    @classmethod
    def of_level_names(cls, level_names: Iterable[str | None]) -> WideHeader | None:
        """The header these level names are, or ``None`` if they are none."""

        return _HEADERS_BY_LEVEL_NAMES.get(tuple(level_names))


_LEVEL_NAMES: dict[WideHeader, tuple[str, ...]] = {
    WideHeader.THREE_LEVELS: ("scorer", "bodyparts", "coords"),
    WideHeader.FOUR_LEVELS: ("scorer", "individuals", "bodyparts", "coords"),
}
_HEADERS_BY_LEVEL_NAMES: dict[tuple[str | None, ...], WideHeader] = {
    level_names: header for header, level_names in _LEVEL_NAMES.items()
}


@dataclass(frozen=True)
class KeypointColumns:
    """The columns of one keypoint in a wide header.

    Attributes:
        identifier: The keypoint's identifier. The individual is ``None`` in a single-animal header, and the scope is
            ``UNIQUE`` only when the individual is ``"single"``.
        coords: The coordinate name of each column (e.g. ``"x"``), in column order, duplicates kept.
        positions: Each column's index in the header, aligned with ``coords``.
    """

    identifier: KeypointIdentifier
    coords: tuple[str, ...]
    positions: tuple[int, ...]


@dataclass(frozen=True)
class LabeledDataHeader:
    """A wide labeled-data column header, classified.

    Attributes:
        level_names: The header's level names, as stored.
        wide_header: The DeepLabCut header these level names match, or ``None`` if they match none.
        keypoints: The keypoints, in order of first appearance; empty when ``wide_header`` is ``None``.
        unrecognised_columns: The raw column tuples, kept only when ``wide_header`` is ``None`` so that nothing is lost.
    """

    level_names: tuple[str | None, ...]
    wide_header: WideHeader | None
    keypoints: tuple[KeypointColumns, ...] = ()
    unrecognised_columns: tuple[tuple[str, ...], ...] = ()


HEADER_DEPTHS: tuple[int, ...] = tuple(sorted({len(names) for names in _LEVEL_NAMES.values()}, reverse=True))


def classify_labeled_data_header(
    level_names: Iterable[str | None],
    columns: Iterable[tuple[str, ...]],
) -> LabeledDataHeader:
    """Group a wide header's columns into keypoints.

    Each column is read on its own and grouped by (scorer, individual, bodypart). The header is never expanded
    from its per-level values (a MultiIndex's ``levels``), which would add keypoints that have no column.

    Reordered headers give the same keypoints at other positions,
    any missing pair is omitted rather than padded, and duplicated columns are kept.

    Args:
        level_names: The header's level names, outermost first.
        columns: One tuple per column, aligned with ``level_names``.
    """

    level_names = tuple(level_names)
    columns = tuple(tuple(column) for column in columns)
    wide_header = WideHeader.of_level_names(level_names)

    if wide_header is None:
        return LabeledDataHeader(level_names=level_names, wide_header=wide_header, unrecognised_columns=columns)

    groups: dict[tuple[str, str | None, str], list[tuple[str, int]]] = {}

    for position, column in enumerate(columns):
        if wide_header is WideHeader.THREE_LEVELS:
            scorer, bodypart, coord = column
            individual = None
        else:
            scorer, individual, bodypart, coord = column

        groups.setdefault((scorer, individual, bodypart), []).append((coord, position))

    keypoints = tuple(
        KeypointColumns(
            identifier=KeypointIdentifier(scorer=scorer, individual=individual, bodypart=bodypart),
            coords=tuple(coord for coord, _position in members),
            positions=tuple(position for _coord, position in members),
        )
        for (scorer, individual, bodypart), members in groups.items()
    )

    return LabeledDataHeader(level_names=level_names, wide_header=wide_header, keypoints=keypoints)


def descriptor_of(header: LabeledDataHeader) -> LabeledDataDescriptor:
    """Build the header's ``LabeledDataDescriptor``.

    Bodyparts stored with individual ``"single"`` are ``unique_bodyparts``.
    Names are in first-seen order, as text (``identifier_as_text``).

    Raises:
        ValueError: If the header is unrecognised or empty, has a name that is neither text nor an integer, names
            several scorers, mixes or has unsupported data fields, lacks a bodypart for some individual, or holds
            anything ``LabeledDataDescriptor`` refuses.
    """

    if header.wide_header is None:
        raise ValueError(f"Header levels {header.level_names} are not DeepLabCut's; the labels have no description.")
    if not header.keypoints:
        raise ValueError("The header has no keypoints; the labels have no description.")

    identifiers = KeypointIdentifiers(tuple(identifier_as_text(k.identifier) for k in header.keypoints))
    scorers = _unique_in_order(k.scorer for k in identifiers)
    if len(scorers) > 1:
        raise ValueError(f"The header names {len(scorers)} scorers {scorers}; labeled data has one.")
    stored = _unique_in_order(_canonical_coords(k.coords) for k in header.keypoints)
    if len(stored) > 1:
        raise ValueError(f"Keypoints store different data fields {stored}; every keypoint stores the same.")

    labeled = {(k.individual, k.bodypart) for k in identifiers if k.individual in identifiers.individuals}
    missing = [
        (individual, bodypart)
        for individual in identifiers.individuals
        for bodypart in identifiers.bodyparts
        if (individual, bodypart) not in labeled
    ]
    if missing:
        raise ValueError(
            f"The header has no columns for {len(missing)} (individual, bodypart) pairs, e.g. {missing[0]}; "
            "every individual has every bodypart."
        )

    return LabeledDataDescriptor(
        scorer=scorers[0],
        bodyparts=identifiers.bodyparts,
        individuals=identifiers.individuals,
        unique_bodyparts=identifiers.unique_bodyparts,
        data_fields=KeypointDataFields(stored[0]),
    )


def identifier_as_text(identifier: KeypointIdentifier) -> KeypointIdentifier:
    """Return ``identifier`` with its names as text, by the rule for frame parts (``frame_part_as_text``).

    A name stored as an integer, e.g. bodypart ``1`` written by a conversion script, becomes ``"1"``. A three-level
    header stores no individual, so its keypoints get ``DEFAULT_INDIVIDUAL``.

    Raises:
        ValueError: If a name is neither text nor an integer.
    """

    def text(name: object) -> str:
        if (converted := frame_part_as_text(name)) is None:
            raise ValueError(f"{identifier} has a name {name!r} that is neither text nor an integer.")
        return converted

    individual = DEFAULT_INDIVIDUAL if identifier.individual is None else text(identifier.individual)
    return KeypointIdentifier(text(identifier.scorer), individual, text(identifier.bodypart))


def _canonical_coords(coords: tuple[str, ...]) -> tuple[str, ...]:
    """``coords`` in DeepLabCut's order (``x``, ``y``, ``likelihood``) if they are those, each once; else as stored."""

    ordered = tuple(coord for coord in (*POSITION_COORDS, LIKELIHOOD_COORD) if coord in coords)
    return ordered if sorted(ordered) == sorted(coords) else coords


def _unique_in_order(values: Iterable[_T]) -> tuple[_T, ...]:
    return tuple(dict.fromkeys(values))
