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

"""The ``LabeledDataDescriptor`` of DeepLabCut's wide labeled-data header, built through the header checks."""

from __future__ import annotations

from dlccore.io.labeled_data._checks.file import (
    header_is_unrecognised,
    keypoints_missing_likelihood,
    keypoints_with_empty_individual,
    keypoints_with_unrecognised_coords,
    missing_keypoints,
    several_scorers,
)
from dlccore.io.labeled_data._wide.header import DEFAULT_INDIVIDUAL, LabeledDataHeader
from dlccore.io.labeled_data._wide.identifiers import KeypointIdentifier, KeypointIdentifiers
from dlccore.io.labeled_data._wide.row_index import frame_part_as_text
from dlccore.io.labeled_data.model import (
    LIKELIHOOD_COORD,
    POSITION_COORDS,
    KeypointDataFields,
    LabeledDataDescriptor,
)


def descriptor_of(header: LabeledDataHeader) -> LabeledDataDescriptor:
    """Build the header's ``LabeledDataDescriptor``.

    Bodyparts stored with individual ``"single"`` are ``unique_bodyparts``.
    Names are in first-seen order, as text (``identifier_as_text``).

    Raises:
        ValueError: If the header is unrecognised or empty, names several scorers or an empty individual, mixes or
            has unsupported data fields, lacks a bodypart for some individual, has a name that is neither text nor an
            integer, or holds anything ``LabeledDataDescriptor`` refuses.
            Each reason but an empty header is a check in ``_checks.file``, which validation reports.
    """

    if header_is_unrecognised(header):
        raise ValueError(f"Header levels {header.level_names} are not DeepLabCut's; the labels have no description.")
    if not header.keypoints:
        raise ValueError("The header has no keypoints; the labels have no description.")
    if scorers := several_scorers(header):
        raise ValueError(f"The header names {len(scorers)} scorers {scorers}; labeled data has one.")
    if unnamed := keypoints_with_empty_individual(header):
        raise ValueError(
            f"{len(unnamed)} keypoints are stored under individual '', e.g. {unnamed[0]}; every individual has a name."
        )
    if unrecognised := keypoints_with_unrecognised_coords(header):
        columns = unrecognised[0]
        raise ValueError(
            f"{columns.identifier} has coordinates {list(columns.coords)}; x, y and optionally likelihood are "
            "needed, each once."
        )
    if lacking := keypoints_missing_likelihood(header):
        stores = next(columns.identifier for columns in header.keypoints if LIKELIHOOD_COORD in columns.coords)
        raise ValueError(
            f"Some keypoints store a likelihood and others do not: {stores} does, {lacking[0].identifier} does not."
        )
    if missing := missing_keypoints(header):
        raise ValueError(
            f"The header has no columns for {len(missing)} (individual, bodypart) pairs, e.g. "
            f"({missing[0].individual!r}, {missing[0].bodypart!r}); every individual has every bodypart."
        )

    identifiers = KeypointIdentifiers(tuple(identifier_as_text(k.identifier) for k in header.keypoints))
    return LabeledDataDescriptor(
        scorer=identifiers[0].scorer,
        bodyparts=identifiers.bodyparts,
        individuals=identifiers.individuals,
        unique_bodyparts=identifiers.unique_bodyparts,
        data_fields=KeypointDataFields(_canonical_coords(header.keypoints[0].coords)),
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
