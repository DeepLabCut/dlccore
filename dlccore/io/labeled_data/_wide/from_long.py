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

"""``LabeledData`` as DeepLabCut's current wide table: the one form this package writes."""

from __future__ import annotations

import pandas as pd

from dlccore.io.labeled_data._wide.header import MULTI_ANIMAL_LEVELS, SINGLE_ANIMAL_LEVELS, WideHeader
from dlccore.io.labeled_data._wide.identifiers import wide_individual
from dlccore.io.labeled_data.long.model import FRAME_COLUMNS, LabeledData
from dlccore.io.labeled_data.model import UNIQUE_BODYPARTS_INDIVIDUAL, LabeledDataDescriptor

_LEVEL_NAMES = {WideHeader.THREE_LEVELS: SINGLE_ANIMAL_LEVELS, WideHeader.FOUR_LEVELS: MULTI_ANIMAL_LEVELS}


def long_to_wide(labels: LabeledData, *, header: WideHeader) -> pd.DataFrame:
    """Return the wide table DeepLabCut writes today for these labels.

    One row per frame, indexed by path parts.
    Levels must hold plain text, never categoricals: DeepLabCut and
    napari-deeplabcut group on them without ``observed=``.

    Args:
        labels: The labels to write.
        header: The column header to write; ``THREE_LEVELS`` drops the individual's name.

    Raises:
        ValueError: If the labels do not fit ``header`` (see ``_check_fits``), or have individuals but no bodyparts
            per individual: the wide header has one column per (individual, bodypart), so an individual without
            bodyparts has no column and would be lost.
    """

    descriptor = labels.descriptor
    _check_fits(descriptor, header)
    if descriptor.individuals and not descriptor.bodyparts:
        raise ValueError(
            f"Cannot write a wide table: individuals {descriptor.individuals} have no bodyparts, so the file would "
            "lose them. A wide table has one column per (individual, bodypart), with unique bodyparts under "
            f"{UNIQUE_BODYPARTS_INDIVIDUAL!r}. "
            "An individual without bodyparts cannot get a column, so reading the file "
            "back would lose the individual."
        )

    long = labels.to_long_df()
    keypoints = descriptor.keypoints()
    coords = descriptor.data_fields.names
    n_frames, n_keypoints = long["frame_position"].nunique(), len(keypoints)

    # The long table has one row per (frame, keypoint), all of a frame's keypoints together, in the same order for
    # every frame.
    frames = long.iloc[::n_keypoints] if n_keypoints else long.iloc[:0]

    # The column header is built from the descriptor, not from the rows; labels with no frames
    # are written as a header-only file. Unique bodyparts go back under "single".
    names = _LEVEL_NAMES[header]
    per_keypoint = {
        "scorer": [descriptor.scorer] * n_keypoints,
        "individuals": [wide_individual(k) for k in keypoints],
        "bodyparts": [k.bodypart for k in keypoints],
    }
    columns = pd.MultiIndex.from_arrays(
        [*(pd.Index(per_keypoint[name]).repeat(len(coords)) for name in names[:-1]), list(coords) * n_keypoints],
        names=names,
    )
    index = pd.MultiIndex.from_arrays([frames[name].astype(str).to_numpy() for name in FRAME_COLUMNS])
    values = long[list(coords)].to_numpy().reshape(n_frames, n_keypoints * len(coords))
    wide = pd.DataFrame(values, index=index, columns=columns)

    dtypes = {coord: long[coord].dtype for coord in coords}
    if len(set(dtypes.values())) > 1:
        wide = wide.astype(dict(zip(columns, [dtypes[coord] for coord in coords] * n_keypoints, strict=True)))
    return wide


def _check_fits(descriptor: LabeledDataDescriptor, header: WideHeader) -> None:
    """Raise if ``header`` cannot hold the labels ``descriptor`` describes."""

    if header is WideHeader.THREE_LEVELS:
        if len(descriptor.individuals) > 1:
            raise ValueError(
                f"Cannot write a three-level wide table: it has no individuals level, so it holds one individual, "
                f"and the labels have {len(descriptor.individuals)} {descriptor.individuals}. Write four levels."
            )
        if descriptor.unique_bodyparts:
            raise ValueError(
                f"Cannot write a three-level wide table: unique bodyparts {descriptor.unique_bodyparts} are stored "
                f"under the individual {UNIQUE_BODYPARTS_INDIVIDUAL!r}, which needs the individuals level. Write four "
                "levels."
            )
    elif not descriptor.individuals:
        # TODO: Remove once single-animal labels have a default individual.
        raise ValueError("Cannot write a four-level wide table: the labels have no individuals. Write three levels.")
