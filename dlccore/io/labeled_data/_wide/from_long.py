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

from dlccore.io.labeled_data._wide.header import MULTI_ANIMAL_LEVELS, SINGLE_ANIMAL_LEVELS
from dlccore.io.labeled_data.long.model import FRAME_COLUMNS, LabeledData, identity_values
from dlccore.io.labeled_data.model import LIKELIHOOD_COORD, POSITION_COORDS


def long_to_wide(labels: LabeledData) -> pd.DataFrame:
    """Return the wide table DeepLabCut writes today for these labels.

    One row per frame, indexed by path parts.
    Levels must hold plain text, never categoricals: DeepLabCut and
    napari-deeplabcut group on them without ``observed=``.

    Args:
        labels: The labels to write.
    """

    long = labels.to_long_df()
    keypoints = labels.keypoints
    coords = (*POSITION_COORDS, LIKELIHOOD_COORD) if keypoints.has_likelihood else POSITION_COORDS
    n_frames, n_keypoints = long["frame_index"].nunique(), len(keypoints)

    # The long table has one row per (frame, keypoint), all of a frame's keypoints together, in the same order for
    # every frame.
    frames = long.iloc[::n_keypoints] if n_keypoints else long.iloc[:0]

    # The column header is built from the keypoints, not from the rows; labels with no frames
    # are written as a header-only file.
    columns = pd.MultiIndex.from_arrays(
        [
            *(
                pd.Index(values, dtype=object).repeat(len(coords))
                for values in identity_values(keypoints, multi_animal=keypoints.multi_animal).values()
            ),
            list(coords) * n_keypoints,
        ],
        names=MULTI_ANIMAL_LEVELS if keypoints.multi_animal else SINGLE_ANIMAL_LEVELS,
    )
    index = pd.MultiIndex.from_arrays([frames[name].astype(str).to_numpy() for name in FRAME_COLUMNS])
    values = long[list(coords)].to_numpy().reshape(n_frames, n_keypoints * len(coords))

    return pd.DataFrame(values, index=index, columns=columns)
