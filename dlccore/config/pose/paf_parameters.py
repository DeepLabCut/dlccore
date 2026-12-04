#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/main/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#
from pydantic import Field

from dlccore.config import DLCBaseConfig
from dlccore.config.validation import NonNegativeInt


class PAFParameters(DLCBaseConfig):
    paf_graph: list[list[NonNegativeInt]] = Field(default_factory=list)
    num_limbs: NonNegativeInt = 0
    paf_edges_to_keep: list[NonNegativeInt] = Field(default_factory=list)
