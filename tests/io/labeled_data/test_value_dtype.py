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

"""``value_dtype``: the type labels keep for a coordinate, from the types it is stored as."""

import logging

import numpy as np
import pytest

from dlccore.io.labeled_data.model import value_dtype


def test_without_a_name_messages_say_values(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        assert value_dtype([np.dtype("int64")]) == "float64"

    assert "Values: stored as ['int64']; read as float64." in caplog.text


def test_a_coordinate_with_no_stored_type_is_float64() -> None:
    assert value_dtype([]) == "float64"


@pytest.mark.skipif(
    np.dtype("longdouble").itemsize <= 8, reason="longdouble is float64 on this platform, and is kept as float64"
)
def test_a_float_wider_than_float64_is_refused() -> None:
    with pytest.raises(ValueError, match=r"Coordinate 'x': stored as \['float(96|128)'\]"):
        value_dtype([np.dtype("longdouble")], what="Coordinate 'x'")
