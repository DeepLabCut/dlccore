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

"""``VALUE_DTYPES`` and ``value_dtype``: the one type each value column has, and how stored types are read as it."""

import warnings

import numpy as np
import pytest

from dlccore.io.labeled_data.model import LIKELIHOOD_COORD, POSITION_COORDS, VALUE_DTYPES, value_dtype


def test_each_value_column_has_its_own_type() -> None:
    # A new value column (e.g. z) fails here until its type is decided.
    assert dict(VALUE_DTYPES) == {"x": "float32", "y": "float32", "likelihood": "float64"}
    assert set(VALUE_DTYPES) == {*POSITION_COORDS, LIKELIHOOD_COORD}


def test_a_column_with_no_type_is_refused() -> None:
    with pytest.raises(ValueError, match="Column 'z' has no type in VALUE_DTYPES"):
        value_dtype("z", [np.dtype("float32")])


@pytest.mark.parametrize("column", ["x", "likelihood"])
@pytest.mark.parametrize("stored", [["float32"], ["float64"], ["float32", "float64"], []], ids=str)
def test_float32_float64_or_nothing_is_read_as_the_columns_type_quietly(column: str, stored: list[str]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert value_dtype(column, [np.dtype(t) for t in stored]) == VALUE_DTYPES[column]


@pytest.mark.parametrize("stored", ["float16", "int64", "uint8"])
def test_float16_or_integers_are_read_as_the_columns_type_with_a_warning(stored: str) -> None:
    with pytest.warns(UserWarning, match=rf"^Coordinate 'x': stored as \['{stored}'\]; read as float32\.$"):
        assert value_dtype("x", [np.dtype(stored)]) == "float32"


def test_messages_name_the_values_when_asked() -> None:
    with pytest.warns(UserWarning, match=r"^Likelihoods: stored as \['float32', 'int64'\]; read as float64\.$"):
        value_dtype("likelihood", [np.dtype("int64"), np.dtype("float32")], what="Likelihoods")


@pytest.mark.parametrize("stored", ["complex128", "bool", "object"])
def test_other_types_are_refused(stored: str) -> None:
    with pytest.raises(ValueError, match=rf"Coordinate 'x': stored as \['{stored}'\]"):
        value_dtype("x", [np.dtype(stored)])


@pytest.mark.skipif(
    np.dtype("longdouble").itemsize <= 8, reason="longdouble is float64 on this platform, and is read quietly"
)
def test_a_float_wider_than_float64_is_refused() -> None:
    with pytest.raises(ValueError, match=r"Coordinate 'x': stored as \['float(96|128)'\]"):
        value_dtype("x", [np.dtype("longdouble")])
