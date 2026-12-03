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

from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest

from dlccore.io.labeled_data import KeypointDataFields, LabeledData, LabeledDataArrays
from dlccore.io.labeled_data._wide.identifiers import KeypointIdentifier, KeypointIdentifiers

FRAMES = (("labeled-data", "s1", "img0.png"), ("labeled-data", "s1", "img1.png"))
KEYPOINTS = tuple(KeypointIdentifier("Sc", None, bodypart) for bodypart in ("nose", "tail", "ear"))


def _arrays(**changes: object) -> LabeledDataArrays:
    arrays = LabeledDataArrays(
        FRAMES,
        KeypointIdentifiers(KEYPOINTS),
        KeypointDataFields.make_2d(with_likelihood=True),
        np.zeros((2, 3, 2)),
        np.zeros((2, 3)),
    )
    return replace(arrays, **changes)


def test_arrays_matching_their_frames_and_keypoints_are_built() -> None:
    # Control for the refusals below.
    assert _arrays().xy.shape == (2, 3, 2)


@pytest.mark.parametrize(
    "xy",
    [np.zeros((3, 3, 2)), np.zeros((2, 2, 2)), np.zeros((2, 3, 3)), np.zeros((2, 3))],
    ids=["frames", "keypoints", "coordinates", "rank"],
)
def test_xy_must_have_one_pair_per_frame_and_keypoint(xy: np.ndarray) -> None:
    with pytest.raises(ValueError, match="xy"):
        _arrays(xy=xy)


@pytest.mark.parametrize("likelihood", [np.zeros((3, 3)), np.zeros((2, 2)), np.zeros((2, 3, 1))])
def test_likelihood_must_have_one_value_per_frame_and_keypoint(likelihood: np.ndarray) -> None:
    with pytest.raises(ValueError, match="likelihood"):
        _arrays(likelihood=likelihood)


@pytest.mark.parametrize("has_likelihood", [True, False])
def test_likelihood_is_present_exactly_when_the_data_fields_say_so(has_likelihood: bool) -> None:
    data_fields = KeypointDataFields.make_2d(with_likelihood=not has_likelihood)

    with pytest.raises(ValueError, match="has_likelihood"):
        _arrays(data_fields=data_fields, likelihood=np.zeros((2, 3)) if has_likelihood else None)


def _with_coords(coords: list[str], values: list[object]) -> LabeledData:
    columns = pd.MultiIndex.from_tuples([("Sc", "nose", c) for c in coords], names=["scorer", "bodyparts", "coords"])
    return LabeledData.from_wide_df(pd.DataFrame([values], columns=columns, index=["labeled-data/v1/img0.png"]))


def test_plain_x_and_y_are_interpreted() -> None:
    arrays = _with_coords(["x", "y"], [1.0, 2.0]).to_arrays()

    assert (arrays.xy.tolist(), arrays.labeled.tolist()) == ([[[1.0, 2.0]]], [[True]])


@pytest.mark.parametrize(
    ("x", "y"),
    [(0.0, 0.0), (-1.0, -1.0), (3.5, -0.25)],
    ids=["origin", "minus_one_pair", "negative"],
)
def test_a_pair_with_both_values_is_labeled_whatever_they_are(x: float, y: float) -> None:
    # Negative coordinates and DeepLabCut's (-1, -1) are facts here; what they mean is each consumer's rule.
    arrays = _with_coords(["x", "y"], [x, y]).to_arrays()

    assert arrays.labeled.tolist() == [[True]]
    assert arrays.xy.tolist() == [[[x, y]]]


@pytest.mark.parametrize(
    ("x", "y"), [(float("nan"), float("nan")), (float("nan"), 2.0)], ids=["missing", "half_missing"]
)
def test_a_pair_with_a_missing_value_is_not_labeled_and_keeps_the_other(x: float, y: float) -> None:
    arrays = _with_coords(["x", "y"], [x, y]).to_arrays()

    assert arrays.labeled.tolist() == [[False]]
    np.testing.assert_array_equal(arrays.xy[0, 0], [x, y])


def test_a_keypoint_is_named_by_scorer_individual_and_bodypart_only() -> None:
    assert [field.name for field in fields(KeypointIdentifier)] == ["scorer", "individual", "bodypart"]
