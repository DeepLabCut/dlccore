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

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dlccore.io.labeled_data import KeypointDataFields, LabeledData, LabeledDataArrays, LabeledDataDescriptor

FRAMES = (("labeled-data", "s1", "img0.png"), ("labeled-data", "s1", "img1.png"))
DESCRIPTOR = LabeledDataDescriptor(
    scorer="Sc",
    bodyparts=("nose", "tail", "ear"),
    individuals=("mouse",),
    data_fields=KeypointDataFields.make_2d(with_likelihood=True),
)


def _arrays(**changes: object) -> LabeledDataArrays:
    arrays = LabeledDataArrays(FRAMES, DESCRIPTOR, np.zeros((2, 3, 2)), np.zeros((2, 3)))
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
        _arrays(
            descriptor=replace(DESCRIPTOR, data_fields=data_fields),
            likelihood=np.zeros((2, 3)) if has_likelihood else None,
        )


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


def test_column_k_is_the_descriptors_kth_keypoint() -> None:
    columns = pd.MultiIndex.from_tuples(
        [
            ("Sc", individual, bodypart, coord)
            for individual, bodypart in [("single", "led"), ("m1", "nose")]
            for coord in ("x", "y")
        ],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    labels = LabeledData.from_wide_df(
        pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=columns, index=["labeled-data/v1/img0.png"])
    )

    arrays = labels.to_arrays()

    assert arrays.descriptor == labels.descriptor
    assert [(k.individual, k.bodypart) for k in arrays.descriptor.keypoints()] == [("m1", "nose"), (None, "led")]
    assert arrays.xy.tolist() == [[[3.0, 4.0], [1.0, 2.0]]]


MULTI = LabeledDataDescriptor(
    scorer="Sc",
    bodyparts=("nose", "tail"),
    individuals=("m1", "m2", "m3"),
    unique_bodyparts=("led", "cue"),
    data_fields=KeypointDataFields.make_2d(with_likelihood=False),
)
# Each keypoint's position on axis 1 of xy.
POSITION = {(name.individual, name.bodypart): k for k, name in enumerate(MULTI.keypoints())}


def _numbered(descriptor: LabeledDataDescriptor) -> LabeledDataArrays:
    # Each value names its frame, keypoint and coordinate: 100 * frame + 10 * keypoint + coordinate.
    keypoints = len(descriptor.keypoints())
    xy = 100 * np.arange(2)[:, None, None] + 10 * np.arange(keypoints)[None, :, None] + np.arange(2)[None, None, :]
    xy = xy.astype(float)
    xy.setflags(write=False)
    return LabeledDataArrays(FRAMES, descriptor, xy, None)


def test_bodyparts_with_individuals_follow_individuals_then_bodyparts() -> None:
    arrays = _numbered(MULTI)

    grid = arrays.bodyparts_with_individuals_xy()

    assert grid.shape == (2, 3, 2, 2)
    for i, individual in enumerate(MULTI.individuals):
        for b, bodypart in enumerate(MULTI.bodyparts):
            np.testing.assert_array_equal(grid[:, i, b], arrays.xy[:, POSITION[individual, bodypart]])


def test_unique_bodyparts_follow_unique_bodyparts() -> None:
    arrays = _numbered(MULTI)

    unique = arrays.unique_bodyparts_xy()

    assert unique.shape == (2, 2, 2)
    for u, bodypart in enumerate(MULTI.unique_bodyparts):
        np.testing.assert_array_equal(unique[:, u], arrays.xy[:, POSITION[None, bodypart]])


def test_single_animal_labels_are_one_individual_and_no_unique_bodyparts() -> None:
    arrays = _numbered(replace(DESCRIPTOR, data_fields=KeypointDataFields.make_2d(with_likelihood=False)))

    assert arrays.bodyparts_with_individuals_xy().shape == (2, 1, 3, 2)
    np.testing.assert_array_equal(arrays.bodyparts_with_individuals_xy()[:, 0], arrays.xy)
    assert arrays.unique_bodyparts_xy().shape == (2, 0, 2)


def test_multi_animal_labels_without_unique_bodyparts_have_an_empty_unique_view() -> None:
    arrays = _numbered(replace(MULTI, unique_bodyparts=()))

    assert arrays.bodyparts_with_individuals_xy().shape == (2, 3, 2, 2)
    assert arrays.unique_bodyparts_xy().shape == (2, 0, 2)


def test_labels_without_frames_have_empty_views() -> None:
    arrays = LabeledDataArrays((), MULTI, np.zeros((0, 8, 2)), None)

    assert arrays.bodyparts_with_individuals_xy().shape == (0, 3, 2, 2)
    assert arrays.unique_bodyparts_xy().shape == (0, 2, 2)


@pytest.mark.parametrize("view", ["bodyparts_with_individuals_xy", "unique_bodyparts_xy"])
def test_views_share_xys_memory_and_are_read_only(view: str) -> None:
    arrays = _numbered(MULTI)

    viewed = getattr(arrays, view)()

    assert np.shares_memory(viewed, arrays.xy)
    assert not viewed.flags.writeable


@pytest.mark.parametrize("view", ["bodyparts_with_individuals_xy", "unique_bodyparts_xy"])
def test_views_of_xy_stored_in_another_memory_layout_do_not_copy(view: str) -> None:
    # xy as a slice of a larger, Fortran-ordered array: not contiguous along any axis.
    base = np.asfortranarray(np.zeros((2, 8, 3)))
    arrays = LabeledDataArrays(FRAMES, MULTI, base[:, :, :2], None)

    assert np.shares_memory(getattr(arrays, view)(), base)
