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

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from dlccore.io.labeled_data import Keypoint, LabeledDataKeypoints, read_labeled_data

FIXTURES_DIR = Path(__file__).parents[1] / "fixtures" / "labeled_data"
SINGLE = tuple(Keypoint("Sc", None, bodypart) for bodypart in ("nose", "tail"))
MULTI = (
    *(Keypoint("Sc", individual, bodypart) for individual in ("a", "b") for bodypart in ("nose", "tail")),
    Keypoint("Sc", "single", "corner"),
)


def test_keypoints_are_a_sequence_in_array_order() -> None:
    keypoints = LabeledDataKeypoints(MULTI, has_likelihood=False)

    assert len(keypoints) == len(MULTI)
    assert keypoints[2] == MULTI[2]
    assert tuple(keypoints) == MULTI
    assert MULTI[-1] in keypoints
    assert keypoints.index(MULTI[1]) == 1


def test_an_empty_set_is_falsy() -> None:
    assert not LabeledDataKeypoints((), has_likelihood=False)


def test_equal_keypoints_compare_and_hash_alike() -> None:
    first = LabeledDataKeypoints(MULTI, has_likelihood=False)
    second = LabeledDataKeypoints(list(MULTI), has_likelihood=False)  # a list is stored as a tuple

    assert first == second
    assert hash(first) == hash(second)
    assert first != LabeledDataKeypoints(MULTI, has_likelihood=True)


def test_keypoints_round_trip_through_json_with_a_type_adapter() -> None:
    adapter = TypeAdapter(LabeledDataKeypoints)
    keypoints = LabeledDataKeypoints(MULTI, has_likelihood=True)

    assert adapter.validate_json(adapter.dump_json(keypoints)) == keypoints


def test_json_with_a_repeated_keypoint_is_refused() -> None:
    adapter = TypeAdapter(LabeledDataKeypoints)
    payload = adapter.dump_json(LabeledDataKeypoints(SINGLE, has_likelihood=False))
    repeated = payload.replace(b'"bodypart":"tail"', b'"bodypart":"nose"')
    assert repeated != payload  # control: the payload was altered

    with pytest.raises(ValidationError, match="appears 2 times"):
        adapter.validate_json(repeated)


def test_keypoints_are_frozen() -> None:
    keypoints = LabeledDataKeypoints(SINGLE, has_likelihood=False)

    with pytest.raises(FrozenInstanceError):
        keypoints.has_likelihood = True  # type: ignore[misc]


def test_a_keypoint_may_appear_once() -> None:
    with pytest.raises(ValueError, match="appears 2 times"):
        LabeledDataKeypoints((*SINGLE, SINGLE[0]), has_likelihood=False)


def test_individuals_are_named_on_every_keypoint_or_none() -> None:
    with pytest.raises(ValueError, match="1 of 3 keypoints are tied to an individual"):
        LabeledDataKeypoints((*SINGLE, Keypoint("Sc", "a", "ear")), has_likelihood=False)


def test_multi_animal_keypoints_name_their_individuals_and_bodyparts() -> None:
    keypoints = LabeledDataKeypoints(MULTI, has_likelihood=False)

    assert keypoints.multi_animal
    assert keypoints.individuals == ("a", "b")
    assert keypoints.bodyparts == ("nose", "tail")
    assert keypoints.unique_bodyparts == ("corner",)


def test_single_animal_keypoints_have_bodyparts_and_no_individuals() -> None:
    keypoints = LabeledDataKeypoints(SINGLE, has_likelihood=False)

    assert not keypoints.multi_animal
    assert (keypoints.individuals, keypoints.bodyparts, keypoints.unique_bodyparts) == ((), ("nose", "tail"), ())


def test_the_arrays_of_a_fixture_name_its_individuals_and_unique_bodyparts() -> None:
    keypoints = read_labeled_data(FIXTURES_DIR / "multi_animal_unique_bodyparts.h5").labeled_data.to_arrays().keypoints

    assert keypoints.multi_animal
    assert keypoints.individuals
    assert keypoints.unique_bodyparts
    assert "single" not in keypoints.individuals


def test_selected_frames_keep_the_keypoints() -> None:
    arrays = read_labeled_data(FIXTURES_DIR / "single_animal_machine.h5").labeled_data.to_arrays()

    first_frame = replace(arrays, frames=arrays.frames[:1], xy=arrays.xy[:1], likelihood=arrays.likelihood[:1])

    assert first_frame.keypoints is arrays.keypoints
