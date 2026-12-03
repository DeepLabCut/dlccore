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

from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from dlccore.io.labeled_data import KeypointDataFields, read_labeled_data
from dlccore.io.labeled_data._wide.identifiers import KeypointIdentifier, KeypointIdentifiers

FIXTURES_DIR = Path(__file__).parents[1] / "fixtures" / "labeled_data"
SINGLE = tuple(KeypointIdentifier("Sc", None, bodypart) for bodypart in ("nose", "tail"))
MULTI = (
    *(KeypointIdentifier("Sc", individual, bodypart) for individual in ("a", "b") for bodypart in ("nose", "tail")),
    KeypointIdentifier("Sc", "single", "corner"),
)


def test_a_keypoint_is_named_by_scorer_individual_and_bodypart_only() -> None:
    assert [field.name for field in fields(KeypointIdentifier)] == ["scorer", "individual", "bodypart"]


def test_keypoints_are_a_sequence_in_array_order() -> None:
    keypoints = KeypointIdentifiers(MULTI)

    assert len(keypoints) == len(MULTI)
    assert keypoints[2] == MULTI[2]
    assert tuple(keypoints) == MULTI
    assert MULTI[-1] in keypoints
    assert keypoints.index(MULTI[1]) == 1


def test_an_empty_set_is_falsy() -> None:
    assert not KeypointIdentifiers(())


def test_equal_keypoints_compare_and_hash_alike() -> None:
    first = KeypointIdentifiers(MULTI)
    second = KeypointIdentifiers(list(MULTI))  # a list is stored as a tuple

    assert first == second
    assert hash(first) == hash(second)
    assert first != KeypointIdentifiers(MULTI[:-1])


def test_keypoints_round_trip_through_json_with_a_type_adapter() -> None:
    adapter = TypeAdapter(KeypointIdentifiers)
    keypoints = KeypointIdentifiers(MULTI)

    assert adapter.validate_json(adapter.dump_json(keypoints)) == keypoints


def test_json_with_a_repeated_keypoint_is_refused() -> None:
    adapter = TypeAdapter(KeypointIdentifiers)
    payload = adapter.dump_json(KeypointIdentifiers(SINGLE))
    repeated = payload.replace(b'"bodypart":"tail"', b'"bodypart":"nose"')
    assert repeated != payload  # control: the payload was altered

    with pytest.raises(ValidationError, match="appears 2 times"):
        adapter.validate_json(repeated)


def test_keypoints_are_frozen() -> None:
    keypoints = KeypointIdentifiers(SINGLE)

    with pytest.raises(FrozenInstanceError):
        keypoints.identifiers = ()  # type: ignore[misc]


def test_a_keypoint_may_appear_once() -> None:
    with pytest.raises(ValueError, match="appears 2 times"):
        KeypointIdentifiers((*SINGLE, SINGLE[0]))


def test_individuals_are_named_on_every_keypoint_or_none() -> None:
    with pytest.raises(ValueError, match="1 of 3 keypoints are tied to an individual"):
        KeypointIdentifiers((*SINGLE, KeypointIdentifier("Sc", "a", "ear")))


def test_multi_animal_keypoints_name_their_individuals_and_bodyparts() -> None:
    keypoints = KeypointIdentifiers(MULTI)

    assert keypoints.multi_animal
    assert keypoints.individuals == ("a", "b")
    assert keypoints.bodyparts == ("nose", "tail")
    assert keypoints.unique_bodyparts == ("corner",)


def test_single_animal_keypoints_have_bodyparts_and_no_individuals() -> None:
    keypoints = KeypointIdentifiers(SINGLE)

    assert not keypoints.multi_animal
    assert (keypoints.individuals, keypoints.bodyparts, keypoints.unique_bodyparts) == ((), ("nose", "tail"), ())


def test_the_arrays_of_a_fixture_name_its_individuals_and_unique_bodyparts() -> None:
    labels = read_labeled_data(FIXTURES_DIR / "multi_animal_unique_bodyparts.h5").labeled_data
    keypoints = labels.to_arrays().identifiers

    assert keypoints.multi_animal
    assert keypoints.individuals
    assert keypoints.unique_bodyparts
    assert "single" not in keypoints.individuals


def test_selected_frames_keep_the_keypoints() -> None:
    arrays = read_labeled_data(FIXTURES_DIR / "single_animal_machine.h5").labeled_data.to_arrays()

    first_frame = replace(arrays, frames=arrays.frames[:1], xy=arrays.xy[:1], likelihood=arrays.likelihood[:1])

    assert first_frame.identifiers is arrays.identifiers


@pytest.mark.parametrize(
    ("names", "has_likelihood"), [(("x", "y"), False), (("x", "y", "likelihood"), True)], ids=["human", "machine"]
)
def test_data_fields_accept_deeplabcuts_2d_fields(names: tuple[str, ...], has_likelihood: bool) -> None:
    fields = KeypointDataFields(names)

    assert fields.has_likelihood is has_likelihood
    assert fields == KeypointDataFields.make_2d(with_likelihood=has_likelihood)
    assert hash(fields) == hash(KeypointDataFields(list(names)))  # a list is stored as a tuple


@pytest.mark.parametrize(
    "names",
    [("x", "y", "z"), ("y", "x"), ("x",), ("x", "y", "likelihood", "z"), ("likelihood", "x", "y")],
    ids=["triangulated", "swapped", "x_only", "extra", "likelihood_first"],
)
def test_data_fields_other_than_deeplabcuts_2d_ones_are_refused(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="not supported"):
        KeypointDataFields(names)


def test_data_fields_are_frozen() -> None:
    fields = KeypointDataFields.make_2d(with_likelihood=False)

    with pytest.raises(FrozenInstanceError):
        fields.names = ("x", "y", "likelihood")  # type: ignore[misc]
