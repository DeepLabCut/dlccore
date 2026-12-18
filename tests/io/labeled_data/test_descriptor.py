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

import pytest
from pydantic import TypeAdapter, ValidationError

from dlccore.config.project_config import ProjectConfig
from dlccore.io.labeled_data import (
    BodypartScope,
    KeypointDataFields,
    KeypointName,
    LabeledDataDescriptor,
    WideHeader,
)
from dlccore.io.labeled_data._wide.descriptor import descriptor_of
from dlccore.io.labeled_data._wide.header import classify_labeled_data_header

HUMAN = KeypointDataFields.make_2d(with_likelihood=False)
SINGLE = LabeledDataDescriptor(scorer="me", bodyparts=("nose", "tail"), individuals=("mouse",), data_fields=HUMAN)
MULTI = LabeledDataDescriptor(
    scorer="me",
    bodyparts=("nose", "tail"),
    individuals=("mouse1", "mouse2"),
    unique_bodyparts=("led",),
    data_fields=HUMAN,
)


def test_single_animal_keypoints_are_the_bodyparts_of_the_one_individual() -> None:
    assert SINGLE.keypoints() == (
        KeypointName("mouse", "nose", BodypartScope.INDIVIDUAL),
        KeypointName("mouse", "tail", BodypartScope.INDIVIDUAL),
    )


def test_multi_animal_keypoints_are_individual_major_then_unique_bodyparts() -> None:
    assert MULTI.keypoints() == (
        KeypointName("mouse1", "nose", BodypartScope.INDIVIDUAL),
        KeypointName("mouse1", "tail", BodypartScope.INDIVIDUAL),
        KeypointName("mouse2", "nose", BodypartScope.INDIVIDUAL),
        KeypointName("mouse2", "tail", BodypartScope.INDIVIDUAL),
        KeypointName(None, "led", BodypartScope.UNIQUE),
    )


def test_only_unique_bodyparts_have_no_individual() -> None:
    assert [k.individual is None for k in (*SINGLE.keypoints(), *MULTI.keypoints())] == [
        k.scope is BodypartScope.UNIQUE for k in (*SINGLE.keypoints(), *MULTI.keypoints())
    ]


def test_single_animal_labels_count_one_individual() -> None:
    assert (SINGLE.n_individuals, SINGLE.n_bodyparts, SINGLE.n_unique_bodyparts) == (1, 2, 0)


def test_multi_animal_counts_keep_unique_bodyparts_apart_from_bodyparts() -> None:
    assert (MULTI.n_individuals, MULTI.n_bodyparts, MULTI.n_unique_bodyparts) == (2, 2, 1)
    assert MULTI.n_individuals * MULTI.n_bodyparts + MULTI.n_unique_bodyparts == len(MULTI.keypoints())


def test_multi_animal_labels_may_have_no_unique_bodyparts() -> None:
    descriptor = LabeledDataDescriptor(scorer="me", bodyparts=("nose",), individuals=("a", "b"), data_fields=HUMAN)

    assert [k.individual for k in descriptor.keypoints()] == ["a", "b"]


def test_equal_descriptors_compare_and_hash_alike() -> None:
    from_lists = LabeledDataDescriptor(
        scorer="me",
        bodyparts=["nose", "tail"],  # type: ignore[arg-type]  # a list is stored as a tuple
        individuals=["mouse1", "mouse2"],  # type: ignore[arg-type]
        unique_bodyparts=["led"],  # type: ignore[arg-type]
        data_fields=HUMAN,
    )

    assert from_lists == MULTI
    assert hash(from_lists) == hash(MULTI)
    assert (
        LabeledDataDescriptor(
            scorer="me",
            bodyparts=("tail", "nose"),
            individuals=("mouse1", "mouse2"),
            unique_bodyparts=("led",),
            data_fields=HUMAN,
        )
        != MULTI
    )


def test_a_descriptor_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        LabeledDataDescriptor("me", ("nose",), ("a",), data_fields=HUMAN)  # type: ignore[misc]


def test_a_descriptor_is_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        MULTI.scorer = "you"  # type: ignore[misc]


@pytest.mark.parametrize("descriptor", [SINGLE, MULTI], ids=["single", "multi"])
def test_a_descriptor_round_trips_through_json_with_a_type_adapter(descriptor: LabeledDataDescriptor) -> None:
    adapter = TypeAdapter(LabeledDataDescriptor)

    assert adapter.validate_json(adapter.dump_json(descriptor)) == descriptor


def test_json_naming_single_as_an_individual_is_refused() -> None:
    adapter = TypeAdapter(LabeledDataDescriptor)
    payload = adapter.dump_json(MULTI)
    renamed = payload.replace(b'"mouse2"', b'"single"')
    assert renamed != payload  # control: the payload was altered

    with pytest.raises(ValidationError, match="is reserved"):
        adapter.validate_json(renamed)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"scorer": "", "bodyparts": ("nose",), "individuals": ("a",)}, "scorer is empty"),
        ({"scorer": "me", "bodyparts": ("nose", "nose"), "individuals": ("a",)}, "bodyparts lists 'nose' 2 times"),
        ({"scorer": "me", "bodyparts": ("nose",), "individuals": ("a", "a")}, "individuals lists 'a' 2 times"),
        (
            {"scorer": "me", "bodyparts": ("nose",), "individuals": ("a",), "unique_bodyparts": ("led", "led")},
            "unique_bodyparts lists 'led' 2 times",
        ),
        (
            {"scorer": "me", "bodyparts": ("nose",), "individuals": ("a",), "unique_bodyparts": ("nose",)},
            "'nose' is both a bodypart and a unique bodypart",
        ),
        ({"scorer": "me", "bodyparts": ("nose",), "individuals": ()}, "individuals is empty"),
        ({"scorer": "me", "bodyparts": ("nose",), "individuals": ("a", "single")}, "is reserved"),
        (
            {"scorer": "me", "bodyparts": ("nose", ""), "individuals": ("a",)},
            "bodyparts has an empty name at position 1",
        ),
        ({"scorer": "me", "bodyparts": ("nose",), "individuals": ("",)}, "individuals has an empty name at position 0"),
        (
            {"scorer": "me", "bodyparts": ("nose",), "individuals": ("a",), "unique_bodyparts": ("",)},
            "unique_bodyparts has an empty name at position 0",
        ),
        ({"scorer": "me", "bodyparts": (), "individuals": ("a",)}, "both empty"),
    ],
    ids=[
        "empty_scorer",
        "repeated_bodypart",
        "repeated_individual",
        "repeated_unique_bodypart",
        "bodypart_also_unique",
        "no_individuals",
        "single_as_individual",
        "empty_bodypart",
        "empty_individual",
        "empty_unique_bodypart",
        "no_keypoints",
    ],
)
def test_a_description_no_labels_file_can_hold_is_refused(fields: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        LabeledDataDescriptor(**fields, data_fields=HUMAN)


def test_labels_of_unique_bodyparts_only_have_no_bodyparts_per_individual() -> None:
    descriptor = LabeledDataDescriptor(
        scorer="me", bodyparts=(), individuals=("a",), unique_bodyparts=("led",), data_fields=HUMAN
    )

    assert descriptor.n_bodyparts == 0
    assert [k.bodypart for k in descriptor.keypoints()] == ["led"]


def test_a_single_animal_config_describes_its_one_individual() -> None:
    config = ProjectConfig(scorer="me", multianimalproject=False, bodyparts=["nose", "tail"], individuals=["mouse"])

    assert LabeledDataDescriptor.from_config(config) == replace(SINGLE, scorer="me")


def test_a_multi_animal_config_describes_its_individuals_and_unique_bodyparts() -> None:
    config = ProjectConfig(
        scorer="me",
        multianimalproject=True,
        multianimalbodyparts=["nose", "tail"],
        individuals=["mouse1", "mouse2"],
        uniquebodyparts=["led"],
    )

    assert LabeledDataDescriptor.from_config(config) == MULTI


@pytest.mark.xfail(
    raises=AssertionError,
    reason="ProjectConfig's default individual is 'individual_1'; a three-level header reads as DEFAULT_INDIVIDUAL. "
    "Owed with the config's single default individual.",
)
def test_a_single_animal_config_and_labels_share_the_same_default_individual() -> None:
    config = ProjectConfig(scorer="me", multianimalproject=False, bodyparts=["nose", "tail"])
    header = classify_labeled_data_header(
        WideHeader.THREE_LEVELS.level_names,
        [("me", "nose", "x"), ("me", "nose", "y"), ("me", "tail", "x"), ("me", "tail", "y")],
    )
    assert descriptor_of(header).bodyparts == LabeledDataDescriptor.from_config(config).bodyparts  # control

    assert descriptor_of(header) == LabeledDataDescriptor.from_config(config)


@pytest.mark.parametrize(
    ("individuals", "message"),
    [([], "The project lists no individuals"), (["a", "b"], r"lists 2 individuals \['a', 'b'\]; it has one")],
    ids=["none", "several"],
)
def test_a_single_animal_config_without_exactly_one_individual_is_refused(individuals: list[str], message: str) -> None:
    config = ProjectConfig(scorer="me", multianimalproject=False, bodyparts=["nose"], individuals=individuals)

    with pytest.raises(ValueError, match=message):
        LabeledDataDescriptor.from_config(config)
