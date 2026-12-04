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
"""Typed CTD conditions config: the schema half of DeepLabCut's ``test_ctd_conditions.py``.

Resolving conditions against a shuffle, and evaluation loading, need DeepLabCut and stay there.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dlccore.config.pose.ctd_conditions import (
    ConditionsConfig,
    ConditionsFileConfig,
    ConditionsModelConfig,
    ConditionsShuffleConfig,
)
from dlccore.config.pose.inference import InferenceConfig


def _ctd_model_conditions_config() -> ConditionsModelConfig:
    return ConditionsModelConfig(
        config_path=Path("/bu/pytorch_config.yaml"),
        snapshot_path=Path("/bu/snapshot-best.pt"),
        scorer="DLC_resnet50",
    )


# --- ConditionsConfig.build ---------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected_type, check",
    [
        pytest.param(None, type(None), lambda c: c is None, id="none"),
        pytest.param(
            "/path/to/preds.h5",
            ConditionsFileConfig,
            lambda c: c.filepath == Path("/path/to/preds.h5"),
            id="path-str",
        ),
        pytest.param(
            Path("/path/to/preds.json"),
            ConditionsFileConfig,
            lambda c: c.filepath == Path("/path/to/preds.json"),
            id="path-obj",
        ),
        pytest.param(
            {"filepath": "/preds.h5"},
            ConditionsFileConfig,
            lambda c: c.filepath == Path("/preds.h5"),
            id="filepath-dict",
        ),
        pytest.param(
            {"shuffle": 3},
            ConditionsShuffleConfig,
            lambda c: c.shuffle == 3,
            id="shuffle-dict",
        ),
        pytest.param(
            {"shuffle": 1, "snapshot_index": -1},
            ConditionsShuffleConfig,
            lambda c: c.shuffle == 1 and c.snapshot_index == -1,
            id="shuffle-snapshot-index",
        ),
        pytest.param(
            {
                "config_path": "/bu/pytorch_config.yaml",
                "snapshot_path": "/bu/snapshot.pt",
            },
            ConditionsModelConfig,
            lambda c: c.config_path == Path("/bu/pytorch_config.yaml"),
            id="model-dict",
        ),
        pytest.param(
            {"source": "shuffle", "shuffle": 9},
            ConditionsShuffleConfig,
            lambda c: c.shuffle == 9,
            id="explicit-source-shuffle",
        ),
    ],
)
def test_conditions_config_build(raw, expected_type, check):
    built = ConditionsConfig.build(raw)
    assert isinstance(built, expected_type)
    assert check(built)


def test_conditions_config_build_passthrough():
    ctd_conditions = _ctd_model_conditions_config()
    assert ConditionsConfig.build(ctd_conditions) is ctd_conditions


def test_conditions_config_build_rejects_ambiguous_dict():
    with pytest.raises(ValueError, match="Cannot determine conditions source"):
        ConditionsConfig.build({"unexpected": 1})


def test_conditions_config_build_rejects_unsupported_type():
    with pytest.raises(TypeError, match="Cannot build"):
        ConditionsConfig.build(42)  # type: ignore[arg-type]


# --- InferenceConfig ----------------------------------------------------------


def test_inference_config_accepts_path_string():
    """Regression: bare path strings must validate (PoseConfig / YAML file form)."""
    cfg = InferenceConfig(conditions="/path/to/bu_predictions.h5")
    assert isinstance(cfg.conditions, ConditionsFileConfig)
    assert cfg.conditions.filepath == Path("/path/to/bu_predictions.h5")
