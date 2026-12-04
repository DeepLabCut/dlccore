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
"""The schema of DeepLabCut's PyTorch ``pytorch_config.yaml``.

Reading, validating, migrating and writing only. Building a config from DeepLabCut's
architecture templates, the model zoo, and checking that augmentations can be built
(``DataConfig`` transforms) need DeepLabCut and stay there.
"""

from dlccore.config.pose.ctd_conditions import (
    ConditionsConfig,
    ConditionsFileConfig,
    ConditionsModelConfig,
    ConditionsShuffleConfig,
)
from dlccore.config.pose.data import (
    COCOLoaderConfig,
    DataConfig,
    DataLoaderType,
    DataTransformationConfig,
    DetectorDataConfig,
    DLCLoaderConfig,
    GenSamplingConfig,
)
from dlccore.config.pose.enums import (
    DatasetType,
    DetectorType,
    MethodType,
    NetType,
)
from dlccore.config.pose.inference import (
    AutocastConfig,
    CompileConfig,
    EvaluationConfig,
    InferenceConfig,
    MultithreadingConfig,
)
from dlccore.config.pose.logger import (
    CSVLoggerConfig,
    LoggerConfig,
    LoggerType,
    WandbLoggerConfig,
)
from dlccore.config.pose.metadata import PoseMetadata
from dlccore.config.pose.model import (
    DetectorModelConfig,
    ModelConfig,
)
from dlccore.config.pose.paf_parameters import PAFParameters
from dlccore.config.pose.pose import (
    DetectorConfig,
    PoseConfig,
    TestConfig,
)
from dlccore.config.pose.runner import (
    OptimizerConfig,
    RunnerConfig,
    SchedulerConfig,
    SnapshotCheckpointConfig,
)
from dlccore.config.pose.training import TrainSettingsConfig
from dlccore.config.pose.weight_init import WeightInitialization

__all__ = [
    "AutocastConfig",
    "COCOLoaderConfig",
    "CSVLoggerConfig",
    "CompileConfig",
    "ConditionsConfig",
    "ConditionsFileConfig",
    "ConditionsModelConfig",
    "ConditionsShuffleConfig",
    "DLCLoaderConfig",
    "DataConfig",
    "DataLoaderType",
    "DataTransformationConfig",
    "DatasetType",
    "DetectorConfig",
    "DetectorDataConfig",
    "DetectorModelConfig",
    "DetectorType",
    "EvaluationConfig",
    "GenSamplingConfig",
    "InferenceConfig",
    "LoggerConfig",
    "LoggerType",
    "MethodType",
    "ModelConfig",
    "MultithreadingConfig",
    "NetType",
    "OptimizerConfig",
    "PAFParameters",
    "PoseConfig",
    "PoseMetadata",
    "RunnerConfig",
    "SchedulerConfig",
    "SnapshotCheckpointConfig",
    "TestConfig",
    "TrainSettingsConfig",
    "WandbLoggerConfig",
    "WeightInitialization",
]
