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
"""Main pose configuration class for DeepLabCut pose estimation models."""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from typing_extensions import Self

from dlccore.config import DLCBaseConfig, DLCVersionedConfig
from dlccore.config.validation import Fraction, NonNegativeInt, UniqueStrList
from dlccore.config.versioning import register_migration
from dlccore.config.pose.data import DataConfig, DetectorDataConfig
from dlccore.config.pose.enums import DatasetType, MethodType, NetType
from dlccore.config.pose.inference import InferenceConfig
from dlccore.config.pose.logger import (
    CSVLoggerConfig,
    WandbLoggerConfig,
)
from dlccore.config.pose.metadata import PoseMetadata
from dlccore.config.pose.model import (
    DetectorModelConfig,
    ModelConfig,
)
from dlccore.config.pose.runner import RunnerConfig
from dlccore.config.pose.training import TrainSettingsConfig

logger = logging.getLogger(__name__)


class DetectorConfig(DLCBaseConfig):
    model: DetectorModelConfig
    device: str = "auto"
    data: DetectorDataConfig | None = None
    runner: RunnerConfig | None = None
    train_settings: TrainSettingsConfig | None = None
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    resume_training_from: str | None = None


class PoseConfig(DLCVersionedConfig):
    """Main configuration class for DeepLabCut pose estimation models.

    This is the top-level configuration that brings together all the different
    configuration domains (project, model, data, training, etc.).

    Attributes:
        net_type: Network architecture type (e.g., resnet_50, hrnet_w32, dlcrnet_stride16_ms5)
        method: Method type (bu=Bottom-Up, td=Top-Down, ctd=Conditional Top-Down)
        device: Device configuration (auto, cpu, cuda)
        project: Project configuration (skeleton, individuals, etc.)
        model: Model configuration (backbone, heads, etc.)
        detector: Detector configuration (for top-down models)
        data: Data configuration (loaders, transforms, etc.)
        training: Training configuration (runner, optimizer, etc.)
        inference: Inference configuration (multithreading, compilation, etc.)
        logger: Logger configuration (e.g., WandB or CSV logger)
        with_center_keypoints: Whether to include center keypoints (for DEKR models)
    """

    model: ModelConfig = Field(default_factory=ModelConfig)
    net_type: NetType = NetType.RESNET_50
    method: MethodType = MethodType.BOTTOM_UP
    device: str = "auto"
    metadata: PoseMetadata
    data: DataConfig
    runner: RunnerConfig
    train_settings: TrainSettingsConfig
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    logger: CSVLoggerConfig | WandbLoggerConfig | None = Field(default=None, discriminator="type")
    with_center_keypoints: bool = False
    detector: DetectorConfig | None = None
    resume_training_from: str | None = None

    @field_validator("net_type", mode="before")
    @classmethod
    def _coerce_net_type(cls, v: object) -> NetType:
        if isinstance(v, NetType):
            return v
        net_type, _ = NetType.from_alias(str(v))
        return net_type

    @model_validator(mode="after")
    def _match_top_down_crop_to_heads(self) -> Self:
        """Sets the top-down crop to the input size of heads with a fixed input size.

        Repairs configs created with DeepLabCut 3.0.1 to 3.0.3 for some RTMPose models.
        See https://github.com/DeepLabCut/DeepLabCut/issues/3592
        """
        for head_name, head_cfg in self.model.heads.items():
            input_size = head_cfg.get("input_size")
            if input_size is None:
                continue

            input_size = tuple(input_size)
            for stage in ("train", "inference"):
                transforms = getattr(self.data, stage)
                crop = transforms.top_down_crop if transforms is not None else None
                if not crop:
                    continue

                crop_size = (crop.get("width"), crop.get("height"))
                if crop_size != input_size:
                    logger.warning(
                        f"`data.{stage}.top_down_crop` is {crop_size[0]}x{crop_size[1]}, but the "
                        f"'{head_name}' head expects {input_size[0]}x{input_size[1]} inputs; using "
                        f"{input_size[0]}x{input_size[1]} in the loaded config only. To fix the "
                        f"saved config, set `data.{stage}.top_down_crop` to width: {input_size[0]} "
                        f"and height: {input_size[1]} in this shuffle's `pytorch_config.yaml`."
                    )
                    crop.update(width=input_size[0], height=input_size[1])
        return self


class TestConfig(DLCBaseConfig):
    """Configuration class for DeepLabCut test/inference settings.

    This configuration is used for downstream tracking and evaluation, containing
    the essential metadata about joints and network architecture.

    Attributes:
        dataset: Path to the project/dataset.
        dataset_type: Type of dataset (required for downstream tracking).
        num_joints: Total number of joints (bodyparts + unique bodyparts).
        all_joints: List of joint indices, each as a single-element list.
        all_joints_names: List of joint names.
        net_type: Network architecture type.
        global_scale: Global scale factor for inference.
        scoremap_dir: Directory for score maps.
    """

    # TODO @deruyter92 2026-02-05: Is this additional configuration really needed?
    # We could aim for using the PoseConfig class or InferenceConfig class instead.
    dataset: Path = Path()
    num_joints: NonNegativeInt = 0
    all_joints: list[list[NonNegativeInt]] = Field(default_factory=list)
    all_joints_names: UniqueStrList = Field(default_factory=list)
    net_type: NetType = NetType.RESNET_50
    dataset_type: DatasetType = DatasetType.MULTIANIMAL_IMGAUG
    global_scale: Fraction = 1.0
    scoremap_dir: Path = Path()

    @classmethod
    def build(
        cls,
        pose_config: PoseConfig | dict | Path | str,
        *,
        dataset_type: DatasetType = DatasetType.MULTIANIMAL_IMGAUG,
        scoremap_dir: Path | str = "test",
        test_config_path: Path | str | None = None,
        global_scale: Fraction = 1.0,
        save: bool = False,
    ) -> Self:

        # Needs a validated PoseConfig
        cfg = PoseConfig.from_any(pose_config)
        metadata = cfg.metadata

        # Build the test config
        test_config = cls(
            dataset=cfg.metadata.project_path,
            dataset_type=dataset_type,  # required for downstream tracking
            num_joints=metadata.num_bodyparts + metadata.num_unique_bodyparts,
            all_joints=[[i] for i in range(metadata.num_bodyparts + metadata.num_unique_bodyparts)],
            all_joints_names=metadata.bodyparts + metadata.unique_bodyparts,
            net_type=cfg.net_type,
            global_scale=global_scale,
            scoremap_dir=scoremap_dir,
        )

        # Save if needed
        if save:
            if test_config_path is None:
                raise ValueError("test_config_path is required to save the test config.")
            test_config.to_yaml(test_config_path, overwrite=True)

        return test_config


@register_migration(0, 1, config_type="PoseConfig")
def migrate_pose_v0_to_v1(config: dict) -> dict:
    """Migrate PoseConfig from v0 to v1."""
    # Migration logic goes here, when migrating to v1.
    return config


@register_migration(1, 0, config_type="PoseConfig")
def migrate_pose_v1_to_v0(config: dict) -> dict:
    """Migrate PoseConfig from v1 back to v0."""
    # Migration logic goes here, when migrating to v1.
    return config
