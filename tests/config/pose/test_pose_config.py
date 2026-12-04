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

"""``pytorch_config.yaml`` reads back exactly as DeepLabCut wrote it, without DeepLabCut."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dlccore.config import read_config_as_dict, versioning
from dlccore.config.pose import NetType, PoseConfig
from dlccore.config.pose import pose as pose_module
from dlccore.config.versioning import register_migration

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pose"
GENERATED = sorted((FIXTURES / "generated").glob("*.yaml"))
LEGACY = FIXTURES / "legacy"

LEGACY_READS_AS = {
    "dlcrnet_ms5_alias.yaml": "multi-dlcrnet_stride16_ms5.yaml",
    "top_down_prefix.yaml": "single-top_down_resnet_50.yaml",
    "top_down_crop_mismatch.yaml": "single-rtmpose_s.yaml",
}


def _ids(paths: list[Path]) -> list[str]:
    return [path.stem for path in paths]


@pytest.mark.parametrize("path", GENERATED, ids=_ids(GENERATED))
def test_a_config_is_written_back_byte_for_byte(path: Path, tmp_path: Path) -> None:
    written = tmp_path / path.name

    PoseConfig.from_yaml(path).to_yaml(written)

    assert written.read_bytes() == path.read_bytes()


@pytest.mark.parametrize("path", GENERATED, ids=_ids(GENERATED))
def test_a_stored_dict_reads_back_to_itself(path: Path) -> None:
    """The read DeepLabCut-live makes: the dict an exported model stores, not the YAML."""
    stored = PoseConfig.from_yaml(path).to_dict(normalize=True)

    assert PoseConfig.from_dict(stored).to_dict(normalize=True) == stored


@pytest.mark.parametrize(
    "name", ["single-top_down_resnet_50.yaml", "multi_no_unique-ctd_prenet_rtmpose_s.yaml", "multi-dekr_w32.yaml"]
)
def test_an_exported_config_reads(name: str) -> None:
    """DeepLabCut's export wipes these paths (``export.wipe_paths_from_model_config``) before storing the dict."""
    exported = read_config_as_dict(FIXTURES / "generated" / name)
    exported["metadata"]["project_path"] = None
    exported["metadata"]["pose_config_path"] = None
    exported["train_settings"]["weight_init"] = None
    exported["resume_training_from"] = None
    if exported.get("detector") is not None:
        exported["detector"]["resume_training_from"] = None

    config = PoseConfig.from_dict(exported)

    assert config.metadata.project_path is None
    assert config.to_dict(normalize=True)["metadata"]["bodyparts"] == exported["metadata"]["bodyparts"]


@pytest.mark.parametrize("legacy, current", LEGACY_READS_AS.items(), ids=list(LEGACY_READS_AS))
def test_a_legacy_config_reads_as_its_current_form(legacy: str, current: str) -> None:
    read = PoseConfig.from_yaml(LEGACY / legacy).to_dict(normalize=True)

    assert read == PoseConfig.from_yaml(FIXTURES / "generated" / current).to_dict(normalize=True)


def test_a_weight_init_from_before_3_0_0rc5_reads_without_a_snapshot() -> None:
    """Pins DeepLabCut's typed read: the legacy path that resolved a SuperAnimal snapshot is never taken."""
    weight_init = PoseConfig.from_yaml(LEGACY / "weight_init_before_3.0.0rc5.yaml").train_settings.weight_init

    assert weight_init.dataset == "superanimal_quadruped"
    assert weight_init.snapshot_path is None


@pytest.mark.parametrize(
    "alias, expected",
    [
        ("dlcrnet_ms5", (NetType.DLCRNET_STRIDE16_MS5, False)),
        ("top_down_resnet_50", (NetType.RESNET_50, True)),
        *[(net_type.value, (net_type, False)) for net_type in NetType],
    ],
)
def test_a_stored_net_type_resolves(alias: str, expected: tuple[NetType, bool]) -> None:
    assert NetType.from_alias(alias) == expected


def test_an_unknown_net_type_is_refused() -> None:
    with pytest.raises(ValueError, match="not_a_model"):
        NetType.from_alias("not_a_model")


def test_pose_config_registers_its_migrations() -> None:
    assert versioning._MIGRATIONS[("PoseConfig", 0, 1)] is pose_module.migrate_pose_v0_to_v1
    assert versioning._MIGRATIONS[("PoseConfig", 1, 0)] is pose_module.migrate_pose_v1_to_v0


def test_reading_a_dict_runs_pose_config_migrations(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = PoseConfig.from_yaml(GENERATED[0]).to_dict(normalize=True)
    stored["dropped_by_migration"] = True
    monkeypatch.setitem(versioning.CURRENT_CONFIG_VERSIONS, "PoseConfig", 1)
    monkeypatch.delitem(versioning._MIGRATIONS, ("PoseConfig", 0, 1))

    @register_migration(0, 1, config_type="PoseConfig")
    def drop(config: dict) -> dict:
        del config["dropped_by_migration"]
        return {**config, "config_version": 1}

    assert PoseConfig.from_dict(stored).config_version == 1


@pytest.mark.parametrize("stage", ["train", "inference"])
def test_pose_config_repairs_top_down_crop_not_matching_head(stage: str, caplog: pytest.LogCaptureFixture) -> None:
    """DeepLabCut's test of the same name: configs written by 3.0.1 to 3.0.3 for rtmpose_x (256 crop, 384 head)."""
    stored = read_config_as_dict(FIXTURES / "generated" / "single-rtmpose_x.yaml")
    stored["data"][stage]["top_down_crop"].update(width=256, height=256)

    repaired = PoseConfig.from_dict(stored)

    crop = getattr(repaired.data, stage).top_down_crop
    assert (crop["width"], crop["height"]) == (384, 384)
    assert f"data.{stage}.top_down_crop" in caplog.text
    assert "loaded config only" in caplog.text
    assert "pytorch_config.yaml" in caplog.text


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Owed upstream first: the crop repair reports only to the log; a core repair reports its changes as data",
)
def test_the_crop_repair_is_reported_as_data() -> None:
    config = PoseConfig.from_yaml(LEGACY / "top_down_crop_mismatch.yaml")

    assert any("data.train.top_down_crop" in note for note in config.change_notes)


def test_reading_needs_neither_deeplabcut_nor_its_training_stack() -> None:
    """In a fresh interpreter, since this suite may run beside DeepLabCut."""
    script = f"""
import json, sys
from pathlib import Path
from dlccore.config.pose import PoseConfig
for path in sorted(Path({str(FIXTURES)!r}).glob("*/*.yaml")):
    PoseConfig.from_yaml(path)
heavy = {{"deeplabcut", "torch", "albumentations", "cv2"}}
print(json.dumps(sorted(name for name in sys.modules if name.split(".")[0] in heavy)))
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert json.loads(result.stdout.splitlines()[-1]) == []
