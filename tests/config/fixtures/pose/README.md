# `pytorch_config.yaml` fixtures

Frozen: never regenerated. A config DeepLabCut wrote must keep reading, so a fixture is only ever added, never rewritten.

| Folder | Holds |
| --- | --- |
| `generated/` | `<project>-<model>.yaml`, as DeepLabCut `dev` at `d2bbe028` (3.0.3) wrote them with `PoseConfig.build(..., save=False)` then `to_yaml`, from DeepLabCut's `tests/pose_estimation_pytorch/config/fixtures/` projects at that commit, with `project_path: project` and `pose_config_path: pytorch_config.yaml`. `multi_no_unique` is the multi-animal project with `uniquebodyparts: []`, since DeepLabCut refuses top-down models otherwise |
| `legacy/` | Configs as older releases wrote them, each derived by hand from a generated one; see below |

`generated/` holds at least one config for each distinct set of typed fields DeepLabCut writes across the models it offers, ignoring `model.backbone`, `model.heads` and `detector.model`, which are untyped; the others are the sources of `legacy/` and of the top-down crop test. Its paths contain no separator, so the fixtures are byte-identical on every OS.

| File in `legacy/` | Source | Changed |
| --- | --- | --- |
| `dlcrnet_ms5_alias.yaml` | `multi-dlcrnet_stride16_ms5.yaml` | `net_type: dlcrnet_ms5`, the legacy name |
| `top_down_prefix.yaml` | `single-top_down_resnet_50.yaml` | `net_type: top_down_resnet_50`, as written before the prefix moved to `method` |
| `top_down_crop_mismatch.yaml` | `single-rtmpose_s.yaml` | `data.{train,inference}.top_down_crop` 192x256 against a 256x256 head, as DeepLabCut 3.0.1 to 3.0.3 wrote some RTMPose configs (DeepLabCut issue 3592) |
| `weight_init_before_3.0.0rc5.yaml` | `single-resnet_50.yaml` | `train_settings.weight_init` without `snapshot_path`, as written before 3.0.0rc5 |
