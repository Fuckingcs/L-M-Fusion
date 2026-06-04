# L-M-Fusion

LiDAR + mmWave point-level fusion experiments on the PanoRadar dataset.

The current mainline uses the `strict + v5` generated assets:

- aligned samples: `artifacts/aligned_samples_strict/`
- pseudo 3D boxes: `artifacts/pseudo_boxes_strict_v5/`
- MMDetection3D infos: `artifacts/mmdet3d_infos_pseudo_strict_v5/`

## Repository Layout

| Path | Purpose |
| --- | --- |
| `configs/panoradar/` | Project experiment configs for PanoRadar baselines. |
| `tools/data/` | Data alignment, mmWave point construction, point fusion, pseudo box generation, and info-file builders. |
| `tools/training/` | Training entry scripts for the main baselines. |
| `tools/evaluation/` | Inference and evaluation helpers. |
| `tools/visualization/` | BEV and 3D visualization utilities for pseudo boxes and predictions. |
| `third_party/mmdetection3d/` | Vendored MMDetection3D code used as the detection framework. |
| `data/raw/` | Local PanoRadar raw data. Ignored by Git. |
| `data/processed/` | Local processed PanoRadar annotations and sensor arrays. Ignored by Git. |
| `artifacts/` | Generated samples, pseudo labels, infos, checkpoints, logs, and visualizations. Ignored by Git. |

## Main Tools

| Tool | Purpose |
| --- | --- |
| `tools/data/panoradar_align_frames.py` | Build LiDAR/radar frame alignment manifests. |
| `tools/data/panoradar_export_aligned_samples.py` | Export frame-level LiDAR and radar samples from raw trajectories. |
| `tools/data/panoradar_build_mmwave_points.py` | Convert radar chirps into pseudo mmWave point clouds. |
| `tools/data/panoradar_concat_points.py` | Concatenate LiDAR and mmWave points in the shared radar frame. |
| `tools/data/panoradar_batch_prepare_concat.py` | Batch-generate strict fused samples. |
| `tools/data/panoradar_generate_pseudo_3dbox.py` | Generate pseudo 3D boxes from 2D pano annotations and LiDAR points. |
| `tools/data/panoradar_batch_generate_pseudo_3dbox.py` | Batch-generate pseudo 3D boxes over trajectories. |
| `tools/data/panoradar_build_mmdet3d_infos.py` | Build MMDetection3D info files. |
| `tools/data/panoradar_summarize_pseudo_boxes.py` | Summarize pseudo-box statistics. |
| `tools/evaluation/panoradar_run_inference.py` | Run small-batch inference and export prediction JSON. |
| `tools/evaluation/evaluate_model.py` | Inspect validation infos and available baseline checkpoints. |
| `tools/visualization/panoradar_visualize_pseudo_3dbox.py` | Visualize pseudo boxes in BEV. |
| `tools/visualization/panoradar_visualize_pseudo_3dbox_3d.py` | Render pseudo boxes as 3D point-cloud figures. |
| `tools/visualization/panoradar_visualize_inference.py` | Visualize predictions against pseudo ground truth. |
| `tools/training/train_panoradar_baseline.sh` | Train `fusion`, `lidar-only`, or `radar-only` baselines. |

## MMDetection3D Integration

Project-specific detection configs live outside the vendored framework:

| Config | Baseline |
| --- | --- |
| `configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-base.py` | Shared PointPillars base config. |
| `configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py` | LiDAR + mmWave concat fusion. |
| `configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-lidar-only.py` | LiDAR-only input via `sensor_id=0`. |
| `configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py` | mmWave-only input via `sensor_id=1`. |

The custom dataset and transforms are registered inside:

- `third_party/mmdetection3d/mmdet3d/datasets/panoradar_dataset.py`
- `third_party/mmdetection3d/mmdet3d/datasets/transforms/loading.py`

## Training

```bash
source /home/hu-jing-chen-xi/anaconda3/etc/profile.d/conda.sh
conda activate panoradar-fusion

bash tools/training/train_panoradar_baseline.sh fusion
bash tools/training/train_panoradar_baseline.sh lidar-only
bash tools/training/train_panoradar_baseline.sh radar-only
```

Equivalent direct MMDetection3D command:

```bash
export PYTHONPATH="$PWD/third_party/mmdetection3d:$PYTHONPATH"
python third_party/mmdetection3d/tools/train.py \
  configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py \
  --work-dir artifacts/work_dirs/pointpillars_panoradar_fusion
```

## Notes

- Dataset files, generated artifacts, logs, and checkpoints are intentionally ignored by Git.
- Keep new experiment configs under `configs/panoradar/`.
- Keep reusable data-generation and analysis entry points under `tools/` by task type.
