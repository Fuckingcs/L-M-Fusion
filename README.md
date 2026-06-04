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
| `tools/data/align_frames.py` | Build LiDAR/radar frame alignment manifests. |
| `tools/data/export_samples.py` | Export frame-level LiDAR and radar samples from raw trajectories. |
| `tools/data/build_mmwave.py` | Convert radar chirps into pseudo mmWave point clouds. |
| `tools/data/fuse_points.py` | Concatenate LiDAR and mmWave points in the shared radar frame. |
| `tools/data/prepare_fusion.py` | Batch-generate strict fused samples. |
| `tools/data/generate_boxes.py` | Generate pseudo 3D boxes from 2D pano annotations and LiDAR points. |
| `tools/data/batch_generate_boxes.py` | Batch-generate pseudo 3D boxes over trajectories. |
| `tools/data/build_infos.py` | Build MMDetection3D info files. |
| `tools/data/summarize_boxes.py` | Summarize pseudo-box statistics. |
| `tools/evaluation/run_inference.py` | Run small-batch inference and export prediction JSON. |
| `tools/evaluation/evaluate.py` | Inspect validation infos and available baseline checkpoints. |
| `tools/visualization/visualize_boxes_bev.py` | Visualize pseudo boxes in BEV. |
| `tools/visualization/visualize_boxes_3d.py` | Render pseudo boxes as 3D point-cloud figures. |
| `tools/visualization/visualize_predictions.py` | Visualize predictions against pseudo ground truth. |
| `tools/training/train_baseline.sh` | Train `fusion`, `lidar-only`, or `radar-only` baselines. |

## MMDetection3D Integration

Project-specific detection configs live outside the vendored framework:

| Config | Baseline |
| --- | --- |
| `configs/panoradar/base.py` | Shared PointPillars base config. |
| `configs/panoradar/fusion.py` | LiDAR + mmWave concat fusion. |
| `configs/panoradar/lidar_only.py` | LiDAR-only input via `sensor_id=0`. |
| `configs/panoradar/radar_only.py` | mmWave-only input via `sensor_id=1`. |

The custom dataset and transforms are registered inside:

- `third_party/mmdetection3d/mmdet3d/datasets/panoradar_dataset.py`
- `third_party/mmdetection3d/mmdet3d/datasets/transforms/loading.py`

## Training

```bash
source /home/hu-jing-chen-xi/anaconda3/etc/profile.d/conda.sh
conda activate panoradar-fusion

bash tools/training/train_baseline.sh fusion
bash tools/training/train_baseline.sh lidar-only
bash tools/training/train_baseline.sh radar-only
```

Equivalent direct MMDetection3D command:

```bash
export PYTHONPATH="$PWD/third_party/mmdetection3d:$PYTHONPATH"
python third_party/mmdetection3d/tools/train.py \
  configs/panoradar/fusion.py \
  --work-dir artifacts/work_dirs/pointpillars_panoradar_fusion
```

## Notes

- Dataset files, generated artifacts, logs, and checkpoints are intentionally ignored by Git.
- Keep new experiment configs under `configs/panoradar/`.
- Keep reusable data-generation and analysis entry points under `tools/` by task type.
