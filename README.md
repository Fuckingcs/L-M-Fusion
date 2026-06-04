# L-M-Fusion

基于 PanoRadar 数据集的 LiDAR + mmWave 点云级融合实验目录。

当前默认保留并建议使用的是 `strict + v3` 主线产物：
- 严格版融合样本：`artifacts/aligned_samples_strict`
- 伪 3D 框：`artifacts/pseudo_boxes_strict_v3`
- MMDetection3D infos：`artifacts/mmdet3d_infos_pseudo_strict_v3`

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `data/raw/` | PanoRadar 原始数据，包含 LiDAR、radar、IMU 等原始采集内容。 |
| `data/processed/` | PanoRadar 官方处理后数据，包含 `obj_json`、`rf_npy`、`lidar_npy` 等。 |
| `scripts/` | 本项目的数据对齐、点云构建、伪框生成、可视化和 infos 构建脚本。 |
| `mmdetection3d/` | 本地 MMDetection3D 代码仓库，用于后续 3D 检测实验。 |
| `artifacts/alignment_manifests/` | LiDAR 与 radar 的帧级对齐清单。 |
| `artifacts/aligned_samples_strict/` | 严格版对齐与裁剪后的融合样本，是当前主训练输入。 |
| `artifacts/pseudo_boxes_strict_v3/` | 当前默认使用的 v3 伪 3D 框结果。 |
| `artifacts/pseudo_box_vis_review_v3/` | v3 伪框的抽样可视化检查图。 |
| `artifacts/mmdet3d_infos_pseudo_strict_v3/` | 基于 strict 样本和 v3 伪框生成的 MMDetection3D infos。 |

## 关键脚本

| 脚本 | 说明 |
| --- | --- |
| `scripts/panoradar_align_frames.py` | 根据时间戳和官方分段信息生成 LiDAR/radar 对齐 manifest。 |
| `scripts/panoradar_export_aligned_samples.py` | 从 raw 数据导出逐帧对齐样本。 |
| `scripts/panoradar_build_mmwave_points.py` | 从 radar chirps 构建 mmWave pseudo point cloud。 |
| `scripts/panoradar_concat_points.py` | 将 LiDAR 点和 mmWave 点统一坐标系后直接 concat 融合。 |
| `scripts/panoradar_batch_prepare_concat.py` | 批量生成 strict 融合样本。 |
| `scripts/panoradar_generate_pseudo_3dbox.py` | 根据 `obj_json + LiDAR` 生成伪 3D 框。当前默认使用 v3 参数。 |
| `scripts/panoradar_batch_generate_pseudo_3dbox.py` | 批量生成整套轨迹的伪 3D 框。 |
| `scripts/panoradar_visualize_pseudo_3dbox.py` | 将点云与伪 3D 框渲染成俯视图，便于人工检查。 |
| `scripts/panoradar_build_mmdet3d_infos.py` | 生成 MMDetection3D 所需的 `infos` 文件。 |
| `scripts/panoradar_summarize_pseudo_boxes.py` | 汇总伪框数量和轨迹级统计。 |
| `scripts/panoradar_run_inference.py` | 对训练好的 MMDetection3D 模型做小批量推理并导出 JSON 结果。 |
| `scripts/panoradar_visualize_inference.py` | 将预测框、伪真值框和融合点云叠加成俯视图。 |
| `scripts/train_panoradar_baseline.sh` | 按 baseline 名称启动 `fusion / lidar-only / radar-only` 训练。 |

## 当前推荐使用顺序

1. 从 `artifacts/aligned_samples_strict/` 读取融合点云样本。
2. 从 `artifacts/pseudo_boxes_strict_v3/` 读取伪 3D 框标注。
3. 从 `artifacts/mmdet3d_infos_pseudo_strict_v3/` 读取训练/验证 `infos`。
4. 如需人工复查框质量，优先查看 `artifacts/pseudo_box_vis_review_v3/`。

## 重要文件

| 文件 | 说明 |
| --- | --- |
| `artifacts/aligned_samples_strict/batch_prepare_summary.json` | strict 融合样本的批处理汇总。 |
| `artifacts/pseudo_boxes_strict_v3/batch_summary.json` | v3 伪框的全量统计。 |
| `artifacts/mmdet3d_infos_pseudo_strict_v3/panoradar_concat_infos_train.pkl` | 训练集 infos。 |
| `artifacts/mmdet3d_infos_pseudo_strict_v3/panoradar_concat_infos_val.pkl` | 验证集 infos。 |
| `artifacts/mmdet3d_infos_pseudo_strict_v3/panoradar_concat_infos_all.pkl` | 全量 infos。 |
| `artifacts/mmdet3d_infos_pseudo_strict_v3/panoradar_concat_infos_summary.json` | infos 汇总说明。 |

## MMDetection3D 起步

当前已经补好了最小可跑的 MMDetection3D 接入：

| 路径 | 说明 |
| --- | --- |
| `mmdetection3d/mmdet3d/datasets/panoradar_dataset.py` | PanoRadar 融合点云对应的自定义 dataset。 |
| `mmdetection3d/mmdet3d/datasets/transforms/loading.py` | 包含 `LoadNpyPointsFromFile` 和 `FilterPointsBySensorId`。 |
| `mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-base.py` | baseline 共用的 PointPillars 基础配置。 |
| `mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py` | LiDAR + mmWave concat 融合 baseline。 |
| `mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-lidar-only.py` | 仅保留 `sensor_id=0` 点的 LiDAR baseline。 |
| `mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py` | 仅保留 `sensor_id=1` 点的 mmWave baseline。 |
| `mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-3d.py` | 兼容保留的旧入口，等价于早期 fusion 训练配置。 |

## Baseline 方案

当前建议至少保留 3 条对照线：

| baseline | 输入 | 配置 |
| --- | --- | --- |
| `fusion` | `fused_points_concat.npy` 全部 5 维点 | `configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py` |
| `lidar-only` | 仅 `sensor_id=0` 的 LiDAR 点 | `configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-lidar-only.py` |
| `radar-only` | 仅 `sensor_id=1` 的 mmWave pseudo points | `configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py` |

说明：
- 三条 baseline 共用同一套 `strict + v3` infos 和伪框。
- `lidar-only` 与 `radar-only` 通过 `FilterPointsBySensorId` 从同一份 `fused_points_concat.npy` 中筛点，不需要复制数据文件。
- `radar-only` 已验证可以处理零点帧，当前不需要为了“能跑”先裁成非空子集。

建议从这里开始验证：

```bash
source /home/hu-jing-chen-xi/anaconda3/etc/profile.d/conda.sh
conda activate panoradar-fusion
export PYTHONPATH=/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d:$PYTHONPATH
cd /home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d
python tools/misc/print_config.py configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py
python tools/train.py configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py
```

也可以直接用 baseline 启动脚本：

```bash
bash /home/hu-jing-chen-xi/L-M-Fusion/scripts/train_panoradar_baseline.sh fusion
bash /home/hu-jing-chen-xi/L-M-Fusion/scripts/train_panoradar_baseline.sh lidar-only
bash /home/hu-jing-chen-xi/L-M-Fusion/scripts/train_panoradar_baseline.sh radar-only
```

## 备注

- 当前项目已经清理掉旧版调试和中间试验产物，只保留主线实验所需内容。
- 后续如果继续迭代伪框版本，建议沿用 `pseudo_boxes_strict_v4`、`mmdet3d_infos_pseudo_strict_v4` 这种命名方式，避免覆盖当前可用的 v3 结果。
