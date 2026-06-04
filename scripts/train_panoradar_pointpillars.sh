#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/hu-jing-chen-xi/L-M-Fusion"
MMDET3D_ROOT="$ROOT/mmdetection3d"
CONFIG="$MMDET3D_ROOT/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py"
WORK_DIR="${1:-$ROOT/artifacts/work_dirs/pointpillars_panoradar_v1}"

source /home/hu-jing-chen-xi/anaconda3/etc/profile.d/conda.sh
conda activate panoradar-fusion
export PYTHONPATH="$MMDET3D_ROOT:${PYTHONPATH:-}"

mkdir -p "$WORK_DIR"
cd "$MMDET3D_ROOT"

python tools/train.py "$CONFIG" --work-dir "$WORK_DIR"
