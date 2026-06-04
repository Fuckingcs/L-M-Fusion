#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MMDET3D_ROOT="$ROOT/third_party/mmdetection3d"
BASELINE="${1:-fusion}"

case "$BASELINE" in
  fusion)
    CONFIG="$ROOT/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py"
    ;;
  lidar-only)
    CONFIG="$ROOT/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-lidar-only.py"
    ;;
  radar-only)
    CONFIG="$ROOT/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py"
    ;;
  *)
    echo "Unknown baseline: $BASELINE" >&2
    echo "Use one of: fusion, lidar-only, radar-only" >&2
    exit 1
    ;;
esac

WORK_DIR="${2:-$ROOT/artifacts/work_dirs/pointpillars_panoradar_${BASELINE}}"

source /home/hu-jing-chen-xi/anaconda3/etc/profile.d/conda.sh
conda activate panoradar-fusion
export PYTHONPATH="$MMDET3D_ROOT:${PYTHONPATH:-}"

mkdir -p "$WORK_DIR"
cd "$MMDET3D_ROOT"

python tools/train.py "$CONFIG" --work-dir "$WORK_DIR"
