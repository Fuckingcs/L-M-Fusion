#!/usr/bin/env python3
"""Visualize pseudo 3D boxes on fused LiDAR + mmWave points in BEV."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def box_corners_bev(box_3d: list[float]) -> np.ndarray:
    x, y, _z, dx, dy, _dz, yaw = box_3d
    local = np.array(
        [
            [dx / 2, dy / 2],
            [dx / 2, -dy / 2],
            [-dx / 2, -dy / 2],
            [-dx / 2, dy / 2],
            [dx / 2, dy / 2],
        ],
        dtype=np.float32,
    )
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return local @ rot.T + np.array([x, y], dtype=np.float32)


def draw_box(ax, box_3d: list[float], color: str, label: str | None = None) -> None:
    corners = box_corners_bev(box_3d)
    ax.plot(corners[:, 0], corners[:, 1], color=color, linewidth=1.8)
    ax.plot([box_3d[0]], [box_3d[1]], marker="o", color=color, markersize=3)
    head = np.array([math.cos(box_3d[6]), math.sin(box_3d[6])], dtype=np.float32)
    tail = np.array([box_3d[0], box_3d[1]], dtype=np.float32)
    tip = tail + 0.5 * head
    ax.plot([tail[0], tip[0]], [tail[1], tip[1]], color=color, linewidth=1.5)
    if label:
        ax.text(box_3d[0], box_3d[1], label, color=color, fontsize=7)


def render_frame(sample_frame_dir: Path, pseudo_box_path: Path, out_path: Path, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    lidar = np.load(sample_frame_dir / "lidar_points_radar_frame.npy")
    mmwave = np.load(sample_frame_dir / "mmwave_points_concat.npy")
    pseudo = json.loads(pseudo_box_path.read_text())

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    if len(lidar):
        ax.scatter(lidar[:, 0], lidar[:, 1], s=0.5, c="#6b7280", alpha=0.35, label="LiDAR")
    if len(mmwave):
        ax.scatter(mmwave[:, 0], mmwave[:, 1], s=12, c="#d97706", alpha=0.9, label="mmWave")

    colors = {"person": "#2563eb", "non-person": "#dc2626"}
    for idx, inst in enumerate(pseudo.get("instances", [])):
        label = inst.get("bbox_label_name", "obj")
        quality = inst.get("quality_score", 0.0)
        draw_box(ax, inst["bbox_3d"], colors.get(label, "#059669"), f"{label}:{quality:.2f}")
        if "source_bbox_xyxy" in inst:
            cx, cy, cz = inst["cluster_center_xyz"]
            ax.text(cx, cy - 0.25 - 0.1 * idx, f"pts={inst['num_lidar_points']}", color=colors.get(label, "#059669"), fontsize=6)

    ax.set_title(pseudo.get("sample_idx", sample_frame_dir.name))
    ax.set_xlabel("x (forward, m)")
    ax.set_ylabel("y (left, m)")
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, linewidth=0.4, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-dir",
        type=Path,
        required=True,
        help="Strict aligned sample trajectory dir.",
    )
    parser.add_argument(
        "--pseudo-box-dir",
        type=Path,
        required=True,
        help="Pseudo box trajectory dir with frame_XXXXX.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts" / "pseudo_box_vis",
    )
    parser.add_argument("--frame-ids", type=int, nargs="+")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--xlim", type=float, nargs=2, default=[-8.0, 8.0])
    parser.add_argument("--ylim", type=float, nargs=2, default=[-8.0, 2.0])
    args = parser.parse_args()

    frame_dirs = sorted([p for p in args.sample_dir.glob("frame_*") if p.is_dir()])
    if args.frame_ids is not None:
        wanted = {f"frame_{frame_id:05d}" for frame_id in args.frame_ids}
        frame_dirs = [p for p in frame_dirs if p.name in wanted]
    if args.max_frames is not None:
        frame_dirs = frame_dirs[: args.max_frames]
    if not frame_dirs:
        raise SystemExit("No frames selected.")

    traj_out_dir = args.output_dir / args.sample_dir.name
    count = 0
    for frame_dir in frame_dirs:
        pseudo_box_path = args.pseudo_box_dir / f"{frame_dir.name}.json"
        if not pseudo_box_path.exists():
            continue
        out_path = traj_out_dir / f"{frame_dir.name}.png"
        render_frame(
            sample_frame_dir=frame_dir,
            pseudo_box_path=pseudo_box_path,
            out_path=out_path,
            xlim=(args.xlim[0], args.xlim[1]),
            ylim=(args.ylim[0], args.ylim[1]),
        )
        count += 1

    print(f"Rendered {count} frames -> {traj_out_dir}")


if __name__ == "__main__":
    main()
