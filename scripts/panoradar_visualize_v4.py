#!/usr/bin/env python3
"""Visualize v4 pseudo 3D boxes on LiDAR points in BEV."""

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
        ax.text(box_3d[0], box_3d[1] + 0.3, label, color=color, fontsize=7, fontweight="bold")


def render_frame(
    sample_frame_dir: Path,
    pseudo_box_path: Path,
    obj_json_path: Path | None,
    out_path: Path,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    # Load and transform LiDAR to radar frame
    lidar_raw = np.load(sample_frame_dir / "lidar_points.npy")
    meta = json.loads((sample_frame_dir / "meta.json").read_text())
    transform = np.array(meta["transform_lidar_to_radar_xy"], dtype=np.float32)
    lidar = lidar_raw.reshape(-1, 3).astype(np.float32).copy()
    lidar[:, :2] = lidar[:, :2] @ transform

    # Filter to visible range
    radii = np.linalg.norm(lidar[:, :2], axis=1)
    vis_mask = (radii <= 15.0) & np.isfinite(lidar).all(axis=1)
    lidar = lidar[vis_mask]

    mmwave_path = sample_frame_dir / "mmwave_points_concat.npy"
    mmwave = np.load(mmwave_path) if mmwave_path.exists() else np.empty((0, 5))

    pseudo = json.loads(pseudo_box_path.read_text())

    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    if len(lidar):
        ax.scatter(lidar[:, 0], lidar[:, 1], s=0.3, c="#9ca3af", alpha=0.3, label="LiDAR")
    if len(mmwave):
        ax.scatter(mmwave[:, 0], mmwave[:, 1], s=15, c="#f59e0b", alpha=0.9, label="mmWave", zorder=5)

    colors = {"person": "#2563eb", "non-person": "#dc2626"}
    for inst in pseudo.get("instances", []):
        label = inst.get("bbox_label_name", "obj")
        quality = inst.get("quality_score", 0.0)
        pts = inst.get("num_lidar_points", 0)
        draw_box(ax, inst["bbox_3d"], colors.get(label, "#059669"), f"{label} q={quality:.2f} pts={pts}")

    # Draw original annotation boxes as dashed outlines (projected to BEV)
    if obj_json_path and obj_json_path.exists():
        obj_items = json.loads(obj_json_path.read_text())
        ax.text(
            0.02, 0.98, f"Annotations: {len(obj_items)}, Detections: {len(pseudo.get('instances', []))}",
            transform=ax.transAxes, fontsize=8, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    sample_idx = pseudo.get("sample_idx", sample_frame_dir.name)
    ax.set_title(f"v4 Pseudo 3D Boxes: {sample_idx}", fontsize=10)
    ax.set_xlabel("x (forward, m)")
    ax.set_ylabel("y (left, m)")
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, linewidth=0.3, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/hu-jing-chen-xi/L-M-Fusion/artifacts/aligned_samples_strict"))
    parser.add_argument("--pseudo-box-root", type=Path, default=Path("/home/hu-jing-chen-xi/L-M-Fusion/artifacts/pseudo_boxes_strict_v4"))
    parser.add_argument("--output-dir", type=Path, default=Path("/home/hu-jing-chen-xi/L-M-Fusion/artifacts/pseudo_box_vis_v4"))
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--xlim", type=float, nargs=2, default=[-12.0, 12.0])
    parser.add_argument("--ylim", type=float, nargs=2, default=[-8.0, 8.0])
    args = parser.parse_args()

    # Pick interesting frames: frames with most detections + previously-missed frames
    selected = []
    for traj_dir in sorted(args.pseudo_box_root.glob("towne_moving__*")):
        if not traj_dir.is_dir():
            continue
        scene_name, trajectory_name = traj_dir.name.split("__", 1)
        for frame_file in sorted(traj_dir.glob("frame_*.json")):
            data = json.loads(frame_file.read_text())
            n_boxes = len(data.get("instances", []))
            if n_boxes > 0:
                frame_id = int(frame_file.stem.split("_")[-1])
                selected.append((n_boxes, traj_dir.name, frame_id, data.get("sample_idx", "")))

    # Sort by number of detections, pick top N
    selected.sort(reverse=True)
    selected = selected[: args.max_frames]

    count = 0
    for n_boxes, traj_name, frame_id, sample_idx in selected:
        sample_dir = args.sample_root / traj_name / f"frame_{frame_id:05d}"
        pseudo_path = args.pseudo_box_root / traj_name / f"frame_{frame_id:05d}.json"
        scene_name = traj_name.split("__")[0]
        trajectory_name = traj_name.split("__", 1)[1]
        obj_json_path = Path(f"/home/hu-jing-chen-xi/L-M-Fusion/data/processed/{scene_name}/{trajectory_name}/obj_json/{frame_id:05d}.json")

        if not sample_dir.exists() or not pseudo_path.exists():
            continue

        out_path = args.output_dir / traj_name / f"frame_{frame_id:05d}.png"
        render_frame(
            sample_frame_dir=sample_dir,
            pseudo_box_path=pseudo_path,
            obj_json_path=obj_json_path,
            out_path=out_path,
            xlim=(args.xlim[0], args.xlim[1]),
            ylim=(args.ylim[0], args.ylim[1]),
        )
        count += 1

    print(f"Rendered {count} frames -> {args.output_dir}")


if __name__ == "__main__":
    main()
