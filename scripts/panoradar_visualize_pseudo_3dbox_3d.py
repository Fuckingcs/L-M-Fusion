#!/usr/bin/env python3
"""Render pseudo 3D boxes as a perspective 3D point-cloud figure."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def cuboid_edges(box_3d: list[float]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    x, y, z, dx, dy, dz, yaw = box_3d
    local = np.array(
        [
            [dx / 2, dy / 2, dz / 2],
            [dx / 2, -dy / 2, dz / 2],
            [-dx / 2, -dy / 2, dz / 2],
            [-dx / 2, dy / 2, dz / 2],
            [dx / 2, dy / 2, -dz / 2],
            [dx / 2, -dy / 2, -dz / 2],
            [-dx / 2, -dy / 2, -dz / 2],
            [-dx / 2, dy / 2, -dz / 2],
        ],
        dtype=np.float32,
    )
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    corners = local @ rot.T + np.array([x, y, z], dtype=np.float32)
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    return corners, edges


def set_axes_equal(ax) -> None:
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()], dtype=np.float32)
    centers = limits.mean(axis=1)
    radius = 0.5 * np.max(limits[:, 1] - limits[:, 0])
    ax.set_xlim3d(centers[0] - radius, centers[0] + radius)
    ax.set_ylim3d(centers[1] - radius, centers[1] + radius)
    ax.set_zlim3d(centers[2] - radius, centers[2] + radius)


def load_points(sample_frame_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    fused_path = sample_frame_dir / "fused_points_concat.npy"
    if fused_path.exists():
        fused = np.load(fused_path)
        if fused.ndim == 2 and fused.shape[1] >= 5:
            lidar = fused[fused[:, 4] == 0][:, :3]
            mmwave = fused[fused[:, 4] == 1][:, :3]
            return lidar.astype(np.float32), mmwave.astype(np.float32)

    lidar_path = sample_frame_dir / "lidar_points_radar_frame.npy"
    lidar = np.load(lidar_path).reshape(-1, 3).astype(np.float32)
    mmwave_path = sample_frame_dir / "mmwave_points_concat.npy"
    mmwave = np.load(mmwave_path)[:, :3].astype(np.float32) if mmwave_path.exists() else np.empty((0, 3), dtype=np.float32)
    return lidar, mmwave


def downsample(points: np.ndarray, max_points: int, seed: int) -> np.ndarray:
    if len(points) <= max_points:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), size=max_points, replace=False)]


def render_frame(
    sample_frame_dir: Path,
    pseudo_box_path: Path,
    out_path: Path,
    max_lidar_points: int,
    max_mmwave_points: int,
) -> None:
    lidar, mmwave = load_points(sample_frame_dir)
    pseudo = json.loads(pseudo_box_path.read_text())

    finite_lidar = np.isfinite(lidar).all(axis=1)
    lidar = lidar[finite_lidar]
    lidar = lidar[np.linalg.norm(lidar[:, :2], axis=1) <= 18.0]
    mmwave = mmwave[np.isfinite(mmwave).all(axis=1)]
    mmwave = mmwave[np.linalg.norm(mmwave[:, :2], axis=1) <= 18.0]

    lidar_plot = downsample(lidar, max_lidar_points, seed=7)
    mmwave_plot = downsample(mmwave, max_mmwave_points, seed=11)

    fig = plt.figure(figsize=(12, 9), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#f8fafc")
    fig.patch.set_facecolor("white")

    if len(lidar_plot):
        ax.scatter(
            lidar_plot[:, 0],
            lidar_plot[:, 1],
            lidar_plot[:, 2],
            s=0.45,
            c="#64748b",
            alpha=0.16,
            depthshade=False,
            label="LiDAR",
        )
    if len(mmwave_plot):
        ax.scatter(
            mmwave_plot[:, 0],
            mmwave_plot[:, 1],
            mmwave_plot[:, 2],
            s=18,
            c="#f59e0b",
            alpha=0.9,
            depthshade=False,
            label="mmWave pseudo points",
        )

    colors = {"person": "#2563eb", "non-person": "#dc2626"}
    for index, inst in enumerate(pseudo.get("instances", []), start=1):
        color = colors.get(inst.get("bbox_label_name", "obj"), "#059669")
        corners, edges = cuboid_edges(inst["bbox_3d"])
        for start, end in edges:
            ax.plot(
                [corners[start, 0], corners[end, 0]],
                [corners[start, 1], corners[end, 1]],
                [corners[start, 2], corners[end, 2]],
                color=color,
                linewidth=2.0,
            )
        center = np.array(inst["bbox_3d"][:3], dtype=np.float32)
        yaw = float(inst["bbox_3d"][6])
        head = center + np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float32) * 0.55
        ax.plot([center[0], head[0]], [center[1], head[1]], [center[2], head[2]], color=color, linewidth=2.4)
        label = inst.get("bbox_label_name", "obj")
        ax.text(
            center[0],
            center[1],
            center[2] + inst["bbox_3d"][5] / 2 + 0.15,
            f"{index} {label}",
            color=color,
            fontsize=7,
        )

    sample_idx = pseudo.get("sample_idx", sample_frame_dir.name)
    ax.set_title(f"Pseudo 3D Boxes v5 - {sample_idx}", fontsize=13, pad=18)
    ax.set_xlabel("x forward (m)")
    ax.set_ylabel("y left (m)")
    ax.set_zlabel("z up (m)")
    ax.view_init(elev=24, azim=-58)
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper left", fontsize=8)
    set_axes_equal(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-frame-dir", type=Path, required=True)
    parser.add_argument("--pseudo-box-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-lidar-points", type=int, default=55000)
    parser.add_argument("--max-mmwave-points", type=int, default=4000)
    args = parser.parse_args()

    render_frame(
        sample_frame_dir=args.sample_frame_dir,
        pseudo_box_path=args.pseudo_box_path,
        out_path=args.out,
        max_lidar_points=args.max_lidar_points,
        max_mmwave_points=args.max_mmwave_points,
    )
    print(f"Rendered 3D pseudo boxes -> {args.out}")


if __name__ == "__main__":
    main()
