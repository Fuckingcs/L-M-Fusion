#!/usr/bin/env python3
"""Visualize PanoRadar inference results on fused point clouds in BEV."""

from __future__ import annotations

import argparse
import json
import math
import pickle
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


def draw_box(
    ax,
    box_3d: list[float],
    color: str,
    linestyle: str = "-",
    linewidth: float = 1.8,
    label: str | None = None,
) -> None:
    corners = box_corners_bev(box_3d)
    ax.plot(
        corners[:, 0],
        corners[:, 1],
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
    )
    center = np.array([box_3d[0], box_3d[1]], dtype=np.float32)
    ax.plot([center[0]], [center[1]], marker="o", color=color, markersize=3)
    head = np.array([math.cos(box_3d[6]), math.sin(box_3d[6])], dtype=np.float32)
    tip = center + 0.5 * head
    ax.plot([center[0], tip[0]], [center[1], tip[1]], color=color, linewidth=1.2)
    if label:
        ax.text(center[0], center[1], label, color=color, fontsize=6)


def load_infos(info_path: Path) -> dict[str, dict]:
    with info_path.open("rb") as fh:
        payload = pickle.load(fh)
    if isinstance(payload, dict):
        infos = payload.get("data_list") or payload.get("infos") or []
    else:
        infos = payload

    by_lidar_path: dict[str, dict] = {}
    for info in infos:
        lidar_path = info.get("lidar_points", {}).get("lidar_path")
        if lidar_path:
            by_lidar_path[str(Path(lidar_path).resolve())] = info
    return by_lidar_path


def load_points(fused_path: Path) -> tuple[np.ndarray, np.ndarray]:
    points = np.load(fused_path)
    lidar_mask = points[:, 4] < 0.5
    lidar = points[lidar_mask]
    mmwave = points[~lidar_mask]
    return lidar, mmwave


def render_frame(
    inference_json_path: Path,
    info_by_lidar_path: dict[str, dict],
    output_path: Path,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    show_gt: bool,
    show_pred: bool,
) -> dict:
    record = json.loads(inference_json_path.read_text(encoding="utf-8"))
    lidar_path = str(Path(record["lidar_path"]).resolve())
    if lidar_path not in info_by_lidar_path:
        raise KeyError(f"Missing lidar path in infos: {lidar_path}")

    info = info_by_lidar_path[lidar_path]
    fused_path = Path(lidar_path)
    lidar, mmwave = load_points(fused_path)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    if len(lidar):
        ax.scatter(
            lidar[:, 0],
            lidar[:, 1],
            s=0.5,
            c="#6b7280",
            alpha=0.30,
            label="LiDAR",
        )
    if len(mmwave):
        ax.scatter(
            mmwave[:, 0],
            mmwave[:, 1],
            s=12,
            c="#d97706",
            alpha=0.80,
            label="mmWave",
        )

    gt_colors = {0: "#2563eb", 1: "#dc2626"}
    pred_colors = {0: "#06b6d4", 1: "#f59e0b"}
    gt_count = 0
    pred_count = 0

    if show_gt:
        for inst in info.get("instances", []):
            gt_count += 1
            label = int(inst["bbox_label_3d"])
            label_name = info.get("metainfo", {}).get("classes", ["person", "non-person"])[label] \
                if "metainfo" in info else ["person", "non-person"][label]
            quality = inst.get("quality_score", 0.0)
            draw_box(
                ax,
                inst["bbox_3d"],
                color=gt_colors.get(label, "#16a34a"),
                linestyle="-",
                linewidth=1.8,
                label=f"gt:{label_name}:{quality:.2f}",
            )

    if show_pred:
        for pred in record.get("predictions", []):
            pred_count += 1
            draw_box(
                ax,
                pred["bbox_3d"],
                color=pred_colors.get(pred["label"], "#7c3aed"),
                linestyle="--",
                linewidth=1.8,
                label=f"pred:{pred['label_name']}:{pred['score']:.2f}",
            )

    sample_idx = info.get("sample_idx", record.get("sample_idx", inference_json_path.stem))
    ax.set_title(f"{sample_idx} | gt={gt_count} pred={pred_count}")
    ax.set_xlabel("x (forward, m)")
    ax.set_ylabel("y (left, m)")
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, linewidth=0.4, alpha=0.3)
    ax.legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)

    return {
        "sample_idx": sample_idx,
        "lidar_path": lidar_path,
        "gt_count": gt_count,
        "pred_count": pred_count,
        "image_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--info-pkl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--xlim", type=float, nargs=2, default=[-1.0, 12.5])
    parser.add_argument("--ylim", type=float, nargs=2, default=[-8.5, 8.5])
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--hide-gt", action="store_true")
    parser.add_argument("--hide-pred", action="store_true")
    args = parser.parse_args()

    info_by_lidar_path = load_infos(args.info_pkl)
    json_paths = sorted(
        p for p in args.inference_dir.glob("*.json") if p.name != "summary.json"
    )
    if args.max_samples is not None:
        json_paths = json_paths[: args.max_samples]
    if not json_paths:
        raise SystemExit("No inference json files found.")

    summary = {
        "inference_dir": str(args.inference_dir),
        "info_pkl": str(args.info_pkl),
        "output_dir": str(args.output_dir),
        "num_frames": 0,
        "frames": [],
    }

    for json_path in json_paths:
        frame_summary = render_frame(
            inference_json_path=json_path,
            info_by_lidar_path=info_by_lidar_path,
            output_path=args.output_dir / f"{json_path.stem}.png",
            xlim=(args.xlim[0], args.xlim[1]),
            ylim=(args.ylim[0], args.ylim[1]),
            show_gt=not args.hide_gt,
            show_pred=not args.hide_pred,
        )
        summary["frames"].append(frame_summary)

    summary["num_frames"] = len(summary["frames"])
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Rendered {summary['num_frames']} frames -> {args.output_dir}")


if __name__ == "__main__":
    main()
