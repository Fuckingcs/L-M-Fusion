#!/usr/bin/env python3
"""Build MMDetection3D info files for concatenated PanoRadar point clouds.

This version prepares data loading for fused point clouds. It does not invent
3D boxes: `instances` is intentionally left empty until we finish the pseudo
3D box generation stage.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


CLASSES = ("person", "non-person")


def dump_pickle(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pseudo_instances(
    pseudo_box_root: Path | None,
    trajectory_dir_name: str,
    frame_id: int,
    min_quality: float,
) -> list[dict]:
    if pseudo_box_root is None:
        return []
    frame_path = pseudo_box_root / trajectory_dir_name / f"frame_{frame_id:05d}.json"
    if not frame_path.exists():
        return []
    data = json.loads(frame_path.read_text())
    instances = []
    for inst in data.get("instances", []):
        if float(inst.get("quality_score", 0.0)) < min_quality:
            continue
        instances.append(
            {
                "bbox_3d": inst["bbox_3d"],
                "bbox_label_3d": int(inst["bbox_label_3d"]),
                "quality_score": float(inst["quality_score"]),
                "num_lidar_points": int(inst["num_lidar_points"]),
            }
        )
    return instances


def build_sample(
    frame_dir: Path,
    scene_name: str,
    trajectory_name: str,
    pseudo_box_root: Path | None,
    min_quality: float,
) -> dict:
    fusion_meta = json.loads((frame_dir / "fusion_meta.json").read_text())
    meta = json.loads((frame_dir / "meta.json").read_text())
    mmwave_meta = json.loads((frame_dir / "mmwave_meta.json").read_text())

    fused_points = np.load(frame_dir / "fused_points_concat.npy", mmap_mode="r")
    frame_id = int(fusion_meta["frame_id"])
    sample_idx = f"{scene_name}__{trajectory_name}__{frame_id:05d}"

    trajectory_dir_name = f"{scene_name}__{trajectory_name}"
    instances = load_pseudo_instances(
        pseudo_box_root=pseudo_box_root,
        trajectory_dir_name=trajectory_dir_name,
        frame_id=frame_id,
        min_quality=min_quality,
    )

    return {
        "sample_idx": sample_idx,
        "lidar_points": {
            "lidar_path": str((frame_dir / "fused_points_concat.npy").resolve()),
            "num_pts_feats": int(fused_points.shape[1]),
        },
        "instances": instances,
        "panoradar_meta": {
            "scene_name": scene_name,
            "trajectory_name": trajectory_name,
            "frame_id": frame_id,
            "lidar_frame_index": int(meta["lidar_frame_index"]),
            "radar_start_index": int(meta["radar_start_index"]),
            "radar_end_index": int(meta["radar_end_index"]),
            "num_lidar_points": int(fusion_meta["num_lidar_points"]),
            "num_mmwave_points": int(fusion_meta["num_mmwave_points"]),
            "num_fused_points": int(fusion_meta["num_fused_points"]),
            "mmwave_points_path": str((frame_dir / "mmwave_points_concat.npy").resolve()),
            "lidar_points_path": str((frame_dir / "lidar_points_radar_frame.npy").resolve()),
            "radar_ra_power_path": str((frame_dir / "radar_ra_power.npy").resolve()),
            "point_format": fusion_meta["point_format"],
            "coordinate_frame": fusion_meta["coordinate_frame"],
            "transform_lidar_to_radar_xy": meta["transform_lidar_to_radar_xy"],
            "mmwave_top_k": int(mmwave_meta["top_k"]),
            "mmwave_azimuth_bins": int(mmwave_meta["azimuth_bins"]),
            "pseudo_box_count": int(len(instances)),
        },
    }


def build_infos(
    sample_root: Path,
    val_trajectory_names: set[str],
    pseudo_box_root: Path | None,
    min_quality: float,
) -> tuple[list[dict], list[dict], list[dict]]:
    all_infos = []
    train_infos = []
    val_infos = []

    excluded_scenes = {"towne_extra_moving"}
    for traj_dir in sorted([p for p in sample_root.iterdir() if p.is_dir() and "__" in p.name]):
        scene_name_check = traj_dir.name.split("__", 1)[0]
        if scene_name_check in excluded_scenes:
            continue
        scene_name, trajectory_name = traj_dir.name.split("__", 1)
        frame_dirs = sorted([p for p in traj_dir.glob("frame_*") if (p / "fusion_meta.json").exists()])
        traj_infos = [
            build_sample(frame_dir, scene_name, trajectory_name, pseudo_box_root, min_quality)
            for frame_dir in frame_dirs
        ]
        all_infos.extend(traj_infos)
        if trajectory_name in val_trajectory_names:
            val_infos.extend(traj_infos)
        else:
            train_infos.extend(traj_infos)

    return all_infos, train_infos, val_infos


def wrap_infos(data_list: list[dict]) -> dict:
    return {
        "metainfo": {
            "classes": CLASSES,
            "dataset": "PanoRadarConcat",
            "info_version": "panoradar-concat-v1",
        },
        "data_list": data_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts" / "aligned_samples",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts" / "mmdet3d_infos",
    )
    parser.add_argument(
        "--val-trajectories",
        nargs="+",
        default=["exp20230523-000"],
        help="Trajectory names reserved for validation.",
    )
    parser.add_argument(
        "--pseudo-box-root",
        type=Path,
        help="Optional root of pseudo box json files to populate instances.",
    )
    parser.add_argument(
        "--min-quality",
        type=float,
        default=0.65,
        help="Minimum pseudo-box quality score to keep.",
    )
    args = parser.parse_args()

    all_infos, train_infos, val_infos = build_infos(
        args.sample_root,
        set(args.val_trajectories),
        args.pseudo_box_root,
        args.min_quality,
    )
    if not all_infos:
        raise SystemExit("No fused samples found. Run batch preparation first.")

    output_dir = args.output_dir
    dump_pickle(wrap_infos(all_infos), output_dir / "panoradar_concat_infos_all.pkl")
    dump_pickle(wrap_infos(train_infos), output_dir / "panoradar_concat_infos_train.pkl")
    dump_pickle(wrap_infos(val_infos), output_dir / "panoradar_concat_infos_val.pkl")

    summary = {
        "sample_root": str(args.sample_root),
        "num_all": len(all_infos),
        "num_train": len(train_infos),
        "num_val": len(val_infos),
        "val_trajectories": list(args.val_trajectories),
        "classes": list(CLASSES),
        "pseudo_box_root": str(args.pseudo_box_root) if args.pseudo_box_root else None,
        "min_quality": float(args.min_quality),
        "note": "instances are populated from pseudo 3D boxes when pseudo_box_root is provided",
    }
    (output_dir / "panoradar_concat_infos_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Built infos: all={len(all_infos)} train={len(train_infos)} "
        f"val={len(val_infos)} -> {output_dir}"
    )


if __name__ == "__main__":
    main()
