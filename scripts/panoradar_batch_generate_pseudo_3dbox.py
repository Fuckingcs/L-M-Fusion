#!/usr/bin/env python3
"""Batch-generate pseudo 3D boxes for strict aligned PanoRadar samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panoradar_generate_pseudo_3dbox import build_instances_for_frame, resolve_processed_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "aligned_samples_strict",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "pseudo_boxes_strict",
    )
    parser.add_argument("--trajectory-names", nargs="+", help="Optional subset, e.g. towne_moving__exp20230523-000")
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument("--max-frames-per-trajectory", type=int)
    args = parser.parse_args()

    traj_dirs = sorted([p for p in args.sample_root.iterdir() if p.is_dir() and "__" in p.name])
    if args.trajectory_names:
        wanted = set(args.trajectory_names)
        traj_dirs = [p for p in traj_dirs if p.name in wanted]
    if args.max_trajectories is not None:
        traj_dirs = traj_dirs[: args.max_trajectories]
    if not traj_dirs:
        raise SystemExit("No trajectories selected.")

    batch_summary = {"sample_root": str(args.sample_root), "items": [], "num_frames": 0, "num_boxes": 0}

    for sample_dir in traj_dirs:
        scene_name, trajectory_name = sample_dir.name.split("__", 1)
        processed_traj_dir = resolve_processed_dir(sample_dir, scene_name, trajectory_name)
        frame_dirs = sorted([p for p in sample_dir.glob("frame_*") if p.is_dir()])
        if args.max_frames_per_trajectory is not None:
            frame_dirs = frame_dirs[: args.max_frames_per_trajectory]

        traj_out_dir = args.output_dir / sample_dir.name
        traj_out_dir.mkdir(parents=True, exist_ok=True)

        item = {
            "trajectory_name": sample_dir.name,
            "sample_dir": str(sample_dir),
            "processed_traj_dir": str(processed_traj_dir),
            "num_frames": 0,
            "num_boxes": 0,
        }

        index = {
            "sample_dir": str(sample_dir),
            "processed_traj_dir": str(processed_traj_dir),
            "coordinate_frame": "radar_xy",
            "box_format": "[x, y, z, dx, dy, dz, yaw]",
            "frames": [],
        }

        for frame_dir in frame_dirs:
            instances, stats = build_instances_for_frame(frame_dir, processed_traj_dir)
            out = {
                "sample_idx": f"{scene_name}__{trajectory_name}__{int(frame_dir.name.split('_')[-1]):05d}",
                "instances": instances,
                "stats": stats,
            }
            out_path = traj_out_dir / f"{frame_dir.name}.json"
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            index["frames"].append(
                {
                    "frame_dir": str(frame_dir),
                    "pseudo_box_path": str(out_path),
                    "num_boxes": len(instances),
                }
            )
            item["num_frames"] += 1
            item["num_boxes"] += len(instances)

        index["num_frames"] = item["num_frames"]
        index["num_boxes"] = item["num_boxes"]
        (traj_out_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        batch_summary["items"].append(item)
        batch_summary["num_frames"] += item["num_frames"]
        batch_summary["num_boxes"] += item["num_boxes"]
        print(f"{sample_dir.name}: frames={item['num_frames']} boxes={item['num_boxes']} -> {traj_out_dir}")

    (args.output_dir / "batch_summary.json").write_text(json.dumps(batch_summary, indent=2), encoding="utf-8")
    print(f"Batch summary -> {args.output_dir / 'batch_summary.json'}")


if __name__ == "__main__":
    main()
