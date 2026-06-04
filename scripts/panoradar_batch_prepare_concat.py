#!/usr/bin/env python3
"""Batch export aligned samples, mmWave points and concatenated fused points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from panoradar_export_aligned_samples import load_manifest, export_frame_sample
from panoradar_build_mmwave_points import process_frame as process_mmwave_frame
from panoradar_concat_points import process_frame as process_concat_frame

import numpy as np


def resolve_traj_dir(manifest: dict) -> Path:
    traj_dir = Path(manifest["trajectory_dir"])
    if traj_dir.exists():
        return traj_dir

    alt_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / manifest["scene_name"] / manifest["trajectory_name"]
    if alt_dir.exists():
        return alt_dir

    raise FileNotFoundError(f"Cannot resolve trajectory directory from manifest: {traj_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "alignment_manifests",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "aligned_samples",
    )
    parser.add_argument("--manifest-names", nargs="+", help="Optional subset of manifest file names.")
    parser.add_argument("--max-manifests", type=int)
    parser.add_argument("--max-frames-per-manifest", type=int)
    parser.add_argument("--azimuth-bins", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=128)
    parser.add_argument("--min-range", type=float, default=0.5)
    parser.add_argument("--max-range", type=float, default=12.0)
    parser.add_argument("--fov-deg", type=float, default=90.0)
    parser.add_argument("--min-power-norm", type=float, default=0.15)
    parser.add_argument("--denoise-radius", type=float, default=0.6)
    parser.add_argument("--denoise-min-neighbors", type=int, default=1)
    args = parser.parse_args()

    manifest_paths = sorted(args.manifest_dir.glob("*.json"))
    if args.manifest_names:
        wanted = set(args.manifest_names)
        manifest_paths = [p for p in manifest_paths if p.name in wanted]
    if args.max_manifests is not None:
        manifest_paths = manifest_paths[:args.max_manifests]
    if not manifest_paths:
        raise SystemExit("No manifests selected.")

    batch_summary = []
    for manifest_path in manifest_paths:
        manifest = load_manifest(manifest_path)
        traj_dir = resolve_traj_dir(manifest)
        transform_xy = np.asarray(manifest["transform_lidar_to_radar_xy"], dtype=np.float32)
        frames = manifest["frames"]
        if args.max_frames_per_manifest is not None:
            frames = frames[:args.max_frames_per_manifest]

        lidar_data = np.load(traj_dir / "lidar_data.npy", mmap_mode="r")
        radar_data = np.load(traj_dir / "radar_data.npy", mmap_mode="r")

        traj_out_dir = args.output_dir / f"{manifest['scene_name']}__{manifest['trajectory_name']}"
        traj_out_dir.mkdir(parents=True, exist_ok=True)

        exported = 0
        for frame in frames:
            export_frame_sample(
                traj_dir=traj_dir,
                frame=frame,
                transform_xy=transform_xy,
                out_dir=traj_out_dir,
                lidar_data=lidar_data,
                radar_data=radar_data,
            )
            frame_dir = traj_out_dir / f"frame_{int(frame['frame_id']):05d}"
            process_mmwave_frame(
                frame_dir=frame_dir,
                azimuth_bins=args.azimuth_bins,
                top_k=args.top_k,
                min_range=args.min_range,
                max_range=args.max_range,
                min_power_norm=args.min_power_norm,
                denoise_radius=args.denoise_radius,
                denoise_min_neighbors=args.denoise_min_neighbors,
            )
            process_concat_frame(
                frame_dir=frame_dir,
                min_range=args.min_range,
                max_range=args.max_range,
                fov_deg=args.fov_deg,
            )
            exported += 1

        batch_summary.append(
            {
                "manifest_path": str(manifest_path),
                "trajectory_dir": str(traj_dir),
                "output_dir": str(traj_out_dir),
                "num_frames": exported,
            }
        )
        print(f"{manifest_path.name}: exported {exported} fused frames -> {traj_out_dir}")

    summary = {
        "num_manifests": len(batch_summary),
        "num_frames": sum(item["num_frames"] for item in batch_summary),
        "azimuth_bins": int(args.azimuth_bins),
        "top_k": int(args.top_k),
        "min_range_m": float(args.min_range),
        "max_range_m": float(args.max_range),
        "common_fov_deg": float(args.fov_deg),
        "min_power_norm": float(args.min_power_norm),
        "denoise_radius_m": float(args.denoise_radius),
        "denoise_min_neighbors": int(args.denoise_min_neighbors),
        "items": batch_summary,
    }
    summary_path = args.output_dir / "batch_prepare_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Batch summary -> {summary_path}")


if __name__ == "__main__":
    main()
