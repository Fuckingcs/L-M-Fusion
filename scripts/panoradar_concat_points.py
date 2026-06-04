#!/usr/bin/env python3
"""Concatenate LiDAR points and mmWave points into a fused point cloud.

This implements the simplest point-level early fusion strategy:

- convert LiDAR points into the radar XY frame
- keep mmWave points in the radar XY frame
- concatenate them directly

Outpartifacts/mmdet3d_infos_strictut point format:
    (x, y, z, intensity, sensor_id)

Conventions:
- LiDAR points use `sensor_id = 0`
- mmWave points use `sensor_id = 1`
- LiDAR `intensity` is set to 0.0 because the raw frame does not include a
  reflectance/intensity channel in the current export path
- mmWave `intensity` reuses the normalized radar power
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def transform_lidar_to_radar_xy(lidar_points: np.ndarray, transform_xy: np.ndarray) -> np.ndarray:
    out = lidar_points.copy()
    out[:, :2] = out[:, :2] @ transform_xy
    return out


def crop_common_fov(points_xyz: np.ndarray, fov_deg: float) -> np.ndarray:
    if len(points_xyz) == 0:
        return np.zeros((0,), dtype=bool)
    half_fov = np.deg2rad(fov_deg / 2.0)
    azimuth = np.arctan2(points_xyz[:, 1], points_xyz[:, 0])
    return np.abs(azimuth) <= half_fov


def flatten_lidar_points(
    lidar_frame: np.ndarray,
    transform_xy: np.ndarray,
    min_range: float,
    max_range: float,
    fov_deg: float,
) -> np.ndarray:
    points = lidar_frame.reshape(-1, 3).astype(np.float32)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    points = transform_lidar_to_radar_xy(points, transform_xy)
    radii = np.linalg.norm(points[:, :3], axis=1)
    valid = (radii >= min_range) & (radii <= max_range) & crop_common_fov(points, fov_deg=fov_deg)
    points = points[valid]

    intensity = np.zeros((points.shape[0], 1), dtype=np.float32)
    sensor_id = np.zeros((points.shape[0], 1), dtype=np.float32)
    return np.concatenate([points, intensity, sensor_id], axis=1).astype(np.float32)


def format_mmwave_points(
    mmwave_points: np.ndarray,
    min_range: float,
    max_range: float,
    fov_deg: float,
) -> np.ndarray:
    if mmwave_points.size == 0:
        return np.empty((0, 5), dtype=np.float32)

    xyz = mmwave_points[:, :3].astype(np.float32)
    power = mmwave_points[:, 3:4].astype(np.float32)
    sensor_id = np.ones((mmwave_points.shape[0], 1), dtype=np.float32)
    radii = np.linalg.norm(xyz[:, :3], axis=1)
    valid = (
        (radii >= min_range)
        & (radii <= max_range)
        & np.isfinite(xyz).all(axis=1)
        & crop_common_fov(xyz, fov_deg=fov_deg)
    )
    return np.concatenate([xyz[valid], power[valid], sensor_id[valid]], axis=1)


def process_frame(frame_dir: Path, min_range: float, max_range: float, fov_deg: float) -> dict:
    meta_path = frame_dir / "meta.json"
    lidar_path = frame_dir / "lidar_points.npy"
    mmwave_path = frame_dir / "mmwave_points.npy"
    if not meta_path.exists() or not lidar_path.exists() or not mmwave_path.exists():
        raise FileNotFoundError(f"Missing required files in {frame_dir}")

    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)

    transform_xy = np.asarray(meta["transform_lidar_to_radar_xy"], dtype=np.float32)
    lidar_frame = np.load(lidar_path)
    mmwave_points = np.load(mmwave_path)

    lidar_points = flatten_lidar_points(
        lidar_frame,
        transform_xy,
        min_range=min_range,
        max_range=max_range,
        fov_deg=fov_deg,
    )
    radar_points = format_mmwave_points(
        mmwave_points,
        min_range=min_range,
        max_range=max_range,
        fov_deg=fov_deg,
    )
    fused_points = np.concatenate([lidar_points, radar_points], axis=0)

    lidar_out = frame_dir / "lidar_points_radar_frame.npy"
    radar_out = frame_dir / "mmwave_points_concat.npy"
    fused_out = frame_dir / "fused_points_concat.npy"
    meta_out = frame_dir / "fusion_meta.json"

    np.save(lidar_out, lidar_points)
    np.save(radar_out, radar_points)
    np.save(fused_out, fused_points)

    fusion_meta = {
        "frame_id": meta["frame_id"],
        "point_format": ["x", "y", "z", "intensity", "sensor_id"],
        "coordinate_frame": "radar_xy",
        "min_range_m": float(min_range),
        "max_range_m": float(max_range),
        "common_fov_deg": float(fov_deg),
        "coordinate_convention": {
            "frame_name": "radar_xy",
            "units": "meters",
            "x_axis": "forward",
            "y_axis": "left",
            "z_axis": "up",
            "azimuth_definition": "atan2(y, x) in radians, positive counter_clockwise",
        },
        "num_lidar_points": int(lidar_points.shape[0]),
        "num_mmwave_points": int(radar_points.shape[0]),
        "num_fused_points": int(fused_points.shape[0]),
        "lidar_points_path": str(lidar_out),
        "mmwave_points_path": str(radar_out),
        "fused_points_path": str(fused_out),
    }
    meta_out.write_text(json.dumps(fusion_meta, indent=2), encoding="utf-8")
    return fusion_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-dir",
        type=Path,
        required=True,
        help="Path like artifacts/aligned_samples/<scene>__<traj>",
    )
    parser.add_argument("--frame-ids", type=int, nargs="+", help="Optional frame ids to process.")
    parser.add_argument("--max-frames", type=int, help="Optional cap on processed frame count.")
    parser.add_argument("--min-range", type=float, default=0.5)
    parser.add_argument("--max-range", type=float, default=12.0)
    parser.add_argument("--fov-deg", type=float, default=90.0)
    args = parser.parse_args()

    frame_dirs = sorted([p for p in args.sample_dir.glob("frame_*") if p.is_dir()])
    if args.frame_ids is not None:
        wanted = {f"frame_{frame_id:05d}" for frame_id in args.frame_ids}
        frame_dirs = [p for p in frame_dirs if p.name in wanted]
    if args.max_frames is not None:
        frame_dirs = frame_dirs[:args.max_frames]
    if not frame_dirs:
        raise SystemExit("No frame directories selected.")

    results = []
    for frame_dir in frame_dirs:
        results.append(
            process_frame(
                frame_dir,
                min_range=args.min_range,
                max_range=args.max_range,
                fov_deg=args.fov_deg,
            )
        )

    summary = {
        "sample_dir": str(args.sample_dir),
        "point_format": ["x", "y", "z", "intensity", "sensor_id"],
        "coordinate_frame": "radar_xy",
        "num_frames": len(results),
        "min_range_m": float(args.min_range),
        "max_range_m": float(args.max_range),
        "common_fov_deg": float(args.fov_deg),
        "frames": results,
    }
    summary_path = args.sample_dir / "fusion_index.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Fused {len(results)} frames -> {summary_path}")


if __name__ == "__main__":
    main()
