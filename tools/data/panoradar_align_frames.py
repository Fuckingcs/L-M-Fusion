#!/usr/bin/env python3
"""Build frame alignment manifests for PanoRadar raw trajectories.

This script follows the same frame separation logic used by the official
PanoRadar signal-processing pipeline:

- `lidar_sep` selects the LiDAR frames retained for learning
- `radar_sep` gives the starting chirp index of each radar sweep
- for moving trajectories, the radar sweep end index is derived from IMU
- for static trajectories, the radar sweep end index is the next start index

The output manifest is a compact JSON file that we can reuse for:

- LiDAR / mmWave frame pairing
- radar chirp aggregation
- later point-cloud export into MMDetection3D format
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class FrameRecord:
    frame_id: int
    lidar_frame_index: int
    lidar_timestamp: float
    radar_start_index: int
    radar_end_index: int
    radar_num_chirps: int
    radar_timestamp_start: float
    radar_timestamp_end: float
    imu_start_index: int | None
    imu_end_index: int | None
    is_static: bool


def infer_is_static(traj_dir: Path) -> bool:
    name = str(traj_dir).lower()
    if "static" in name:
        return True
    if "moving" in name:
        return False
    raise ValueError(f"Cannot infer static/moving from trajectory path: {traj_dir}")


def compute_radar_end_sep(
    radar_sep: np.ndarray,
    radar_ts: np.ndarray,
    imu_frames: np.ndarray,
    imu_sep: np.ndarray,
    is_static: bool,
) -> np.ndarray:
    if is_static:
        return np.append(radar_sep[1:], 0)

    delta_t = np.mean(np.diff(radar_ts[radar_sep]) / np.diff(radar_sep))
    delta_theta0 = np.mean(2 * np.pi / np.diff(radar_sep))
    radar_end_sep = []

    for frame_id in range(len(radar_sep) - 1):
        imu_st = int(imu_sep[frame_id])
        imu_end = int(imu_sep[frame_id + 1])
        omega = float(np.mean(imu_frames[imu_st:imu_end]))
        num_beams = round(2 * np.pi / (delta_theta0 - delta_t * omega))
        radar_end_sep.append(int(radar_sep[frame_id]) + num_beams)

    radar_end_sep.append(0)
    return np.asarray(radar_end_sep, dtype=np.int64)


def build_manifest(traj_dir: Path) -> dict:
    traj_dir = traj_dir.resolve()
    params = np.load(traj_dir / "data_params.npz", allow_pickle=True)

    lidar_sep = params["lidar_sep"].astype(np.int64)
    radar_sep = params["radar_sep"].astype(np.int64)
    imu_sep = params["imu_sep"].astype(np.int64)
    transform = params["transform"].astype(np.float64)

    lidar_ts = np.loadtxt(traj_dir / "lidar_ts.txt")
    radar_ts = np.loadtxt(traj_dir / "radar_ts.txt")
    imu_ts = np.loadtxt(traj_dir / "imu_ts.txt")
    imu_data = np.load(traj_dir / "imu_data.npy", mmap_mode="r")

    is_static = infer_is_static(traj_dir)
    radar_end_sep = compute_radar_end_sep(radar_sep, radar_ts, imu_data, imu_sep, is_static)

    num_frames = len(lidar_sep) - 1
    records = []
    skipped_frames = []
    for frame_id in range(num_frames):
        lidar_idx = int(lidar_sep[frame_id])
        radar_st = int(radar_sep[frame_id])
        radar_end = int(radar_end_sep[frame_id])
        imu_st = int(imu_sep[frame_id])
        imu_end = int(imu_sep[frame_id + 1])
        if radar_end > len(radar_ts):
            skipped_frames.append(
                {
                    "frame_id": frame_id,
                    "reason": "radar_end_out_of_bounds",
                    "radar_start_index": radar_st,
                    "radar_end_index": radar_end,
                    "radar_ts_len": int(len(radar_ts)),
                }
            )
            continue
        if radar_end <= radar_st:
            skipped_frames.append(
                {
                    "frame_id": frame_id,
                    "reason": "invalid_radar_range",
                    "radar_start_index": radar_st,
                    "radar_end_index": radar_end,
                }
            )
            continue

        records.append(
            FrameRecord(
                frame_id=frame_id,
                lidar_frame_index=lidar_idx,
                lidar_timestamp=float(lidar_ts[lidar_idx]),
                radar_start_index=radar_st,
                radar_end_index=radar_end,
                radar_num_chirps=radar_end - radar_st,
                radar_timestamp_start=float(radar_ts[radar_st]),
                radar_timestamp_end=float(radar_ts[radar_end - 1]),
                imu_start_index=imu_st,
                imu_end_index=imu_end,
                is_static=is_static,
            )
        )

    chirp_counts = np.array([r.radar_num_chirps for r in records], dtype=np.int64)
    lidar_frame_indices = np.array([r.lidar_frame_index for r in records], dtype=np.int64)

    return {
        "trajectory_dir": str(traj_dir),
        "trajectory_name": traj_dir.name,
        "scene_name": traj_dir.parent.name,
        "is_static": is_static,
        "num_candidate_frames": num_frames,
        "num_aligned_frames": len(records),
        "num_skipped_frames": len(skipped_frames),
        "transform_lidar_to_radar_xy": transform.tolist(),
        "summary": {
            "lidar_frame_index_min": int(lidar_frame_indices.min()),
            "lidar_frame_index_max": int(lidar_frame_indices.max()),
            "radar_num_chirps_min": int(chirp_counts.min()),
            "radar_num_chirps_max": int(chirp_counts.max()),
            "radar_num_chirps_mean": float(chirp_counts.mean()),
        },
        "frames": [asdict(r) for r in records],
        "skipped_frames": skipped_frames,
        "source_arrays": {
            "lidar_sep_len": int(len(lidar_sep)),
            "radar_sep_len": int(len(radar_sep)),
            "imu_sep_len": int(len(imu_sep)),
            "lidar_ts_len": int(len(lidar_ts)),
            "radar_ts_len": int(len(radar_ts)),
            "imu_ts_len": int(len(imu_ts)),
        },
    }


def iter_trajectories(root: Path, moving_only: bool) -> Iterable[Path]:
    for path in sorted(root.rglob("exp20*")):
        if not path.is_dir():
            continue
        if not (path / "data_params.npz").exists():
            continue
        if moving_only and "moving" not in str(path).lower():
            continue
        yield path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traj-dir",
        type=Path,
        help="Single trajectory directory, e.g. raw-data/towne_moving/exp20230523-000",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "raw-data",
        help="Root directory that contains trajectory folders.",
    )
    parser.add_argument(
        "--moving-only",
        action="store_true",
        help="Only process moving trajectories when using --root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts" / "alignment_manifests",
        help="Directory to store output manifests.",
    )
    args = parser.parse_args()

    if args.traj_dir is not None:
        trajectories = [args.traj_dir]
    else:
        trajectories = list(iter_trajectories(args.root, args.moving_only))

    if not trajectories:
        raise SystemExit("No valid trajectories found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for traj_dir in trajectories:
        manifest = build_manifest(traj_dir)
        out_path = args.output_dir / f"{traj_dir.parent.name}__{traj_dir.name}.json"
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"{traj_dir}: {manifest['num_aligned_frames']} frames, "
            f"radar chirps mean={manifest['summary']['radar_num_chirps_mean']:.2f} -> {out_path}"
        )


if __name__ == "__main__":
    main()
