#!/usr/bin/env python3
"""Build a simple mmWave point set from exported aligned radar chirps.

This is a pragmatic baseline for fusion experiments, not a reproduction of the
full PanoRadar imaging pipeline. For each frame we:

1. Average radar chirps into a single antenna-by-range snapshot
2. Apply a range FFT
3. Apply an azimuth FFT across the 8 virtual antenna channels
4. Keep strong local maxima as pseudo mmWave points
5. Apply basic mmWave point-cloud denoising

Output point format:
    (x, y, z, power, range_bin, azimuth_bin, sensor_id)

where `sensor_id` is fixed to 1 for mmWave.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build_range_axis(num_samples: int, freq_st: float = 77e9, freq_end: float = 81e9) -> np.ndarray:
    c = 2.99792e8
    return c / 2 / (freq_end - freq_st) * np.arange(num_samples, dtype=np.float32)


def build_azimuth_axis(num_bins: int, fov_deg: float = 90.0) -> np.ndarray:
    half_fov = np.deg2rad(fov_deg / 2.0)
    return np.linspace(-half_fov, half_fov, num_bins, dtype=np.float32)


def radar_to_ra_map(radar_chirps: np.ndarray, azimuth_bins: int) -> np.ndarray:
    if radar_chirps.ndim != 3:
        raise ValueError(f"Expected radar chirps with shape (chirps, channels, samples), got {radar_chirps.shape}")

    chirp_mean = radar_chirps.mean(axis=0)
    channel_window = np.hanning(chirp_mean.shape[0]).astype(np.float32)[:, None]
    sample_window = np.hanning(chirp_mean.shape[1]).astype(np.float32)[None, :]
    chirp_mean = chirp_mean * channel_window * sample_window

    range_fft = np.fft.fft(chirp_mean, axis=1)
    azimuth_fft = np.fft.fftshift(np.fft.fft(range_fft, n=azimuth_bins, axis=0), axes=0)
    power = np.abs(azimuth_fft) ** 2
    return power.astype(np.float32)


def local_maxima_mask(arr: np.ndarray) -> np.ndarray:
    padded = np.pad(arr, ((1, 1), (1, 1)), mode="constant", constant_values=-np.inf)
    center = padded[1:-1, 1:-1]
    mask = np.ones_like(arr, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            neigh = padded[1 + di : 1 + di + arr.shape[0], 1 + dj : 1 + dj + arr.shape[1]]
            mask &= center >= neigh
    return mask


def denoise_mmwave_points(
    points: np.ndarray,
    min_power_norm: float,
    neighbor_radius: float,
    min_neighbors: int,
) -> np.ndarray:
    if len(points) == 0:
        return points

    keep = points[:, 3] >= min_power_norm
    points = points[keep]
    if len(points) == 0 or min_neighbors <= 0:
        return points

    xy = points[:, :2]
    diff = xy[:, None, :] - xy[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    neighbor_counts = (dist2 <= neighbor_radius * neighbor_radius).sum(axis=1) - 1
    keep = neighbor_counts >= min_neighbors
    return points[keep]


def extract_points(
    ra_map: np.ndarray,
    range_axis: np.ndarray,
    azimuth_axis: np.ndarray,
    top_k: int,
    min_range: float,
    max_range: float,
    min_power_norm: float,
    denoise_radius: float,
    denoise_min_neighbors: int,
) -> np.ndarray:
    if ra_map.size == 0:
        return np.empty((0, 7), dtype=np.float32)

    range_mask = (range_axis >= min_range) & (range_axis <= max_range)
    valid_map = ra_map[:, range_mask]
    valid_ranges = range_axis[range_mask]
    if valid_map.size == 0:
        return np.empty((0, 7), dtype=np.float32)

    candidate_mask = local_maxima_mask(valid_map)
    candidate_values = valid_map[candidate_mask]
    if candidate_values.size == 0:
        return np.empty((0, 7), dtype=np.float32)

    flat = candidate_values.reshape(-1)
    k = min(top_k, flat.size)
    if k <= 0:
        return np.empty((0, 7), dtype=np.float32)

    top_indices = np.argpartition(flat, -k)[-k:]
    top_indices = top_indices[np.argsort(flat[top_indices])[::-1]]
    candidate_az, candidate_rg = np.where(candidate_mask)
    az_bins = candidate_az[top_indices]
    rg_bins = candidate_rg[top_indices]
    powers = flat[top_indices]
    max_power = float(powers.max()) if powers.size else 1.0
    if max_power <= 0:
        max_power = 1.0

    points = []
    for az_bin, rg_bin, power in zip(az_bins, rg_bins, powers):
        radius = float(valid_ranges[rg_bin])
        azimuth = float(azimuth_axis[az_bin])
        x = radius * np.cos(azimuth)
        y = radius * np.sin(azimuth)
        z = 0.0
        norm_power = float(power / max_power)
        points.append([x, y, z, norm_power, float(rg_bin), float(az_bin), 1.0])

    points = np.asarray(points, dtype=np.float32)
    return denoise_mmwave_points(
        points,
        min_power_norm=min_power_norm,
        neighbor_radius=denoise_radius,
        min_neighbors=denoise_min_neighbors,
    )


def process_frame(
    frame_dir: Path,
    azimuth_bins: int,
    top_k: int,
    min_range: float,
    max_range: float,
    min_power_norm: float,
    denoise_radius: float,
    denoise_min_neighbors: int,
) -> dict:
    radar_path = frame_dir / "radar_chirps.npy"
    meta_path = frame_dir / "meta.json"
    if not radar_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing radar_chirps.npy or meta.json in {frame_dir}")

    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)

    radar_chirps = np.load(radar_path)
    ra_map = radar_to_ra_map(radar_chirps, azimuth_bins=azimuth_bins)
    range_axis = build_range_axis(ra_map.shape[1])
    azimuth_axis = build_azimuth_axis(ra_map.shape[0])
    points = extract_points(
        ra_map=ra_map,
        range_axis=range_axis,
        azimuth_axis=azimuth_axis,
        top_k=top_k,
        min_range=min_range,
        max_range=max_range,
        min_power_norm=min_power_norm,
        denoise_radius=denoise_radius,
        denoise_min_neighbors=denoise_min_neighbors,
    )

    ra_path = frame_dir / "radar_ra_power.npy"
    pts_path = frame_dir / "mmwave_points.npy"
    pts_meta_path = frame_dir / "mmwave_meta.json"

    np.save(ra_path, ra_map)
    np.save(pts_path, points)

    pts_meta = {
        "frame_id": meta["frame_id"],
        "source_radar_path": str(radar_path),
        "source_meta_path": str(meta_path),
        "azimuth_bins": int(azimuth_bins),
        "top_k": int(top_k),
        "min_range_m": float(min_range),
        "max_range_m": float(max_range),
        "min_power_norm": float(min_power_norm),
        "denoise_radius_m": float(denoise_radius),
        "denoise_min_neighbors": int(denoise_min_neighbors),
        "ra_shape": list(ra_map.shape),
        "num_points": int(len(points)),
        "point_format": ["x", "y", "z", "power", "range_bin", "azimuth_bin", "sensor_id"],
        "coordinate_convention": {
            "frame_name": "radar_xy",
            "units": "meters",
            "x_axis": "forward",
            "y_axis": "left",
            "z_axis": "up",
            "azimuth_definition": "atan2(y, x) in radians, positive counter_clockwise",
        },
        "ra_path": str(ra_path),
        "points_path": str(pts_path),
    }
    pts_meta_path.write_text(json.dumps(pts_meta, indent=2), encoding="utf-8")
    return pts_meta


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
    parser.add_argument("--azimuth-bins", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--min-range", type=float, default=0.5)
    parser.add_argument("--max-range", type=float, default=12.0)
    parser.add_argument("--min-power-norm", type=float, default=0.15)
    parser.add_argument("--denoise-radius", type=float, default=0.6)
    parser.add_argument("--denoise-min-neighbors", type=int, default=1)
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
                frame_dir=frame_dir,
                azimuth_bins=args.azimuth_bins,
                top_k=args.top_k,
                min_range=args.min_range,
                max_range=args.max_range,
                min_power_norm=args.min_power_norm,
                denoise_radius=args.denoise_radius,
                denoise_min_neighbors=args.denoise_min_neighbors,
            )
        )

    summary = {
        "sample_dir": str(args.sample_dir),
        "num_frames": len(results),
        "azimuth_bins": int(args.azimuth_bins),
        "top_k": int(args.top_k),
        "min_range_m": float(args.min_range),
        "max_range_m": float(args.max_range),
        "min_power_norm": float(args.min_power_norm),
        "denoise_radius_m": float(args.denoise_radius),
        "denoise_min_neighbors": int(args.denoise_min_neighbors),
        "frames": results,
    }
    summary_path = args.sample_dir / "mmwave_index.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Processed {len(results)} frames -> {summary_path}")


if __name__ == "__main__":
    main()
