#!/usr/bin/env python3
"""Generate pseudo 3D boxes from PanoRadar 2D pano boxes and LiDAR points.

Pipeline:
1. Load per-frame LiDAR points from strict aligned samples.
2. Transform LiDAR to radar frame and project to pano coordinates.
3. Crop candidate points inside each 2D pano box (full 360 coverage).
4. Cluster candidate points in 3D space using scipy cKDTree.
5. Fit an oriented 3D box to the best cluster.
6. Save per-frame pseudo boxes and a trajectory-level summary.

The output boxes use MMDetection3D-style LiDAR boxes:
    [x, y, z, dx, dy, dz, yaw]

Coordinates follow the shared radar frame convention:
    x forward, y left, z up, units meters.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


CLASS_NAME_TO_ID = {"person": 0, "non-person": 1}
PANO_WIDTH = 512
PANO_HEIGHT = 64

CLASS_PRIORS = {
    "person": {
        "min_points": 10,
        "size_min": np.array([0.10, 0.10, 0.6], dtype=np.float32),
        "size_max": np.array([1.8, 1.8, 2.5], dtype=np.float32),
        "cluster_eps_xy": 0.40,
        "cluster_eps_z": 1.0,
        "max_center_range": 15.0,
        "fit_xy_quantiles": (0.05, 0.95),
        "fit_z_quantiles": (0.02, 0.98),
    },
    "non-person": {
        "min_points": 12,
        "size_min": np.array([0.15, 0.15, 0.15], dtype=np.float32),
        "size_max": np.array([8.0, 8.0, 5.0], dtype=np.float32),
        "cluster_eps_xy": 0.50,
        "cluster_eps_z": 1.3,
        "max_center_range": 15.0,
        "fit_xy_quantiles": (0.05, 0.95),
        "fit_z_quantiles": (0.03, 0.97),
    },
}


def wrap_interval_mask(values: np.ndarray, start: float, end: float, modulo: int) -> np.ndarray:
    if start <= end:
        return (values >= start) & (values <= end)
    return (values >= start) | (values <= end)


def project_lidar_to_pano(points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project LiDAR points (radar frame) to pano x/y bins.

    Args:
        points_xyz: (E, A, 3) structured LiDAR points in radar frame.

    Returns:
        pano_x: (N,) int32 in [0, PANO_WIDTH-1]
        pano_y: (N,) int32 in [0, PANO_HEIGHT-1]
    """
    elev_count, az_count, _ = points_xyz.shape
    pts = points_xyz.reshape(-1, 3).astype(np.float32)
    ring_ids = np.repeat(np.arange(elev_count, dtype=np.int32), az_count)

    azimuth = np.arctan2(pts[:, 1], pts[:, 0])
    azimuth[azimuth < 0] += 2 * np.pi
    az_idx_raw = np.round(azimuth / (2 * np.pi / az_count)).astype(np.int32)
    az_idx_raw = np.clip(az_idx_raw, 0, az_count - 1)
    pano_x_raw = (az_count - 1) - az_idx_raw
    pano_x = np.round(pano_x_raw * (PANO_WIDTH - 1) / max(az_count - 1, 1)).astype(np.int32)
    return pano_x.astype(np.int32), ring_ids


def bbox_from_labelme(item: dict) -> tuple[float, float, float, float]:
    pts = np.asarray(item["points"], dtype=np.float32)
    x0 = float(np.min(pts[:, 0]))
    y0 = float(np.min(pts[:, 1]))
    x1 = float(np.max(pts[:, 0]))
    y1 = float(np.max(pts[:, 1]))
    return x0, y0, x1, y1


def candidate_points_from_bbox(
    points_xyz: np.ndarray,
    pano_x: np.ndarray,
    pano_y: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bbox_xyxy
    x0_i = int(np.floor(np.clip(x0, 0, PANO_WIDTH - 1)))
    x1_i = int(np.ceil(np.clip(x1, 0, PANO_WIDTH - 1)))
    y0_i = int(np.floor(np.clip(y0, 0, PANO_HEIGHT - 1)))
    y1_i = int(np.ceil(np.clip(y1, 0, PANO_HEIGHT - 1)))

    x_mask = wrap_interval_mask(pano_x, x0_i, x1_i, PANO_WIDTH)
    y_mask = (pano_y >= y0_i) & (pano_y <= y1_i)
    mask = x_mask & y_mask & np.isfinite(points_xyz).all(axis=1)
    return points_xyz[mask], pano_x[mask], pano_y[mask]


def estimate_floor_z(points_xyz: np.ndarray) -> float:
    if len(points_xyz) == 0:
        return 0.0
    return float(np.quantile(points_xyz[:, 2], 0.05))


def remove_ground_and_far_points(
    points_xyz: np.ndarray,
    pano_x: np.ndarray,
    pano_y: np.ndarray,
    floor_z: float,
    max_range: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(points_xyz) == 0:
        return points_xyz, pano_x, pano_y
    radius = np.linalg.norm(points_xyz[:, :2], axis=1)
    keep = (radius <= max_range) & (points_xyz[:, 2] >= floor_z + 0.03)
    return points_xyz[keep], pano_x[keep], pano_y[keep]


def cluster_points(points_xyz: np.ndarray, eps_xy: float, eps_z: float, min_points: int) -> list[np.ndarray]:
    """DBSCAN-style clustering with batch neighbor queries for efficiency."""
    n = len(points_xyz)
    if n < min_points:
        return []

    # Batch query all neighbors at once
    tree = cKDTree(points_xyz[:, :2])
    all_neighbors = tree.query_ball_tree(tree, eps_xy)

    # Build z-filtered adjacency
    visited = np.zeros(n, dtype=bool)
    clusters: list[np.ndarray] = []

    for idx in range(n):
        if visited[idx]:
            continue
        # Filter by z constraint
        neighs = all_neighbors[idx]
        z_diff = np.abs(points_xyz[neighs, 2] - points_xyz[idx, 2])
        valid = [c for c, zd in zip(neighs, z_diff) if zd <= eps_z and c != idx]

        if len(valid) < min_points - 1:
            visited[idx] = True
            continue

        # BFS using pre-computed neighbors
        component = [idx]
        visited[idx] = True
        queue = list(valid)
        in_component = set(valid)
        in_component.add(idx)

        while queue:
            cur = queue.pop()
            if visited[cur]:
                continue
            visited[cur] = True
            component.append(cur)
            for nb in all_neighbors[cur]:
                if not visited[nb] and nb not in in_component:
                    zd = abs(points_xyz[nb, 2] - points_xyz[cur, 2])
                    if zd <= eps_z:
                        queue.append(nb)
                        in_component.add(nb)

        if len(component) >= min_points:
            clusters.append(np.asarray(component, dtype=np.int32))

    return clusters


def fit_oriented_box(points_xyz: np.ndarray, floor_z: float, class_name: str) -> tuple[np.ndarray, np.ndarray]:
    priors = CLASS_PRIORS[class_name]
    xy = points_xyz[:, :2]
    xy_mean = xy.mean(axis=0)
    xy_centered = xy - xy_mean
    cov = xy_centered.T @ xy_centered / max(len(xy_centered) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    main_axis = eigvecs[:, np.argmax(eigvals)]
    yaw = math.atan2(float(main_axis[1]), float(main_axis[0]))

    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.array([[c, s], [-s, c]], dtype=np.float32)
    xy_local = xy_centered @ rot.T
    qx0, qx1 = priors["fit_xy_quantiles"]
    xy_min = np.quantile(xy_local, qx0, axis=0)
    xy_max = np.quantile(xy_local, qx1, axis=0)
    xy_center_local = 0.5 * (xy_min + xy_max)
    xy_center_world = xy_mean + xy_center_local @ rot

    qz0, qz1 = priors["fit_z_quantiles"]
    z_min = max(float(np.quantile(points_xyz[:, 2], qz0)), floor_z)
    z_max = float(np.quantile(points_xyz[:, 2], qz1))
    center = np.array(
        [xy_center_world[0], xy_center_world[1], 0.5 * (z_min + z_max)],
        dtype=np.float32,
    )
    size = np.array(
        [xy_max[0] - xy_min[0], xy_max[1] - xy_min[1], z_max - z_min],
        dtype=np.float32,
    )
    box = np.array([center[0], center[1], center[2], size[0], size[1], size[2], yaw], dtype=np.float32)
    return box, size


def project_cluster_bbox(cluster_pano_x: np.ndarray, cluster_pano_y: np.ndarray) -> tuple[float, float, float, float]:
    return (
        float(cluster_pano_x.min()),
        float(cluster_pano_y.min()),
        float(cluster_pano_x.max()),
        float(cluster_pano_y.max()),
    )


def bbox_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(inter_x1 - inter_x0, 0.0)
    inter_h = max(inter_y1 - inter_y0, 0.0)
    inter = inter_w * inter_h
    area_a = max(ax1 - ax0, 0.0) * max(ay1 - ay0, 0.0)
    area_b = max(bx1 - bx0, 0.0) * max(by1 - by0, 0.0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def score_cluster(
    cluster_points_xyz: np.ndarray,
    cluster_pano_x: np.ndarray,
    cluster_pano_y: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    box_size: np.ndarray,
    class_name: str,
) -> tuple[float, dict]:
    priors = CLASS_PRIORS[class_name]
    count_score = min(len(cluster_points_xyz) / max(priors["min_points"] * 8, 1), 1.0)
    size_ok = np.all(box_size >= priors["size_min"]) and np.all(box_size <= priors["size_max"])
    size_score = 1.0 if size_ok else 0.2
    proj_bbox = project_cluster_bbox(cluster_pano_x, cluster_pano_y)
    iou_score = bbox_iou_xyxy(proj_bbox, bbox_xyxy)
    volume = max(float(np.prod(box_size)), 1e-3)
    density = len(cluster_points_xyz) / volume
    density_ref = 40.0 if class_name == "person" else 18.0
    density_score = min(density / density_ref, 1.0)
    score = 0.25 * count_score + 0.25 * size_score + 0.25 * iou_score + 0.25 * density_score
    return score, {
        "count_score": float(count_score),
        "size_score": float(size_score),
        "iou_score": float(iou_score),
        "density_score": float(density_score),
        "projected_iou": float(iou_score),
        "density": float(density),
    }


def build_instances_for_frame(frame_dir: Path, processed_traj_dir: Path) -> tuple[list[dict], dict]:
    frame_id = int(frame_dir.name.split("_")[-1])
    label_path = processed_traj_dir / "obj_json" / f"{frame_id:05d}.json"
    lidar_path = frame_dir / "lidar_points.npy"
    meta_path = frame_dir / "meta.json"
    if not label_path.exists() or not lidar_path.exists() or not meta_path.exists():
        return [], {"frame_id": frame_id, "reason": "missing_input"}

    items = json.loads(label_path.read_text())
    raw_frame = np.load(lidar_path)
    meta = json.loads(meta_path.read_text())

    # Transform LiDAR to radar frame (annotations are in radar frame pano)
    transform_xy = np.asarray(meta["transform_lidar_to_radar_xy"], dtype=np.float32)
    radar_frame = raw_frame.copy()
    radar_frame[..., :2] = radar_frame[..., :2] @ transform_xy

    # Project to pano using full 360 coverage (no FOV restriction)
    pano_x, pano_y = project_lidar_to_pano(radar_frame)
    pts_xyz = radar_frame.reshape(-1, 3).astype(np.float32)

    # Estimate floor z from all points
    floor_z = estimate_floor_z(pts_xyz)

    instances = []
    stats = {"frame_id": frame_id, "num_labels": len(items), "num_boxes": 0}
    for item_idx, item in enumerate(items):
        class_name = item["label"]
        if class_name not in CLASS_NAME_TO_ID:
            continue
        bbox_xyxy = bbox_from_labelme(item)
        candidates_xyz, candidates_pano_x, candidates_pano_y = candidate_points_from_bbox(
            pts_xyz, pano_x, pano_y, bbox_xyxy
        )
        candidates_xyz, candidates_pano_x, candidates_pano_y = remove_ground_and_far_points(
            candidates_xyz,
            candidates_pano_x,
            candidates_pano_y,
            floor_z=floor_z,
            max_range=CLASS_PRIORS[class_name]["max_center_range"],
        )
        if len(candidates_xyz) < CLASS_PRIORS[class_name]["min_points"]:
            continue

        clusters = cluster_points(
            candidates_xyz,
            eps_xy=CLASS_PRIORS[class_name]["cluster_eps_xy"],
            eps_z=CLASS_PRIORS[class_name]["cluster_eps_z"],
            min_points=CLASS_PRIORS[class_name]["min_points"],
        )
        if not clusters:
            continue

        best = None
        best_score = -1.0
        for comp in clusters:
            cluster_xyz = candidates_xyz[comp]
            cluster_pano_x = candidates_pano_x[comp]
            cluster_pano_y = candidates_pano_y[comp]
            box, size = fit_oriented_box(cluster_xyz, floor_z=floor_z, class_name=class_name)
            score, quality_details = score_cluster(
                cluster_xyz,
                cluster_pano_x,
                cluster_pano_y,
                bbox_xyxy,
                size,
                class_name,
            )
            if score > best_score:
                best_score = score
                best = (cluster_xyz, cluster_pano_x, cluster_pano_y, box, size, quality_details)

        if best is None:
            continue

        cluster_xyz, cluster_pano_x, cluster_pano_y, box, size, quality_details = best
        priors = CLASS_PRIORS[class_name]
        size_ok = np.all(size >= priors["size_min"]) and np.all(size <= priors["size_max"])
        if not size_ok or quality_details["projected_iou"] <= 0.01:
            continue

        instances.append(
            {
                "bbox_3d": box.tolist(),
                "bbox_label_3d": int(CLASS_NAME_TO_ID[class_name]),
                "bbox_label_name": class_name,
                "quality_score": float(best_score),
                "quality_details": quality_details,
                "num_lidar_points": int(len(cluster_xyz)),
                "source_bbox_xyxy": [float(x) for x in bbox_xyxy],
                "projected_cluster_bbox_xyxy": [
                    float(cluster_pano_x.min()),
                    float(cluster_pano_y.min()),
                    float(cluster_pano_x.max()),
                    float(cluster_pano_y.max()),
                ],
                "cluster_extent_xyz": size.tolist(),
                "cluster_center_xyz": box[:3].tolist(),
                "item_index": int(item_idx),
            }
        )

    stats["num_boxes"] = len(instances)
    return instances, stats


def resolve_processed_dir(sample_root: Path, scene_name: str, trajectory_name: str) -> Path:
    candidate = sample_root.parents[2] / "data" / "processed" / scene_name / trajectory_name
    if not candidate.exists():
        raise FileNotFoundError(f"Processed trajectory not found: {candidate}")
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-dir",
        type=Path,
        required=True,
        help="Strict aligned sample trajectory dir, e.g. artifacts/aligned_samples_strict/towne_moving__exp20230523-000",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "pseudo_boxes",
    )
    parser.add_argument("--frame-ids", type=int, nargs="+")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()

    scene_name, trajectory_name = args.sample_dir.name.split("__", 1)
    processed_traj_dir = resolve_processed_dir(args.sample_dir, scene_name, trajectory_name)

    frame_dirs = sorted([p for p in args.sample_dir.glob("frame_*") if p.is_dir()])
    if args.frame_ids is not None:
        wanted = {f"frame_{frame_id:05d}" for frame_id in args.frame_ids}
        frame_dirs = [p for p in frame_dirs if p.name in wanted]
    if args.max_frames is not None:
        frame_dirs = frame_dirs[: args.max_frames]
    if not frame_dirs:
        raise SystemExit("No frame directories selected.")

    traj_out_dir = args.output_dir / args.sample_dir.name
    traj_out_dir.mkdir(parents=True, exist_ok=True)

    index = {
        "sample_dir": str(args.sample_dir),
        "processed_traj_dir": str(processed_traj_dir),
        "coordinate_frame": "radar_xy",
        "box_format": "[x, y, z, dx, dy, dz, yaw]",
        "frames": [],
    }

    total_boxes = 0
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
        total_boxes += len(instances)

    index["num_frames"] = len(frame_dirs)
    index["num_boxes"] = total_boxes
    index_path = traj_out_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Generated pseudo 3D boxes for {len(frame_dirs)} frames, total boxes={total_boxes} -> {traj_out_dir}")


if __name__ == "__main__":
    main()
