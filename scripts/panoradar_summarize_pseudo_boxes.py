#!/usr/bin/env python3
"""Summarize pseudo-box directories after batch generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pseudo-box-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "pseudo_boxes_strict",
    )
    args = parser.parse_args()

    items = []
    total_frames = 0
    total_boxes = 0
    for traj_dir in sorted([p for p in args.pseudo_box_root.glob("towne_moving__*") if p.is_dir()]):
        index_path = traj_dir / "index.json"
        if not index_path.exists():
            continue
        data = json.loads(index_path.read_text())
        item = {
            "trajectory_name": traj_dir.name,
            "sample_dir": data["sample_dir"],
            "processed_traj_dir": data["processed_traj_dir"],
            "num_frames": int(data["num_frames"]),
            "num_boxes": int(data["num_boxes"]),
        }
        items.append(item)
        total_frames += item["num_frames"]
        total_boxes += item["num_boxes"]

    summary = {
        "pseudo_box_root": str(args.pseudo_box_root),
        "items": items,
        "num_frames": total_frames,
        "num_boxes": total_boxes,
    }
    out_path = args.pseudo_box_root / "batch_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary -> {out_path}")


if __name__ == "__main__":
    main()
