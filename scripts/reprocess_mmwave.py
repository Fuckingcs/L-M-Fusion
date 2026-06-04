#!/usr/bin/env python3
"""重新处理 mmWave 点云，使用更宽松的参数"""

import sys
sys.path.insert(0, '/home/hu-jing-chen-xi/L-M-Fusion/scripts')

import numpy as np
from pathlib import Path
import json
from panoradar_build_mmwave_points import radar_to_ra_map, local_maxima_mask, extract_points

def reprocess_frame(frame_dir, params):
    """重新处理单帧 mmWave 点云"""
    radar_path = frame_dir / "radar_chirps.npy"
    meta_path = frame_dir / "meta.json"
    
    if not radar_path.exists() or not meta_path.exists():
        return None
    
    radar_chirps = np.load(radar_path)
    ra_map = radar_to_ra_map(radar_chirps, azimuth_bins=params['azimuth_bins'])
    
    # 使用更宽松的参数提取点云
    points = extract_points(
        ra_map=ra_map,
        range_axis=np.linspace(params['min_range'], params['max_range'], ra_map.shape[1]),
        azimuth_axis=np.linspace(-np.pi/4, np.pi/4, ra_map.shape[0]),
        top_k=params['top_k'],
        min_range=params['min_range'],
        max_range=params['max_range'],
        min_power_norm=params['min_power_norm'],
        denoise_radius=params['denoise_radius'],
        denoise_min_neighbors=params['denoise_min_neighbors'],
    )
    
    # 保存新的点云
    pts_path = frame_dir / "mmwave_points_v2.npy"
    np.save(pts_path, points)
    
    return len(points)

def main():
    # 更宽松的参数
    params = {
        'azimuth_bins': 128,
        'top_k': 512,
        'min_range': 0.5,
        'max_range': 12.0,
        'min_power_norm': 0.001,  # 大幅降低功率阈值
        'denoise_radius': 0.2,    # 减小去噪半径
        'denoise_min_neighbors': 0,  # 不要求邻居
    }
    
    print("使用更宽松的参数重新处理 mmWave 点云:")
    print(f"  top_k: {params['top_k']}")
    print(f"  min_power_norm: {params['min_power_norm']}")
    print(f"  denoise_radius: {params['denoise_radius']}")
    print(f"  denoise_min_neighbors: {params['denoise_min_neighbors']}")
    
    # 处理所有场景
    base_dir = Path('/home/hu-jing-chen-xi/L-M-Fusion/artifacts/aligned_samples_strict')
    
    total_frames = 0
    total_points = 0
    
    for scene_dir in sorted(base_dir.iterdir()):
        if not scene_dir.is_dir() or '__' not in scene_dir.name:
            continue
        
        print(f"\n处理场景: {scene_dir.name}")
        
        scene_frames = 0
        scene_points = 0
        
        for frame_dir in sorted(scene_dir.iterdir()):
            if not frame_dir.is_dir() or not frame_dir.name.startswith('frame_'):
                continue
            
            num_points = reprocess_frame(frame_dir, params)
            if num_points is not None:
                scene_frames += 1
                scene_points += num_points
        
        print(f"  帧数: {scene_frames}, 总点数: {scene_points}, 平均: {scene_points/max(scene_frames,1):.1f}")
        
        total_frames += scene_frames
        total_points += scene_points
    
    print(f"\n总计:")
    print(f"  总帧数: {total_frames}")
    print(f"  总点数: {total_points}")
    print(f"  平均每帧: {total_points/max(total_frames,1):.1f}")

if __name__ == '__main__':
    main()
