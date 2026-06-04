#!/usr/bin/env python3
"""运行模型推理并计算评估指标"""

import sys
sys.path.insert(0, '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d')

import torch
import numpy as np
from pathlib import Path
from mmengine.config import Config
from mmengine.runner import Runner
import pickle

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def run_inference(config_path, checkpoint_path, work_dir):
    """运行推理"""
    print(f"加载配置: {config_path}")
    cfg = Config.fromfile(config_path)
    
    cfg.load_from = checkpoint_path
    cfg.work_dir = work_dir
    
    print(f"加载模型: {checkpoint_path}")
    runner = Runner.from_cfg(cfg)
    
    print("运行推理...")
    results = runner.test()
    
    return results

def main():
    # 模型配置
    models = {
        'Fusion': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_fusion_v4_4gpu/epoch_20.pth',
            'work_dir': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/eval_results/fusion'
        },
        'LiDAR-only': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-lidar-only.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_lidar_only_v4/epoch_20.pth',
            'work_dir': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/eval_results/lidar_only'
        },
        'mmWave-only': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_radar_only_v4/epoch_20.pth',
            'work_dir': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/eval_results/radar_only'
        }
    }
    
    # 加载验证集
    val_info = load_pkl('/home/hu-jing-chen-xi/L-M-Fusion/artifacts/mmdet3d_infos_pseudo_strict_v4/panoradar_concat_infos_val.pkl')
    print(f"验证集样本数: {len(val_info['data_list'])}")
    
    # 运行每个模型的推理
    for model_name, model_cfg in models.items():
        print(f"\n{'='*60}")
        print(f"评估模型: {model_name}")
        print(f"{'='*60}")
        
        try:
            results = run_inference(
                model_cfg['config'],
                model_cfg['checkpoint'],
                model_cfg['work_dir']
            )
            print(f"{model_name} 评估完成!")
            print(f"结果保存在: {model_cfg['work_dir']}")
        except Exception as e:
            print(f"{model_name} 评估失败: {e}")

if __name__ == '__main__':
    main()
