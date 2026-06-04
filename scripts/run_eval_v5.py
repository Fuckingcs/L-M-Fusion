#!/usr/bin/env python3
"""对三个模型运行验证集评估，获取 mAP 等关键指标"""

import sys
sys.path.insert(0, '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d')

import torch
import numpy as np
import pickle
from pathlib import Path
from mmengine.config import Config
from mmengine.runner import Runner

def evaluate_model(config_path, checkpoint_path, work_dir):
    """运行单个模型的评估"""
    print(f"  加载配置: {config_path}")
    cfg = Config.fromfile(config_path)
    
    cfg.load_from = checkpoint_path
    cfg.work_dir = work_dir
    
    # 确保 test 配置正确
    cfg.test_dataloader = cfg.val_dataloader
    cfg.test_cfg = dict(type='TestLoop')
    cfg.test_evaluator = cfg.val_evaluator
    
    print(f"  加载模型: {checkpoint_path}")
    runner = Runner.from_cfg(cfg)
    
    print(f"  运行评估...")
    results = runner.test()
    
    return results

def main():
    models = {
        'Fusion': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_fusion_v5/epoch_20.pth',
            'work_dir': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/eval_results/fusion_v5'
        },
        'LiDAR-only': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-lidar-only.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_lidar_only_v5/epoch_20.pth',
            'work_dir': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/eval_results/lidar_only_v5'
        },
        'mmWave-only': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_radar_only_v5/epoch_20.pth',
            'work_dir': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/eval_results/radar_only_v5'
        }
    }
    
    all_results = {}
    for model_name, model_cfg in models.items():
        print(f"\n{'='*60}")
        print(f"评估模型: {model_name}")
        print(f"{'='*60}")
        
        try:
            Path(model_cfg['work_dir']).mkdir(parents=True, exist_ok=True)
            results = evaluate_model(
                model_cfg['config'],
                model_cfg['checkpoint'],
                model_cfg['work_dir']
            )
            all_results[model_name] = results
            print(f"  ✅ {model_name} 评估完成!")
            print(f"  结果: {results}")
        except Exception as e:
            print(f"  ❌ {model_name} 评估失败: {e}")
            import traceback
            traceback.print_exc()
            all_results[model_name] = None
    
    # 保存结果
    with open('/tmp/eval_results_v5.pkl', 'wb') as f:
        pickle.dump(all_results, f)
    
    # 打印结果汇总
    print(f"\n{'='*70}")
    print("                     评估结果汇总")
    print(f"{'='*70}")
    for model_name, results in all_results.items():
        print(f"\n--- {model_name} ---")
        if results is not None:
            for k, v in results.items():
                if isinstance(v, (int, float)):
                    print(f"  {k}: {v:.4f}")
                elif isinstance(v, dict):
                    print(f"  {k}:")
                    for kk, vv in v.items():
                        if isinstance(vv, (int, float)):
                            print(f"    {kk}: {vv:.4f}")
                        else:
                            print(f"    {kk}: {vv}")
                else:
                    print(f"  {k}: {v}")
        else:
            print("  评估失败")

if __name__ == '__main__':
    main()
