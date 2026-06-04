#!/usr/bin/env python3
"""简单的推理脚本，获取预测结果"""

import sys
sys.path.insert(0, '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d')

import torch
import numpy as np
from pathlib import Path
from mmengine.config import Config
from mmengine.runner import Runner
import pickle
import json

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def run_inference(config_path, checkpoint_path):
    """运行推理并返回结果"""
    print(f"加载配置: {config_path}")
    cfg = Config.fromfile(config_path)
    
    cfg.load_from = checkpoint_path
    cfg.work_dir = '/tmp/inference_temp'
    
    print(f"加载模型: {checkpoint_path}")
    runner = Runner.from_cfg(cfg)
    
    print("运行推理...")
    # 获取测试数据加载器
    test_dataloader = runner.test_dataloader
    
    # 运行推理
    results = []
    model = runner.model
    model.eval()
    
    with torch.no_grad():
        for i, data_batch in enumerate(test_dataloader):
            if i >= 10:  # 只测试前10个样本
                break
            
            # 移动数据到GPU
            if torch.cuda.is_available():
                for key, value in data_batch.items():
                    if isinstance(value, torch.Tensor):
                        data_batch[key] = value.cuda()
                    elif isinstance(value, list):
                        data_batch[key] = [v.cuda() if isinstance(v, torch.Tensor) else v for v in value]
                    elif isinstance(value, dict):
                        for k, v in value.items():
                            if isinstance(v, torch.Tensor):
                                data_batch[key][k] = v.cuda()
            
            # 前向传播
            try:
                outputs = model.test_step(data_batch)
                results.append(outputs)
                print(f"样本 {i}: 推理成功")
            except Exception as e:
                print(f"样本 {i}: 推理失败 - {e}")
                results.append(None)
    
    return results

def main():
    # 模型配置
    models = {
        'Fusion': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-fusion.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_fusion_v4_4gpu/epoch_20.pth'
        },
        'LiDAR-only': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-lidar-only.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_lidar_only_v4/epoch_20.pth'
        },
        'mmWave-only': {
            'config': '/home/hu-jing-chen-xi/L-M-Fusion/mmdetection3d/configs/panoradar/pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py',
            'checkpoint': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_radar_only_v4/epoch_20.pth'
        }
    }
    
    # 加载验证集
    val_info = load_pkl('/home/hu-jing-chen-xi/L-M-Fusion/artifacts/mmdet3d_infos_pseudo_strict_v4/panoradar_concat_infos_val.pkl')
    print(f"验证集样本数: {len(val_info['data_list'])}")
    
    # 运行每个模型的推理
    all_results = {}
    for model_name, model_cfg in models.items():
        print(f"\n{'='*60}")
        print(f"推理模型: {model_name}")
        print(f"{'='*60}")
        
        try:
            results = run_inference(
                model_cfg['config'],
                model_cfg['checkpoint']
            )
            all_results[model_name] = results
            print(f"{model_name} 推理完成!")
        except Exception as e:
            print(f"{model_name} 推理失败: {e}")
            import traceback
            traceback.print_exc()
    
    # 保存结果
    with open('/tmp/inference_results.pkl', 'wb') as f:
        pickle.dump(all_results, f)
    
    print(f"\n结果已保存到: /tmp/inference_results.pkl")

if __name__ == '__main__':
    main()
