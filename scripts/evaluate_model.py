#!/usr/bin/env python3
"""评估模型在验证集上的性能"""

import pickle
import numpy as np
from pathlib import Path

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def compute_iou_3d(box1, box2):
    """计算两个3D框的IoU (简化版本，仅考虑BEV)"""
    # box format: [x, y, z, w, l, h, yaw]
    x1, y1 = box1[0], box1[1]
    x2, y2 = box2[0], box2[1]
    w1, l1 = box1[3], box1[4]
    w2, l2 = box2[3], box2[4]
    
    # 简化：使用中心点距离和尺寸比例
    dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
    avg_size = (w1 + l1 + w2 + l2) / 4
    
    if dist > avg_size * 2:
        return 0.0
    
    # 简化的IoU计算
    overlap = max(0, avg_size - dist)
    union = (w1*l1 + w2*l2) - overlap**2
    
    if union <= 0:
        return 0.0
    
    return overlap**2 / union

def evaluate_predictions(gt_instances, pred_instances, iou_threshold=0.5):
    """评估预测结果"""
    tp = 0
    fp = 0
    fn = 0
    
    matched_gt = set()
    
    for pred in pred_instances:
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(gt_instances):
            if gt_idx in matched_gt:
                continue
            
            # 检查类别匹配
            if pred.get('bbox_label_3d') != gt.get('bbox_label_3d'):
                continue
            
            iou = compute_iou_3d(pred['bbox_3d'], gt['bbox_3d'])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1
    
    fn = len(gt_instances) - len(matched_gt)
    
    return tp, fp, fn

def compute_ap(tp, fp, fn):
    """计算AP"""
    if tp + fp == 0:
        precision = 0
    else:
        precision = tp / (tp + fp)
    
    if tp + fn == 0:
        recall = 0
    else:
        recall = tp / (tp + fn)
    
    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    
    return precision, recall, f1

def main():
    # 加载验证集信息
    val_info_path = '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/mmdet3d_infos_pseudo_strict_v4/panoradar_concat_infos_val.pkl'
    val_data = load_pkl(val_info_path)
    
    print(f"验证集样本数: {len(val_data['data_list'])}")
    print(f"类别: {val_data['metainfo']['classes']}")
    
    # 统计GT
    total_gt_person = 0
    total_gt_non_person = 0
    for sample in val_data['data_list']:
        for inst in sample['instances']:
            if inst['bbox_label_3d'] == 0:
                total_gt_person += 1
            else:
                total_gt_non_person += 1
    
    print(f"\nGround Truth统计:")
    print(f"  Person: {total_gt_person}")
    print(f"  Non-person: {total_gt_non_person}")
    print(f"  总计: {total_gt_person + total_gt_non_person}")
    
    # 模型预测结果目录
    model_dirs = {
        'Fusion': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_fusion_v4_4gpu',
        'LiDAR-only': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_lidar_only_v4',
        'mmWave-only': '/home/hu-jing-chen-xi/L-M-Fusion/artifacts/work_dirs/pointpillars_panoradar_radar_only_v4',
    }
    
    print("\n" + "="*60)
    print("模型评估结果")
    print("="*60)
    
    for model_name, model_dir in model_dirs.items():
        print(f"\n--- {model_name} ---")
        print(f"模型路径: {model_dir}")
        
        # 检查模型文件
        model_path = Path(model_dir)
        if not model_path.exists():
            print("模型目录不存在")
            continue
        
        checkpoints = list(model_path.glob('epoch_*.pth'))
        print(f"可用checkpoint: {len(checkpoints)}")
        
        if checkpoints:
            latest = sorted(checkpoints)[-1]
            print(f"最新checkpoint: {latest.name}")

if __name__ == '__main__':
    main()
