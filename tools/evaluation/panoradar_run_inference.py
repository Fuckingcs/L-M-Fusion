#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint

from mmdet3d.registry import DATASETS, MODELS


def convert_syncbn(config):
    if isinstance(config, dict):
        for key, value in config.items():
            if key == 'norm_cfg' and isinstance(value, dict) and 'type' in value:
                value['type'] = value['type'].replace('naiveSyncBN', 'BN')
            else:
                convert_syncbn(value)
    elif isinstance(config, list):
        for item in config:
            convert_syncbn(item)


def init_model_from_cfg(config_path: str, checkpoint_path: str, device: str):
    cfg = Config.fromfile(config_path)
    convert_syncbn(cfg.model)
    cfg.model.train_cfg = None
    init_default_scope(cfg.get('default_scope', 'mmdet3d'))
    model = MODELS.build(cfg.model)
    checkpoint = load_checkpoint(model, checkpoint_path, map_location='cpu')
    if 'dataset_meta' in checkpoint.get('meta', {}):
        model.dataset_meta = checkpoint['meta']['dataset_meta']
    else:
        model.dataset_meta = {'classes': cfg.class_names}
    model.cfg = cfg
    model.to(device)
    model.eval()
    return model, cfg


def build_infer_dataset(cfg: Config, split: str):
    ann_file = cfg.val_ann_file if split == 'val' else cfg.train_ann_file
    return DATASETS.build(
        dict(
            type='PanoRadarDataset',
            data_root=cfg.dataset_root,
            ann_file=ann_file,
            data_prefix=dict(pts=''),
            pipeline=cfg.test_pipeline,
            metainfo=cfg.metainfo,
            modality=dict(use_lidar=True, use_camera=False),
            box_type_3d='LiDAR',
            filter_empty_gt=False,
            test_mode=True))


def tensor_to_list(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return value.tolist()


def main():
    parser = argparse.ArgumentParser(description='Run PanoRadar MMDetection3D inference')
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--score-thr', type=float, default=0.15)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, cfg = init_model_from_cfg(args.config, args.checkpoint, args.device)
    dataset = build_infer_dataset(cfg, args.split)

    classes = list(cfg.class_names)
    summary = {
        'config': args.config,
        'checkpoint': args.checkpoint,
        'split': args.split,
        'limit': min(args.limit, len(dataset)),
        'score_thr': args.score_thr,
        'classes': classes,
        'samples': [],
        'num_predictions_total': 0,
    }

    for idx in range(min(args.limit, len(dataset))):
        data = dataset[idx]
        with torch.no_grad():
            result = model.test_step(pseudo_collate([data]))[0]

        pred = getattr(result, 'pred_instances_3d', None)
        if pred is None:
            pred = getattr(result, 'pts_pred_instances_3d', None)
        if pred is None:
            raise RuntimeError('No 3D prediction field found in model output.')

        scores = pred.scores_3d.detach().cpu()
        labels = pred.labels_3d.detach().cpu()
        boxes = pred.bboxes_3d.tensor.detach().cpu()
        keep = scores >= args.score_thr

        raw_info = dataset.get_data_info(idx)
        sample_record = {
            'sample_idx': raw_info['sample_idx'],
            'lidar_path': raw_info['lidar_path'],
            'num_predictions': int(keep.sum().item()),
            'predictions': [],
        }

        for box, score, label in zip(boxes[keep], scores[keep], labels[keep]):
            sample_record['predictions'].append({
                'label': int(label.item()),
                'label_name': classes[int(label.item())],
                'score': float(score.item()),
                'bbox_3d': tensor_to_list(box),
            })

        summary['num_predictions_total'] += sample_record['num_predictions']
        summary['samples'].append(sample_record)

        sample_out = out_dir / f'{raw_info["sample_idx"]}.json'
        sample_out.write_text(json.dumps(sample_record, indent=2), encoding='utf-8')

    summary['avg_predictions_per_sample'] = (
        summary['num_predictions_total'] / max(summary['limit'], 1))
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
