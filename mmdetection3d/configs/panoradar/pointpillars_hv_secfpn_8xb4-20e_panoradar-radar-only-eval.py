_base_ = ['./pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py']

# 启用验证
val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='PanoRadarDataset',
        data_root=_base_.dataset_root,
        ann_file=_base_.val_ann_file,
        data_prefix=dict(pts=''),
        pipeline=_base_.test_pipeline,
        metainfo=_base_.metainfo,
        modality=dict(use_lidar=True, use_camera=False),
        box_type_3d='LiDAR',
        filter_empty_gt=False,
        test_mode=True))

val_evaluator = dict(type='IndoorMetric')
