from pathlib import Path

_base_ = ['../../third_party/mmdetection3d/configs/_base_/default_runtime.py']

custom_imports = dict(
    imports=['mmdet3d.datasets.panoradar_dataset'],
    allow_failed_imports=False)

dataset_root = str(Path(__file__).resolve().parents[2])
train_ann_file = 'artifacts/mmdet3d_infos_pseudo_strict_v5/panoradar_concat_infos_train.pkl'
val_ann_file = 'artifacts/mmdet3d_infos_pseudo_strict_v5/panoradar_concat_infos_val.pkl'
class_names = ['person', 'non-person']
metainfo = dict(classes=class_names, box_type_3d='LiDAR')
backend_args = None

point_cloud_range = [0, -8.32, -2, 12.8, 8.32, 4]
voxel_size = [0.16, 0.16, 6.0]

model = dict(
    type='VoxelNet',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        voxel=True,
        voxel_layer=dict(
            max_num_points=32,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=(12000, 16000))),
    voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=5,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range),
    middle_encoder=dict(
        type='PointPillarsScatter',
        in_channels=64,
        output_shape=[104, 80]),
    backbone=dict(
        type='SECOND',
        in_channels=64,
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256]),
    neck=dict(
        type='SECONDFPN',
        in_channels=[64, 128, 256],
        upsample_strides=[1, 2, 4],
        out_channels=[128, 128, 128]),
    bbox_head=dict(
        type='Anchor3DHead',
        num_classes=2,
        in_channels=384,
        feat_channels=384,
        use_direction_classifier=True,
        assign_per_class=True,
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',
            ranges=[
                [0, -8.32, -0.11, 12.8, 8.32, -0.11],
                [0, -8.32, -0.50, 12.8, 8.32, -0.50],
            ],
            sizes=[
                [0.64, 0.33, 1.31],
                [1.33, 0.48, 0.63],
            ],
            rotations=[0, 1.57],
            reshape_out=False),
        diff_rad_by_sin=True,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.SmoothL1Loss',
            beta=1.0 / 9.0,
            loss_weight=2.0),
        loss_dir=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.2)),
    train_cfg=dict(
        assigner=[
            dict(
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                pos_iou_thr=0.5,
                neg_iou_thr=0.35,
                min_pos_iou=0.35,
                ignore_iof_thr=-1),
            dict(
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                pos_iou_thr=0.45,
                neg_iou_thr=0.30,
                min_pos_iou=0.30,
                ignore_iof_thr=-1),
        ],
        allowed_border=0,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        use_rotate_nms=True,
        nms_across_levels=False,
        nms_thr=0.01,
        score_thr=0.05,
        min_bbox_size=0,
        nms_pre=100,
        max_num=50))

train_pipeline = [
    dict(
        type='LoadNpyPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        backend_args=backend_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
    dict(
        type='GlobalRotScaleTrans',
        rot_range=[-0.39269908, 0.39269908],
        scale_ratio_range=[0.98, 1.02],
        translation_std=[0.0, 0.0, 0.0]),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=['points', 'gt_labels_3d', 'gt_bboxes_3d'])
]

test_pipeline = [
    dict(
        type='LoadNpyPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        backend_args=backend_args),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='GlobalRotScaleTrans',
                rot_range=[0, 0],
                scale_ratio_range=[1.0, 1.0],
                translation_std=[0, 0, 0]),
            dict(type='RandomFlip3D'),
            dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
        ]),
    dict(type='Pack3DDetInputs', keys=['points'])
]

train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='PanoRadarDataset',
        data_root=dataset_root,
        ann_file=train_ann_file,
        data_prefix=dict(pts=''),
        pipeline=train_pipeline,
        metainfo=metainfo,
        modality=dict(use_lidar=True, use_camera=False),
        box_type_3d='LiDAR',
        filter_empty_gt=False,
        test_mode=False))

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="PanoRadarDataset",
        data_root=dataset_root,
        ann_file=val_ann_file,
        data_prefix=dict(pts=""),
        pipeline=test_pipeline,
        metainfo=metainfo,
        modality=dict(use_lidar=True, use_camera=False),
        box_type_3d="LiDAR",
        filter_empty_gt=False,
        test_mode=True))
test_dataloader = None

val_evaluator = dict(type="IndoorMetric")
val_cfg = dict(type="ValLoop")
test_evaluator = None

lr = 0.001
max_epochs = 20
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2))
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=max_epochs * 0.4,
        eta_min=lr * 10,
        begin=0,
        end=max_epochs * 0.4,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingLR',
        T_max=max_epochs * 0.6,
        eta_min=lr * 1e-2,
        begin=max_epochs * 0.4,
        end=max_epochs,
        by_epoch=True,
        convert_to_iter_based=True),
]

train_cfg = dict(by_epoch=True, max_epochs=max_epochs, val_interval=max_epochs + 1)
test_cfg = None

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=5),
    logger=dict(type='LoggerHook', interval=20))

visualizer = None

auto_scale_lr = dict(enable=False, base_batch_size=16)

# 测试配置
test_dataloader = val_dataloader
test_cfg = dict(type='TestLoop')
test_evaluator = val_evaluator
