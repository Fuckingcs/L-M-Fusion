_base_ = ['./pointpillars_hv_secfpn_8xb4-20e_panoradar-base.py']

train_pipeline = [
    dict(
        type='LoadNpyPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        backend_args=_base_.backend_args),
    dict(type='FilterPointsBySensorId', sensor_ids=[1]),
    dict(
        type='EnsureMinNumPoints',
        min_num_points=1,
        point_template=[0.5, 0.0, 0.0, 0.0, 1.0]),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
    dict(
        type='GlobalRotScaleTrans',
        rot_range=[-0.39269908, 0.39269908],
        scale_ratio_range=[0.98, 1.02],
        translation_std=[0.0, 0.0, 0.0]),
    dict(type='PointsRangeFilter', point_cloud_range=_base_.point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=_base_.point_cloud_range),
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
        backend_args=_base_.backend_args),
    dict(type='FilterPointsBySensorId', sensor_ids=[1]),
    dict(
        type='EnsureMinNumPoints',
        min_num_points=1,
        point_template=[0.5, 0.0, 0.0, 0.0, 1.0]),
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
            dict(
                type='PointsRangeFilter',
                point_cloud_range=_base_.point_cloud_range),
        ]),
    dict(type='Pack3DDetInputs', keys=['points'])
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
