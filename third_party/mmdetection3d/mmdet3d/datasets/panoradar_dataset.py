# Copyright (c) OpenMMLab. All rights reserved.
from typing import Callable, List, Union

import numpy as np

from mmdet3d.registry import DATASETS
from mmdet3d.structures import LiDARInstance3DBoxes

from .det3d_dataset import Det3DDataset


@DATASETS.register_module()
class PanoRadarDataset(Det3DDataset):
    """Minimal LiDAR-style dataset wrapper for fused PanoRadar point clouds.

    The current fusion samples are stored as ``[x, y, z, feature, sensor_id]``
    under a shared radar-aligned frame, but they are compatible with the
    LiDAR box convention used by MMDetection3D:
    x forward, y left, z up, yaw around z.
    """

    METAINFO = {
        'classes': ('person', 'non-person'),
        'palette': [(46, 125, 50), (230, 81, 0)],
    }

    def __init__(self,
                 data_root: str,
                 ann_file: str,
                 pipeline: List[Union[dict, Callable]] = [],
                 modality: dict = dict(use_lidar=True, use_camera=False),
                 box_type_3d: str = 'LiDAR',
                 filter_empty_gt: bool = False,
                 test_mode: bool = False,
                 **kwargs) -> None:
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            modality=modality,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode,
            **kwargs)

    def parse_ann_info(self, info: dict) -> dict:
        """Convert pseudo boxes to ``LiDARInstance3DBoxes``.

        The pseudo box generator stores boxes at geometric centers, so we use
        origin ``(0.5, 0.5, 0.5)`` when wrapping them for MMDetection3D.
        """
        ann_info = super().parse_ann_info(info)
        if ann_info is None:
            empty_boxes = LiDARInstance3DBoxes(
                np.zeros((0, 7), dtype=np.float32),
                box_dim=7,
                origin=(0.5, 0.5, 0.5)).convert_to(self.box_mode_3d)
            return dict(
                gt_bboxes_3d=empty_boxes,
                gt_labels_3d=np.zeros(0, dtype=np.int64))

        gt_bboxes_3d = LiDARInstance3DBoxes(
            ann_info['gt_bboxes_3d'],
            box_dim=ann_info['gt_bboxes_3d'].shape[-1],
            origin=(0.5, 0.5, 0.5)).convert_to(self.box_mode_3d)

        return dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=ann_info['gt_labels_3d'])
