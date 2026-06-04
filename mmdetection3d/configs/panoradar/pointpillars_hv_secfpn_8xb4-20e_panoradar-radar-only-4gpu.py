_base_ = ['./pointpillars_hv_secfpn_8xb4-20e_panoradar-radar-only.py']

# 多GPU训练配置 - mmWave Only
# 4 GPU, 每GPU batch_size=4, 总batch_size=16
# 学习率线性缩放: 0.001 * (16/4) = 0.004

lr = 0.004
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
