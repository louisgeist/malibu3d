"""
Frozen KPConvX (MALiBU3D multitask checkpoint, ckpt/kpconvx/model.pth) linear probing on OpenGF
ground filtering (Ground / Non-ground).

Probe input: encoder multi-scale features (enc_mode=True): the 5 encoder stages, gathered back to
the input points through the pooling indices and concatenated (928 channels). Default probing
protocol (Tab. 3 of the MALiBU3D paper).

GridProbe: 12 linear probes (CE + Lovasz, AdamW, wd=0, OneCycleLR, lr from 1e-4 to 5e-1) share one
frozen-backbone forward; tools/sweep_then_seeds.py then re-trains the probe with the best validation
mIoU with 10 seeds. drop_path_rate=0 removes the (parameter-free) stochastic-depth layers.
point_max=60000 (100000 for KPConvX on the other datasets): OpenGF is sparser than DALES after the
0.1 m grid, and a 60000-point crop gives about as many points as a 102400-point DALES crop after the
first two poolings.

OpenGF has no usable RGB: color is replaced by the checkpoint's learned mask value; raw intensity is
scaled by 1/60000. Mix3D is off (mix_prob=0) for all OpenGF configs. Outlier points (raw label 2)
are merged into Non-ground for training and validation (Qin et al., CVPRW 2021, Sec. 4.4); the test
split is region T1 ("Test I", Sec. 4.5), which has no outlier points. For Test II, set
include_names="T2" (DropSegmentClass: without outliers, RemapSegment: with outliers). skip_test=True
leaves testing to the seed phase.
"""

_base_ = ["../_base_/default_runtime.py"]

num_classes = 2
ignore_index = 2  # unreachable after RemapSegment merges raw label 2 into 1
grid_size = 0.1
point_max = (
    60000  # sparser than DALES: matches a 102400-point DALES crop after two poolings
)
coord_feat_scale = 0.01  # as in the MALiBU3D training of the backbone
strength_feat_scale = (
    1 / 60000
)  # OpenGF raw intensity → MALiBU3D [0,1] convention (DALES-like range)
kp_radius = 3.2
kp_sigma = kp_radius
radius_scaling = 3.0

num_gpu = 1
epoch = 50  # OpenGF has ~5x more train tiles than DALES (400 epochs): similar iteration count
eval_epoch = 10

test_single_fragment = True

# misc custom setting
batch_size_per_gpu = 24
batch_size = batch_size_per_gpu * num_gpu
batch_size_val = 1
batch_size_test = 1
num_worker = 8 * num_gpu
num_worker_test = 2
mix_prob = 0  # Mix3D off, as in every OpenGF config
empty_cache = False
enable_amp = True

# dataset settings
dataset_type = "OpenGFDataset"
data_root = "data/opengf"

weight = "ckpt/kpconvx/model.pth"

wandb_project = "malibu3d_opengf"

# Hooks. Order matters: GridProbeEvaluator before the checkpoint savers, and
# GridProbeWinnerSelector last (frees the per-probe optimizers, picks the best probe
# on validation and tests it unless skip_test=True). PreciseEvaluator is not used:
# it does not select a probe.
hooks = [
    dict(
        type="CheckpointLoader",
        exclude_keys=("seg_heads", "reg_heads", "pixel_seg_heads"),
    ),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter", log_interval=10),
    dict(type="GridProbeEvaluator"),
    dict(type="GridProbeCheckpointSaver"),
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="GridProbeWinnerSelector", skip_test=True),
]

feat_keys = ["coord", "color", "strength"]

names = [
    "Ground",
    "Non-ground",
]

# Encoder levels (enc_mode) as captured: with grid_pool=True the last block of each stage
# already has the next stage's width, so these are not the nominal per-stage widths.
enc_channels = (96, 128, 192, 256, 256)
backbone_out_channels = sum(enc_channels)

# Grid-search probes — ce_lovasz, AdamW/wd0/OneCycleLR warmup5%, lr sweep only (12 probes).
_criteria = [
    dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=ignore_index),
    dict(
        type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=ignore_index
    ),
]
_lrs = {
    "1e-4": 1e-4,
    "2e-4": 2e-4,
    "5e-4": 5e-4,
    "1e-3": 1e-3,
    "2e-3": 2e-3,
    "5e-3": 5e-3,
    "1e-2": 1e-2,
    "2e-2": 2e-2,
    "5e-2": 5e-2,
    "1e-1": 1e-1,
    "2e-1": 2e-1,
    "5e-1": 5e-1,
}

probes = {
    f"ce_lovasz_lr{lr_name}": dict(
        criteria=_criteria,
        optimizer=dict(type="AdamW", lr=lr, weight_decay=0.0),
        scheduler=dict(
            type="OneCycleLR",
            max_lr=lr,
            pct_start=0.05,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=1000.0,
        ),
        grad_clip=3.0,
    )
    for lr_name, lr in _lrs.items()
}
del _criteria, _lrs

wandb_run_name = (
    f"KPConvX GridProbe OpenGF encoder multiscale "
    f"{backbone_out_channels}ch, {len(probes)} probes, epoch={epoch}, point_max={point_max}"
)

# model settings
model = dict(
    type="GridProbeSegmentorV2",
    probes=probes,
    num_classes=num_classes,
    ignore_index=ignore_index,
    target_key="segment",
    backbone_out_channels=backbone_out_channels,
    backbone=dict(
        type="kpconvx_base",
        input_channels=7,  # coord(3) + color(3, absent: learned fill value) + strength(1)
        num_classes=0,
        dim=3,
        task="cloud_segmentation",
        kp_mode="kpconvx",
        shell_sizes=(1, 14, 28),
        kp_radius=kp_radius,
        kp_aggregation="nearest",
        kp_influence="constant",
        kp_sigma=kp_sigma,
        share_kp=False,
        conv_groups=-1,
        inv_groups=8,
        inv_act="sigmoid",
        inv_grp_norm=True,
        kpx_upcut=False,
        subsample_size=grid_size,
        neighbor_limits=(12, 16, 20, 20, 20),
        layer_blocks=(3, 3, 9, 12, 3),
        init_channels=64,
        channel_scaling=1.414,
        radius_scaling=radius_scaling,
        decoder_layer=True,
        grid_pool=True,
        upsample_n=3,
        first_inv_layer=1,
        drop_path_rate=0,  # no stochastic depth on a frozen backbone (parameter-free, checkpoint-compatible)
        norm="batch",
        bn_momentum=0.1,
        smooth_labels=False,
        class_w=(),
        enc_mode=True,
    ),
    freeze_backbone=True,
    feature_mask_values=dict(
        enable=True,
        masked_feat_keys=["color", "strength"],
    ),
)

# trainer settings — GridProbeTrainer builds one optimizer/scheduler per probe
# (see probes above); no top-level optimizer/scheduler/param_dicts here.
train = dict(type="GridProbeTrainer")

data = dict(
    num_classes=num_classes,
    ignore_index=ignore_index,
    names=names,
    task_configs={
        name: dict(
            task_type="semantic",
            num_classes=num_classes,
            ignore_index=ignore_index,
            names=names,
        )
        for name in probes
    },
    train=dict(
        type=dataset_type,
        split="train",
        data_root=data_root,
        transform=[
            dict(
                type="RemapSegment", mapping={2: 1}
            ),  # Qin et al. CVPRW 2021 §4.4: merge outliers into NG (they participate in training)
            dict(type="CenterShift", apply_z=True),
            dict(type="Z_MinShift"),
            dict(type="Z_RandomOffset"),
            dict(
                type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.2
            ),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
            dict(type="RandomScale", scale=[0.9, 1.1]),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
            dict(
                type="GridSample",
                grid_size=grid_size,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
            ),
            dict(type="SphereCrop", point_max=point_max, mode="random"),
            dict(type="CenterShift", apply_z=False),
            dict(type="FillMissingFeat", feat_key="color", feat_dim=3),
            dict(type="ToTensor"),
            dict(type="Update", keys_dict={"grid_size": grid_size}),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "grid_size"),
                feat_keys=feat_keys,
                feat_scales=dict(coord=coord_feat_scale, strength=strength_feat_scale),
            ),
        ],
        test_mode=False,
    ),
    val=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        transform=[
            dict(
                type="RemapSegment", mapping={2: 1}
            ),  # Qin et al. CVPRW 2021 §4.4: merge outliers into NG (they participate in training)
            dict(type="CenterShift", apply_z=True),
            dict(type="Z_MinShift"),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(
                type="GridSample",
                grid_size=grid_size,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
                return_inverse=True,
            ),
            dict(type="CenterShift", apply_z=False),
            dict(type="FillMissingFeat", feat_key="color", feat_dim=3),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
                feat_keys=feat_keys,
                feat_scales=dict(coord=coord_feat_scale, strength=strength_feat_scale),
            ),
        ],
        test_mode=False,
    ),
    test=dict(
        type=dataset_type,
        split="test",
        data_root=data_root,
        include_names="T1",  # Test I, as in the paper (T1 has no outlier points)
        transform=[
            dict(
                type="DropSegmentClass", labels=[2]
            ),  # Qin et al. CVPRW 2021 §4.5: outliers deleted, not merged (none in T1)
            dict(type="CenterShift", apply_z=True),
            dict(type="Z_MinShift"),
            dict(type="FillMissingFeat", feat_key="color", feat_dim=3),
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(
                type="GridSample",
                grid_size=grid_size,
                hash_type="fnv",
                mode="test",
                return_grid_coord=True,
                test_single_fragment=test_single_fragment,
            ),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "index"),
                    optional_keys=("inverse",),  # for test_single_fragment broadcast
                    feat_keys=feat_keys,
                    feat_scales=dict(
                        coord=coord_feat_scale, strength=strength_feat_scale
                    ),
                ),
            ],
            aug_transform=[
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ]
            ],
        ),
    ),
)
