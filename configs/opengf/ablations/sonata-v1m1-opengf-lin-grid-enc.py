"""
Frozen official indoor Sonata release (ckpt/sonata/pretrain-sonata-v1m1-0-base.pth) linear probing
on OpenGF ground filtering (Tab. A.1 of the MALiBU3D paper).

Probe input: encoder multi-scale features (enc_mode=True, 1232 channels) of the indoor PT-v3m2
backbone (in_channels=9: coord, color, normal; stride 2). Coordinates are divided by 10 to approach
indoor scene scale and the grid keeps the indoor pretraining size (0.02). OpenGF has no usable RGB
nor normals: both are zero-filled; intensity is not used.

GridProbe: 12 linear probes (CE + Lovasz, AdamW, wd=0, OneCycleLR, lr from 1e-4 to 5e-1) share one
frozen-backbone forward; tools/sweep_then_seeds.py then re-trains the probe with the best validation
mIoU with 10 seeds. Splits and outlier handling as in the other OpenGF configs (outliers merged into
Non-ground for train/val, test on region T1); Mix3D is off.
"""

_base_ = ["../../_base_/default_runtime.py"]

num_classes = 2
ignore_index = 2  # unreachable after RemapSegment merges raw label 2 into 1
grid_size = 0.02
coord_scale = (
    1 / 10
)  # aerial coords scaled toward indoor scene size; grid_size stays the indoor 0.02
point_max = 102400

num_gpu = 1
epoch = 50  # OpenGF has ~5x more train tiles than DALES (400 epochs): similar iteration count
eval_epoch = 10
patch_size = 1024

test_single_fragment = True

batch_size_per_gpu = 24
batch_size = batch_size_per_gpu * num_gpu
batch_size_val = 1
batch_size_test = 1
num_worker = 24 * num_gpu
num_worker_test = 2
mix_prob = 0
empty_cache = False
enable_amp = True

dataset_type = "OpenGFDataset"
data_root = "data/opengf"

weight = "ckpt/sonata/pretrain-sonata-v1m1-0-base.pth"

wandb_project = "malibu3d_opengf"

hooks = [
    dict(
        type="CheckpointLoader",
        keywords="module.student.backbone",
        replacement="module.backbone",
    ),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter", log_interval=10),
    dict(type="GridProbeEvaluator"),
    dict(type="GridProbeCheckpointSaver"),
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="GridProbeWinnerSelector", skip_test=True),
]

feat_keys = ["coord", "color", "normal"]

names = [
    "Ground",
    "Non-ground",
]

backbone_out_channels = 1232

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
    f"Sonata-v1m1 indoor GridProbe OpenGF HF pretrain, "
    f"enc {backbone_out_channels}ch, coord/10, {len(probes)} probes, epoch={epoch}"
)

model = dict(
    type="GridProbeSegmentorV2",
    probes=probes,
    num_classes=num_classes,
    ignore_index=ignore_index,
    target_key="segment",
    backbone_out_channels=backbone_out_channels,
    backbone=dict(
        type="PT-v3m2",
        in_channels=9,  # coord(3) + color(3, zero) + normal(3, zero)
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(48, 96, 192, 384, 512),
        enc_num_head=(3, 6, 12, 24, 32),
        enc_patch_size=(patch_size, patch_size, patch_size, patch_size, patch_size),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        traceable=False,
        mask_token=False,
        enc_mode=True,
        freeze_encoder=False,
    ),
    freeze_backbone=True,
)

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
            ),  # Qin et al. CVPRW 2021 §4.4: merge outliers into NG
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
            dict(type="FixedScaleCoord", scale=coord_scale),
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
            dict(type="FillMissingFeat", feat_key="normal", feat_dim=3),
            dict(type="ToTensor"),
            dict(type="Update", keys_dict={"grid_size": grid_size}),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "grid_size"),
                feat_keys=feat_keys,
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
            ),  # Qin et al. CVPRW 2021 §4.4: merge outliers into NG
            dict(type="CenterShift", apply_z=True),
            dict(type="Z_MinShift"),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(type="FixedScaleCoord", scale=coord_scale),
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
            dict(type="FillMissingFeat", feat_key="normal", feat_dim=3),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
                feat_keys=feat_keys,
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
            ),  # Qin et al. CVPRW 2021 §4.5: outliers deleted (none in T1)
            dict(type="CenterShift", apply_z=True),
            dict(type="Z_MinShift"),
            dict(type="FixedScaleCoord", scale=coord_scale),
            dict(type="FillMissingFeat", feat_key="color", feat_dim=3),
            dict(type="FillMissingFeat", feat_key="normal", feat_dim=3),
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
