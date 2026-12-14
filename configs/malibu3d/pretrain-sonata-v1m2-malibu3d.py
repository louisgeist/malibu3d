"""
Sonata (Sonata-v1m2) self-supervised pretraining of a PT-v3m2 encoder on the MALiBU3D train
split, with coord + color + intensity inputs. 150k iterations (150 epochs of 1000 steps), global
batch 96 (4 per GPU on 24 GPUs), bf16 AMP. The matching radius and mask sizes are rescaled from
the upstream Sonata defaults to the coarser 0.1 m grid (see below). No online validation: saved
checkpoints are evaluated with the linear probes in probe/.
Inputs follow the supervised MALiBU3D models: coord features scaled by 0.01, z measured from the
lowest point of the tile (Z_MinShift + a random offset), and learned fill values for the RGB /
intensity removed by the scene-level modality dropout (stored at the model root, loaded by the
probe and fine-tuning configs).
Released checkpoint (epoch 140): ckpt/sonata-pretrained/model.pth (see docs/checkpoints.md).
"""

_base_ = ["../_base_/default_runtime.py"]

# -----------------------------------------------------------------------------
# Run-level settings
# -----------------------------------------------------------------------------
# 24 GPUs (3 nodes x 8 A100), 4 samples per GPU.
num_gpu = 24
batch_size_per_gpu = 4
batch_size = batch_size_per_gpu * num_gpu  # 96
num_worker = 8 * num_gpu
mix_prob = 0
clip_grad = 3.0
# Skip the optimizer/scheduler step when the global grad L2 norm is NaN/Inf.
skip_nan_grad = True
# Logs the global grad norm and weight-update norm every step (to spot divergence).
log_grad_norm_every_step = True
empty_cache = False
enable_amp = True
amp_dtype = "bfloat16"
find_unused_parameters = False
grid_size = 0.1
stride = (3, 3, 3, 3)
max_size = 65_536  # max points per view (MultiViewGenerator); bounds the GPU memory

# Features: same scaling and learned masked-modality values as the supervised models.
coord_feat_scale = 0.01
learned_masked_feat = True

# match_max_r must scale with the point spacing at the matching level (grid_size
# after up_cast_level=2 pooling stages), not be an absolute distance. Upstream Sonata
# uses 0.32 m with a 0.02 m grid and stride 2 (0.08 m voxels, a 4x margin). With a
# 0.1 m grid and stride 3 (0.9 m voxels), 0.32 m is smaller than a voxel: no point
# gets matched on sparse tiles and the loss becomes NaN. Keep upstream's 4x margin.
match_max_r_factor = 4
match_max_r = match_max_r_factor * grid_size * stride[0] * stride[1]

# Sonata's generate_mask (pointcept/models/sonata/sonata_v1m2_uni_teacher_head.py)
# buckets points by (coord - min_coord) // mask_size, so mask_size and mask_jitter
# are in meters. The upstream values (0.1 / 0.4 / 0.01, for a 0.02 m grid) would span
# 5x fewer voxels on a 0.1 m grid and degenerate toward single-point masks: scale
# them by grid_size / 0.02 so mask patches cover as many voxels as upstream.
grid_size_factor = grid_size / 0.02  # 0.02 is the upstream Sonata grid_size
mask_size_start = 0.1 * grid_size_factor
mask_size_base = 0.4 * grid_size_factor
mask_jitter = 0.01 * grid_size_factor

# Iter-limited schedule (1 trainer epoch = 1000 optimizer steps)
total_iters = 150_000
iter_per_epoch = 1000

# No online validation (evaluate checkpoints with the probe/ configs); eval_every is
# also the checkpoint save frequency in epochs (CheckpointSaver below).
evaluate = False
eval_every = 1

wandb_project = "malibu3d"
wandb_run_name = (
    f"Sonata-v1m2 pretrain MALiBU3D | bs={batch_size} | grid={grid_size} | "
    f"iters={total_iters}"
)

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
model = dict(
    type="Sonata-v1m2",
    backbone=dict(
        type="PT-v3m2",
        in_channels=7,  # coord(3) + color(3) + strength(1)
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=stride,
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(48, 96, 192, 384, 512),
        enc_num_head=(3, 6, 12, 24, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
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
        traceable=True,
        enc_mode=True,
        mask_token=True,
    ),
    teacher_custom=dict(
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
    ),
    head_in_channels=1088,
    head_hidden_channels=4096,
    head_embed_channels=256,
    head_num_prototypes=4096,
    num_global_view=2,
    num_local_view=4,
    mask_size_start=mask_size_start,
    mask_size_base=mask_size_base,
    mask_size_warmup_ratio=0.05,
    mask_ratio_start=0.3,
    mask_ratio_base=0.7,
    mask_ratio_warmup_ratio=0.05,
    mask_jitter=mask_jitter,
    teacher_temp_start=0.04,
    teacher_temp_base=0.07,
    teacher_temp_warmup_ratio=0.05,
    student_temp=0.1,
    mask_loss_weight=2 / 8,
    roll_mask_loss_weight=2 / 8,
    unmask_loss_weight=4 / 8,
    momentum_base=0.994,
    momentum_final=1,
    match_max_k=8,
    match_max_r=match_max_r,
    up_cast_level=2,
    feature_mask_values=dict(
        enable=learned_masked_feat,
        masked_feat_keys=["color", "strength"],
    ),
)

# -----------------------------------------------------------------------------
# Optimizer / scheduler
# -----------------------------------------------------------------------------
# Half the upstream Sonata default (0.004): at 0.004 with batch 96, 3 of 4 MALiBU3D pretrainings
# went NaN shortly after the warmup (iters 4-8k) and the 4th collapsed there before recovering.
base_lr = 0.002
lr_decay = 0.9  # layer-wise lr decay

base_wd = 0.04
final_wd = 0.2

dec_depths = model["backbone"]["enc_depths"]
param_dicts = [
    dict(
        keyword=f"enc{e}.block{b}.",
        lr=base_lr * lr_decay ** (sum(dec_depths) - sum(dec_depths[:e]) - b - 1),
    )
    for e in range(len(dec_depths))
    for b in range(dec_depths[e])
]
del dec_depths

optimizer = dict(type="AdamW", lr=base_lr, weight_decay=base_wd)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[base_lr] + [g["lr"] for g in param_dicts],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
dataset_type = "MALiBU3DDataset"
data_root = "data/malibu3d"
csv_manifest = "data/malibu3d/tiles.csv"
min_points = {"train": 1000}

transform = [
    # Vertical registration of the whole tile, as in the supervised models: lowest point at
    # z = 0 plus one random offset. The views below recenter x, y only.
    dict(type="CenterShift", apply_z=True),
    dict(type="Z_MinShift"),
    dict(type="Z_RandomOffset"),
    dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train"),
    dict(type="Copy", keys_dict={"coord": "origin_coord"}),
    # All-False color / strength masks, so that every view carries them: the local views are
    # cut from the tile without the (global) modality dropout below.
    dict(
        type="RandomDropColor",
        drop_ratio=0.0,
        drop_application_ratio=0.0,
        keep_mask=True,
    ),
    dict(
        type="RandomDropStrength",
        drop_ratio=0.0,
        drop_application_ratio=0.0,
        keep_mask=True,
    ),
    dict(
        type="MultiViewGenerator",
        view_keys=(
            "coord",
            "origin_coord",
            "color",
            "strength",
            "color_mask",
            "strength_mask",
        ),
        global_view_num=2,
        global_view_scale=(0.4, 1.0),
        local_view_num=4,
        local_view_scale=(0.1, 0.4),
        global_shared_transform=[
            dict(
                type="RandomColorJitter",
                brightness=0.4,
                contrast=0.4,
                saturation=0.2,
                hue=0.02,
                p=0.8,
            ),
            dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
            dict(type="NormalizeColor"),
            # Scene-level modality dropout (shared by both global views): robustness
            # when transferring to datasets missing color and/or strength. The dropped
            # values are replaced by the learned fill values (keep_mask).
            dict(
                type="RandomDropColor",
                drop_ratio=1.0,
                drop_application_ratio=0.2,
                keep_mask=True,
            ),
            dict(
                type="RandomDropStrength",
                drop_ratio=1.0,
                drop_application_ratio=0.2,
                keep_mask=True,
            ),
        ],
        global_transform=[
            dict(type="CenterShift", apply_z=False),
            dict(type="RandomScale", scale=[0.9, 1.1]),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.8),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.8),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
        ],
        local_transform=[
            dict(type="CenterShift", apply_z=False),
            dict(type="RandomScale", scale=[0.9, 1.1]),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.8),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.8),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
            dict(
                type="RandomColorJitter",
                brightness=0.4,
                contrast=0.4,
                saturation=0.2,
                hue=0.02,
                p=0.8,
            ),
            dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
            dict(type="NormalizeColor"),
        ],
        max_size=max_size,
    ),
    dict(type="ToTensor"),
    dict(type="Update", keys_dict={"grid_size": grid_size}),
    dict(
        type="Collect",
        keys=(
            "global_origin_coord",
            "global_coord",
            "global_color",
            "global_strength",
            "global_offset",
            "local_origin_coord",
            "local_coord",
            "local_color",
            "local_strength",
            "local_offset",
            "grid_size",
            "name",
        ),
        offset_keys_dict=dict(),
        global_feat_keys=("global_coord", "global_color", "global_strength"),
        local_feat_keys=("local_coord", "local_color", "local_strength"),
        feat_scales=dict(global_coord=coord_feat_scale, local_coord=coord_feat_scale),
    ),
]

data = dict(
    train=dict(
        type=dataset_type,
        split="train",
        data_root=data_root,
        csv_manifest=csv_manifest,
        min_points=min_points,
        transform=transform,
        test_mode=False,
        loop=1,
    )
)

# Optional probe of every probe_save_freq-th checkpoint, launched in the background without
# blocking the pretraining (PeriodicProbeHook). The command decides where the probe runs; it
# is formatted with {weight}, {epoch}, {iter}, {probe_dir} and {save_path}. Results:
# save_path/probes/epoch_N/ and save_path/probes/summary.csv. For instance, as a local process
# (prefix the command with CUDA_VISIBLE_DEVICES=<id> to put the probe on a GPU the pretraining
# does not use):
#   probe_command = (
#       "python tools/train.py --config-file configs/malibu3d/probe/sonata-v1m2-malibu3d-lin.py "
#       "--num-gpus 1 --options weight={weight} save_path={probe_dir}"
#   )
# or as a cluster job: probe_command = "sbatch probe_job.sh {weight} {probe_dir}".
# Both can be set at launch: --options probe_command="..." probe_save_freq=5 (a command with
# commas must be written here instead: --options reads them as list separators).
probe_command = None
probe_save_freq = 10

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="WeightDecaySchedular", base_value=base_wd, final_value=final_wd),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter", log_interval=1),
    dict(type="CheckpointSaver", save_freq=eval_every),
    # Reads probe_command, probe_save_freq and iter_per_epoch from this config.
    dict(type="PeriodicProbeHook"),
]
