"""
Frozen Volt-S (MALiBU3D multitask checkpoint, ckpt/volt-s/model.pth: EMA weights of
configs/malibu3d/multi-volt-s-v1m0-malibu3d.py, 0.3 m voxels, 5x5x5 patches = 1.5 m, distilled from
the SpUNet) linear probing on ECLAIR.

Probe input (512 ch): decoder output (128, one vector per 0.3 m voxel) concatenated with the token
of the last transformer block (384, one per 1.5 m patch, copied to its voxels); both broadcast to
the 0.1 m input voxels. Volt has no hierarchical encoder, so there is no exact analogue of the
encoder multi-scale protocol of the other backbones (Tab. 3).

Everything else (12-lr GridProbe, losses, transforms, batch, epochs, hooks) is inherited from the
SpUNet probe config, then tools/sweep_then_seeds.py (grid -> 10 seeds), as for the other backbones.
AMP stays on: Volt's attention is flash-attn (fp16/bf16 only).
"""

_base_ = ["./spunet-v1m0-eclair-lin-grid-enc.py"]

weight = "ckpt/volt-s/model.pth"
enable_amp = True

probe_features = ("dec", 12)
backbone_out_channels = 128 + 384

model = dict(
    backbone_out_channels=backbone_out_channels,
    backbone=dict(
        _delete_=True,
        type="Volt",
        in_channels=7,  # coord (3) + color (3, absent: learned fill value) + strength (1)
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        init_values=None,
        qk_norm=True,
        drop_path=0.3,  # inactive: frozen backbone is pinned to eval()
        stride=5,
        kernel_size=5,
        increase_drop_path=True,
        up_mlp_dim=128,
        grid_pool=3,
        sparse_patches=True,
        probe_features=probe_features,
    ),
)


wandb_run_name = f"Volt-S GridProbe ECLAIR decoder + last-block token {backbone_out_channels}ch, 12 probes"
