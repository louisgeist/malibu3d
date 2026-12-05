# Downstream evaluation of frozen backbones

The backbones trained on MALiBU3D are evaluated on five other aerial LiDAR datasets by linear probing of their
frozen features (Tab. 3 of the paper), next to a LitePT-B trained from scratch on each dataset. Commands are run
from the repository root with `export PYTHONPATH=./`.

The datasets (DALES, H3D, ECLAIR, OpenGF, PureForest), their metrics and their preprocessing are described in
[data.md](data.md#downstream-datasets). On PureForest, the test tiles whose forest overlaps a MALiBU3D train/val tile
are excluded when probing MALiBU3D backbones (`exclude_malibu3d_leakage_tiles=True`).

## Linear probing protocol

The paper probes the encoder multi-scale features of the frozen backbone:
`configs/<dataset>/<backbone>-<version>-<dataset>-lin-grid-enc.py`, with `<backbone>-<version>` one of
`litept-b-v1m0`, `ptv3-v1m0`, `spunet-v1m0`, `kpconvx-v1m0` and `sonata-v1m2`. Each config trains 12 linear heads (CE + Lovasz, one per
learning rate from 1e-4 to 5e-1) on one shared backbone forward pass. The head with the best validation
metric (macro-F1 on H3D, mIoU elsewhere) is then retrained with 10 seeds, and the test metric is reported as mean
± std. `tools/sweep_then_seeds.py` runs both steps (sweep, then seeds):

```bash
python tools/sweep_then_seeds.py \
    --grid-config configs/h3d/litept-b-v1m0-h3d-lin-grid-enc.py \
    --weight ckpt/litept-b/model.pth \
    --save-root exp/h3d/litept-b_probe
# -> exp/h3d/litept-b_probe/grid/ (sweep) and exp/h3d/litept-b_probe/seeds/seed_ensemble_results.json
#    (test metrics, mean +/- std over the seeds)
```

Each step is an ordinary `tools/train.py` run, so a single grid can also be launched with
`python tools/train.py --config-file <grid config> --num-gpus 1`. The script skips a step whose result file
already exists and resumes an interrupted one from its last checkpoint.

Volt-S has no hierarchical encoder: its probes (`configs/<dataset>/volt-s-v1m0-<dataset>-lin-grid.py`,
`configs/pureforest/probe-volt-s-v1m0-pureforest.py`) take the decoder output (128 channels) concatenated
with the token of the last transformer block (384 channels, copied to the voxels of its 1.5 m patch).

The configs load the released checkpoints from `ckpt/<name>/model.pth` (see [checkpoints.md](checkpoints.md)).
Other backbones of the same architecture (e.g. the ablation backbones of Tab. 4) are probed with the same
configs and `--weight` (or `--options weight=...` with `tools/train.py`).

`semseg-litept-b-v1m0-<dataset>.py` trains LitePT-B from scratch (`tools/train.py`). The `ablations/` folder of
each dataset holds the probes of the ablations:

- DALES, H3D, ECLAIR: `*-lin-grid-dec*`, `*-lin-grid-enc-dec*`, other feature taps of the same backbones for the
  probing-strategy ablation (Tab. A.11): `-dec` all decoder stages, `-dec-ss` the last decoder stage only,
  `-dec-hc` the SpUNet decoder hypercolumn, `-enc-dec` encoder and decoder stages.
- H3D, ECLAIR, PureForest: `*-norgb*`, probes with the RGB input masked (no-RGB ablation, Tab. 4).
- `sonata-v1m1-*`: probes of the official indoor Sonata release (`ckpt/sonata/pretrain-sonata-v1m1-0-base.pth`,
  Tab. A.1), with the coordinates divided by 10 and the indoor 0.02 m grid. Download the checkpoint with
  `hf download facebook/sonata pretrain-sonata-v1m1-0-base.pth --local-dir ckpt/sonata` (CC-BY-NC 4.0 weights).
- ECLAIR only: `pretrain-sonata-v1m2-eclair.py` (Sonata pretrained on ECLAIR, Tab. 4) and its linear probe
  `sonata-v1m2-eclair-lin.py`.

## PureForest

PureForest is probed on frozen features pooled per tile: `tools/probe_pureforest.py` extracts the mean- and
max-pooled encoder features of every tile once, then fits a multinomial logistic regression (L-BFGS) for each
pooling and L2 strength of the config, selects the best pair on validation and reports test mIoU.

```bash
python tools/probe_pureforest.py --config-file configs/pureforest/probe-litept-b-v1m0-pureforest.py
# -> exp/pureforest/probe-litept-b-v1m0-pureforest/{train,val,test}.npz, metrics.json
```

The pooled features are reused when the command is run again (`--force-extract` recomputes them); another
checkpoint is probed with `--options weight=...`. LitePT-B from scratch:
`configs/pureforest/cls-litept-b-v1m0-pureforest.py`. `configs/pureforest/ablations/` holds the no-RGB probe and
the probe of the official indoor Sonata.
