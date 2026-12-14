<div align="center">

# <img src="./media/palm.png" height="40" alt="🌴"> MALiBU3D

**A Multitask Aerial LiDAR Benchmark for Large-Scale 3D Scene Understanding**

[![python](https://img.shields.io/badge/Python_3.10-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch_2.5-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![pointcept](https://img.shields.io/badge/Built_on-Pointcept-0a7bbb)](https://github.com/Pointcept/Pointcept)
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](LICENSE)

[![arXiv](https://img.shields.io/badge/arXiv-2612.18889-b31b1b.svg)](https://arxiv.org/abs/2612.18889)
[![Project page](https://img.shields.io/badge/Project_page-8A2BE2)](https://louisgeist.github.io/malibu/)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97_Dataset-MALiBU3D-FFD21E)](https://huggingface.co/datasets/LouisGeist/MALiBU3D)
[![Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97_Checkpoints-MALiBU3D--backbones-FFD21E)](https://huggingface.co/LouisGeist/MALiBU3D-backbones)

</div>

## 📌 Description

**MALiBU3D** is a large-scale multitask aerial LiDAR benchmark 🛩️ over metropolitan France, at the overlap of the
national [LiDAR HD](https://geoservices.ign.fr/lidarhd) programme and [FLAIR-HUB](https://huggingface.co/datasets/IGNF/FLAIR-HUB).
Every point has its intensity and aerial RGB, and the supervision covers five tasks, from the point to the landscape:

<table>
  <tr>
    <td align="center" width="50%"><img src="./media/landcover.jpg" alt="Land cover"><br><b>🏘️ Land cover</b>: 15 point-wise classes (mIoU)</td>
    <td align="center" width="50%"><img src="./media/road.jpg" alt="Road network"><br><b>🛣️ Road network</b>: 1 m raster, evaluated as a graph (APLS)</td>
  </tr>
  <tr>
    <td align="center"><img src="./media/forest.jpg" alt="Forest cover"><br><b>🌲 Forest cover</b>: 1 m raster (IoU of the forest class)</td>
    <td align="center"><img src="./media/elevation.jpg" alt="Elevation"><br><b>⛰️ Elevation</b>: height above the terrain per point (MAE)</td>
  </tr>
  <tr>
    <td align="center" colspan="2"><b>🦋 Natural habitat</b>: distribution per 100 m tile on 4 ecological axes (total variation)</td>
  </tr>
</table>

<div align="center">

| ✨ MALiBU3D in numbers ✨ |
|:---:|
| 🌍 **2,213 km²** over 2,499 regions of metropolitan France |
| ☁️ **59.5 billion** points, with intensity and aerial RGB |
| 🎯 **5 tasks**: point, raster, graph and tile-level targets |
| 🤖 **Multitask baselines** trained on all tasks at once (Sonata, LitePT-B, PTv3, SpUNet, KPConvX, Volt-S) |
| 🔁 **5 downstream datasets** to probe the frozen backbones (DALES, H3D, ECLAIR, OpenGF, PureForest) |

</div>

This repository holds the code of the paper: data loading, the multitask baselines, their evaluation, and the
linear probing of the frozen backbones on downstream datasets. It is built on [Pointcept](https://github.com/Pointcept/Pointcept)
(starting from commit [`81ab8f5`](https://github.com/Pointcept/Pointcept/commit/81ab8f5c4781bf63ed76d6e97e2d7241e4ceffc8)),
with the models and datasets the benchmark does not use removed.

## 🧱 Installation

```bash
conda env create -f environment.yml   # PyTorch 2.5.0, CUDA 12.4 (toolkit included)
conda activate malibu3d

# CUDA extensions, built against the installed PyTorch
pip install --no-build-isolation ./libs/pointops ./libs/pointrope   # pointops: KPConvX, Sonata; pointrope: LitePT
pip install --no-build-isolation flash-attn==2.7.3                  # LitePT, PTv3, Sonata, Volt

# KPConvX C++ helpers (in place)
(cd pointcept/models/kpconvx/cpp_wrappers/cpp_subsampling && python setup.py build_ext --inplace)
(cd pointcept/models/kpconvx/cpp_wrappers/cpp_neighbors && python setup.py build_ext --inplace)
```

flash-attention downloads a prebuilt wheel when one matches PyTorch and CUDA, and otherwise compiles (long; limit
the parallel jobs with `MAX_JOBS=8`). Run every command below from the repository root with `export PYTHONPATH=./`;
`pytest tests/` checks the installation.

## ⚡ Quick start

The dataset ships one extracted region, `toy/` (25 tiles of Paris, 170 MB), enough to try the code without the full
download. `unzip_malibu3d.py` puts it in the dataset layout and lists its tiles in `data/malibu3d/tiles_toy.csv`:

```bash
hf download LouisGeist/MALiBU3D --repo-type dataset --local-dir data/malibu3d_zip \
    --include "toy/*" --include "*.csv" --include "*.json"
python pointcept/datasets/preprocessing/malibu3d/unzip_malibu3d.py \
    --zip-root data/malibu3d_zip --output-root data/malibu3d
python pointcept/datasets/preprocessing/malibu3d/rasterize_network.py \
    --data_root data/malibu3d --split_manifest_csv data/malibu3d/tiles_toy.csv

# look at the toy region in 3D, every input and label (pip install viser), then open http://localhost:8080
python tools/visualize_viser.py data/malibu3d/test/D075-2021_LIDARHD/UU-S1-4

# run a released checkpoint on one tile
python tools/forward_example.py --model litept-b --split test --tile D075-2021_UU-S1-4_3-3

# a few hundred training iterations, then validation, test and APLS, on the toy region
python tools/train.py --config-file configs/malibu3d/multi-litept-b-v1m0-malibu3d.py --num-gpus 1 \
    --options save_path=exp/malibu3d/quickstart enable_wandb=False \
    total_iters=200 iter_per_epoch=100 eval_every=1 batch_size=4 \
    csv_manifest=data/malibu3d/tiles_toy.csv data.train.csv_manifest=data/malibu3d/tiles_toy.csv \
    data.val.csv_manifest=data/malibu3d/tiles_toy.csv data.test.csv_manifest=data/malibu3d/tiles_toy.csv \
    data.train.split=test data.val.split=test data.val.stratified_subset_manifest=False
```

The toy region belongs to the test split, so this run trains and evaluates on the same tiles: it checks the setup,
not a result. Training logs to [Weights & Biases](https://wandb.ai) by default (`wandb_project` in each config);
`enable_wandb=False` turns it off.

## 📦 Data

Download the dataset from Hugging Face (790 GB of zipped regions, 1.6 TB once extracted), extract it into
`data/malibu3d`, the path read by the configs, and rasterize the road masks once from the road graphs:

```bash
hf download LouisGeist/MALiBU3D --repo-type dataset --local-dir data/malibu3d_zip
python pointcept/datasets/preprocessing/malibu3d/unzip_malibu3d.py \
    --zip-root data/malibu3d_zip --output-root data/malibu3d --workers 8
python pointcept/datasets/preprocessing/malibu3d/rasterize_network.py \
    --data_root data/malibu3d --split_manifest_csv data/malibu3d/tiles.csv --num_workers 16
```

[docs/data.md](docs/data.md) describes the files of each tile, the options of these scripts and the preparation of
the downstream datasets.

## 🚀 Training and evaluation on MALiBU3D

Configs live in `configs/malibu3d/`. Train with `scripts/train.sh` (runs in `exp/malibu3d/<name>`), or with
`tools/train.py` to override config entries with `--options key=value`:

```bash
sh scripts/train.sh -g 1 -d malibu3d -c malibu3d/multi-litept-b-v1m0-malibu3d -n litept-b
python tools/train.py --config-file configs/malibu3d/multi-litept-b-v1m0-malibu3d.py --num-gpus 1 \
    --options save_path=exp/malibu3d/litept-b
```

The configs validate on a fixed subset of 2,000 validation tiles (`val_subset_2000tiles.csv`, see
[docs/data.md](docs/data.md#validation-subset)). At the end of training, the best checkpoint is evaluated on the
test split, including APLS on the predicted road graphs (`network_apls_eval` in the configs;
`tools/eval_network_apls.py` recomputes it from the saved predictions). `scripts/test.sh -d malibu3d -n <name>` tests a finished run again.

| Config | Model | Paper |
|---|---|---|
| `pretrain-sonata-v1m2-malibu3d.py` | Sonata self-supervised pretraining, the starting point of Sonata-FT | Tab. 2 |
| `multi-sonata-ft-v1m0-malibu3d.py` | Sonata fine-tuned on the five tasks | Tab. 2 |
| `multi-litept-b-v1m0-malibu3d.py` | LitePT-B | Tab. 2 |
| `multi-ptv3-v1m0-malibu3d.py` | PTv3 | Tab. 2 |
| `multi-spunet-v1m0-malibu3d.py` | SpUNet | Tab. 2 |
| `multi-kpconvx-v1m0-malibu3d.py` | KPConvX | Tab. 2 |
| `multi-volt-s-v1m0-malibu3d.py` | Volt-S on 0.3 m voxels (1.5 m patches), distilled from the SpUNet, EMA weights | Tab. 2 |
| `ablations/*.py` | LitePT-B without loss balancing, land cover only, tested without RGB (Tab. 4); with GradNorm (Tab. A.2); natural habitat supervised per point (Tab. A.3) | Tab. 4, A.2, A.3 |
| `probe/sonata-v1m2-malibu3d-lin*.py` | linear probes of a frozen Sonata on land cover | |

The multitask runs use 200k iterations, a global batch of 12 tiles (24 for KPConvX) and AMP; the GPU count is the one
of the paper (`num_gpu` in each config). The losses of the five tasks are balanced with GradNormLite.

The Sonata pretraining has no online validation. To follow it, `PeriodicProbeHook` can launch a short linear probe
of every `probe_save_freq`-th checkpoint in the background, locally or as a cluster job; results gather in
`<run>/probes/summary.csv`:

```bash
# probe_job.sh: a Slurm script running tools/train.py with configs/malibu3d/probe/sonata-v1m2-malibu3d-lin.py
# and --options weight=$1 save_path=$2 (one GPU).
# The pretraining config is set for 24 GPUs (num_gpu = 24): add the matching --num-gpus / --num-machines
# launch options.
python tools/train.py --config-file configs/malibu3d/pretrain-sonata-v1m2-malibu3d.py \
    --options save_path=exp/malibu3d/sonata_pretrain probe_save_freq=10 \
    probe_command="sbatch probe_job.sh {weight} {probe_dir}"
```

The placeholders and a local example are described in the config, next to `probe_command`.

## 💾 Pretrained checkpoints

The seven backbones of Tab. 2 (six multitask models with their heads, and the self-supervised Sonata) are on
[Hugging Face](https://huggingface.co/LouisGeist/MALiBU3D-backbones). See [docs/checkpoints.md](docs/checkpoints.md)
to download them, run them on a tile, probe or fine-tune them.

## 🔁 Downstream evaluation

The frozen backbones are probed on DALES, H3D, ECLAIR, OpenGF (test region T1) and PureForest, next to a LitePT-B
trained from scratch on each dataset (Tab. 3). Preprocessing: [docs/data.md](docs/data.md#downstream-datasets); configs and
probing protocol: [docs/probing.md](docs/probing.md).

## 🗂️ Repository layout

```text
configs/            one config per experiment (variants inherit from their reference config)
  _base_/           runtime defaults shared by all configs
  malibu3d/         multitask baselines (Tab. 2), Sonata pretraining, ablations/ (Tab. 4, A.2, A.3), probe/
  dales/ h3d/ eclair/ opengf/ pureforest/   downstream probes (Tab. 3) and their ablations/
pointcept/
  datasets/         MALiBU3D and downstream datasets, transforms, preprocessing/ (data preparation scripts)
  models/           LitePT, PTv3, Sonata, SpUNet, KPConvX, Volt, multitask and GridProbe heads, losses
  engines/          trainers, testers and hooks (evaluation, checkpointing, logging)
  evaluation/       road network evaluation (mask -> graph, APLS)
  utils/            config, logging, metrics, optimizers and schedulers, multitask loss balancing
tools/              command lines: train, test, APLS, downstream probing, checkpoint demo, 3D viewer, speed benchmark
scripts/            train.sh / test.sh wrappers
libs/               CUDA extensions (pointops, pointrope)
docs/               data preparation, checkpoints, downstream probing
tests/              unit tests (pytest tests/)
pointcept-dataset/  land cover only, as one dataset file + config for an upstream Pointcept checkout
```

## 📊 Results

### MALiBU3D test split (Tab. 2)

| Model | Land cover mIoU ↑ | APLS ↑ | Natural habitat TV ↓ | Forest IoU ↑ | Elevation MAE (m) ↓ |
|---|---|---|---|---|---|
| Sonata (SSL + fine-tuning) | **71.6** | **45.6** | 25.7 | **87.3** | 0.97 |
| LitePT-B | 71.5 | 41.6 | **25.5** | 86.8 | 1.07 |
| PTv3 | 67.5 | 42.6 | 27.7 | 86.6 | 0.99 |
| SpUNet | 68.4 | 40.3 | 27.6 | 86.6 | **0.97** |
| KPConvX | 66.7 | 38.5 | 29.4 | 84.4 | 1.04 |
| Volt-S (distilled from SpUNet) | 68.2 | 43.0 | 26.5 | 85.9 | 1.03 |

### Downstream linear probes (Tab. 3)

Linear probes of the frozen backbones, mean over 10 seeds (one L-BFGS probe on PureForest); macro-F1 on H3D,
ground IoU on OpenGF Test I (region T1), mIoU elsewhere:

| Backbone | DALES | H3D | ECLAIR | PureForest | OpenGF |
|---|---|---|---|---|---|
| Sonata (MALiBU3D SSL) | **77.0** | 72.2 | **77.4** | 67.4 | 90.2 |
| LitePT-B | 75.7 | 75.2 | 76.1 | **71.6** | 88.2 |
| KPConvX | 73.9 | **75.9** | 75.9 | 71.3 | **90.7** |
| PTv3 | 70.6 | 69.4 | 68.3 | 67.3 | 88.1 |
| Volt-S | 71.6 | 65.9 | 60.4 | 64.1 | 89.0 |
| SpUNet | 67.6 | 63.3 | 65.1 | 66.8 | 84.7 |
| *LitePT-B from scratch* | *83.7* | *81.5* | *78.7* | *78.3* | *89.7* |

## 💳 Citation

```bibtex
@inproceedings{geist2027malibu3d,
  title     = {{MALiBU3D}: A Multitask Aerial {LiDAR} Benchmark for Large-Scale {3D} Scene Understanding},
  author    = {Geist, Louis and Vincent, Elliot and Chebbi, Mohamed Ali and
               Garioud, Anatol and Gonthier, Nicolas and Giordano, S{\'e}bastien and
               David, Nicolas and Wegner, Jan Dirk and Landrieu, Loic and Robert, Damien},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2027},
}
```

## 📄 License and acknowledgements

The code is released under the [MIT license](LICENSE), as Pointcept. `pointcept/models/kpconvx/` comes from
[ml-kpconvx](https://github.com/apple-aiml-research/ml-kpconvx/tree/main/Pointcept-wrapper) (MIT, © Apple Inc.,
[license](pointcept/models/kpconvx/LICENSE)); `pointcept/models/volt/` is ported from
[Volt](https://github.com/YilmazKadir/Volt) (MIT, © 2026 Kadir Yilmaz, [license](pointcept/models/volt/LICENSE)). The official
indoor Sonata weights, used only by the `sonata-v1m1-*` ablation probes, are released by their authors under
CC-BY-NC 4.0 ([details](pointcept/models/sonata/README.md#license)). The dataset has its own license, given on its
[Hugging Face page](https://huggingface.co/datasets/LouisGeist/MALiBU3D).

This work builds on [Pointcept](https://github.com/Pointcept/Pointcept) and on the models
[Point Transformer V3](https://github.com/Pointcept/PointTransformerV3), [Sonata](https://github.com/facebookresearch/sonata),
[LitePT](https://github.com/prs-eth/LitePT), [Volt](https://github.com/YilmazKadir/Volt) and [KPConvX](https://github.com/apple-aiml-research/ml-kpconvx); please cite
them as well when you use them. The LiDAR HD point clouds and the FLAIR-HUB annotations are produced by
[IGN](https://www.ign.fr).

The APLS evaluation of the road network follows the protocol of [SpaceNet](https://arxiv.org/abs/1807.01232)
and of the [CosmiQ Works implementation](https://github.com/CosmiQ/apls) (graph densification, snapping of the
control points, symmetric score). The GradNorm ablation implements [Chen et al., 2018](https://arxiv.org/abs/1711.02257).
The downstream evaluation uses [DALES](https://arxiv.org/abs/2004.11985), [H3D](https://arxiv.org/abs/2102.05346),
[ECLAIR](https://arxiv.org/abs/2404.10699), [OpenGF](https://github.com/Nathan-UW/OpenGF) and
[PureForest](https://arxiv.org/abs/2404.12064), each under the license of its authors (sources in
[docs/data.md](docs/data.md#downstream-datasets)).
