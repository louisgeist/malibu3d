"""
PureForest tree-species tile classification (13 classes).

Each sample is a 50 m x 50 m tile written by
preprocessing/pureforest/preprocess_pureforest.py
(``<data_root>/<split>/<patch_id>/{coord,color,category}.npy``) with one class label,
returned under ``category``.
"""

import os
from copy import deepcopy

import numpy as np
from torch.utils.data import Dataset

from pointcept.utils.logger import get_root_logger
from .builder import DATASETS
from .transform import Compose

from pointcept.datasets.preprocessing.pureforest.pureforest_classes import (
    CLASS_NAMES,
    NUM_CLASSES,
)
from pointcept.datasets.preprocessing.pureforest.preprocess_pureforest import (
    COORD_SCALE_M,
)

# PureForest test forests that overlap MALiBU3D train/val tiles, dropped with
# ``exclude_malibu3d_leakage_tiles=True`` so that backbones trained on MALiBU3D are not
# tested on areas they saw. PureForest splits by forest (BD Forêt polygon,
# ``bdforetv2_id``) to limit spatial autocorrelation, so whole forests are excluded:
# intersecting the test patches (metadata/PureForest-patches.gpkg) with the MALiBU3D
# train/val tile footprints (EPSG:2154) flags bdforetv2_id 275 (dept 046) and 442
# (dept 032), i.e. 2,170 of the 52,935 test patches (4.1 %). Patch ids are
# ``<forest>_<row>_<col>``.
MALIBU3D_LEAKAGE_FORESTS = ("Quercus_pubescens-C0-730", "Quercus_robur-C0-389")


def _is_malibu3d_leakage_tile(name):
    return name.startswith(tuple(f"{forest}_" for forest in MALIBU3D_LEAKAGE_FORESTS))


@DATASETS.register_module()
class PureForestDataset(Dataset):
    """Tile classification dataset; the interface follows Pointcept's classification datasets.

    In test mode, each item is ``dict(voting_list=[...], category, name)`` with one
    entry per ``test_cfg.aug_transform``.
    """

    def __init__(
        self,
        split="train",
        data_root="data/pureforest",
        transform=None,
        test_mode=False,
        test_cfg=None,
        loop=1,
        class_names=None,
        exclude_malibu3d_leakage_tiles=False,
    ):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.transform = Compose(transform)
        self.loop = loop if not test_mode else 1
        self.test_mode = test_mode
        self.test_cfg = test_cfg if test_mode else None
        self.class_names = class_names if class_names is not None else CLASS_NAMES
        self.exclude_malibu3d_leakage_tiles = exclude_malibu3d_leakage_tiles
        if len(self.class_names) != NUM_CLASSES:
            raise ValueError(
                f"Expected {NUM_CLASSES} class names, got {len(self.class_names)}."
            )

        if test_mode:
            self.post_transform = Compose(self.test_cfg.post_transform)
            self.aug_transform = [Compose(aug) for aug in self.test_cfg.aug_transform]

        self.data_list = self.get_data_list()
        logger = get_root_logger()
        logger.info(
            "Totally {} x {} samples in PureForest {} set.".format(
                len(self.data_list), self.loop, split
            )
        )

    def get_data_list(self):
        split_dir = os.path.join(self.data_root, self.split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"PureForest split directory not found: {split_dir}. "
                "Run preprocess_pureforest.py first."
            )
        names = sorted(
            entry
            for entry in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, entry))
            and os.path.isfile(os.path.join(split_dir, entry, "coord.npy"))
        )
        if not names:
            raise FileNotFoundError(f"No preprocessed scenes under {split_dir}.")
        if self.exclude_malibu3d_leakage_tiles:
            filtered = [name for name in names if not _is_malibu3d_leakage_tile(name)]
            logger = get_root_logger()
            logger.info(
                "PureForest {} set: excluded {} / {} tile(s) overlapping MALiBU3D train/val.".format(
                    self.split, len(names) - len(filtered), len(names)
                )
            )
            names = filtered
        return names

    def get_data(self, idx):
        data_idx = idx % len(self.data_list)
        patch_stem = self.data_list[data_idx]
        scene_dir = os.path.join(self.data_root, self.split, patch_stem)
        try:
            # coord.npy is stored ~[-1, 1]-normalized (mean-centered XY, min-shifted Z,
            # divided by COORD_SCALE_M), as in the PureForest paper's baseline. Scale it
            # back to meters so GridSample, SphereCrop and feat_scales behave as on the
            # other datasets.
            coord = (
                np.load(os.path.join(scene_dir, "coord.npy")).astype(np.float32)
                * COORD_SCALE_M
            )
            color = np.load(os.path.join(scene_dir, "color.npy")).astype(np.float32)
            category_val = int(np.load(os.path.join(scene_dir, "category.npy")))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load PureForest scene '{patch_stem}' "
                f"(split={self.split}, dir={scene_dir}): {exc}"
            ) from exc
        if coord.shape[0] != color.shape[0]:
            raise RuntimeError(
                f"PureForest scene '{patch_stem}' has mismatched lengths: "
                f"coord={coord.shape} color={color.shape} (dir={scene_dir})"
            )
        category = np.array([category_val], dtype=np.int64)
        return dict(
            coord=coord,
            color=color,
            category=category,
            name=patch_stem,
        )

    def get_data_name(self, idx):
        return self.data_list[idx % len(self.data_list)]

    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test_data(idx)
        return self.prepare_train_data(idx)

    def __len__(self):
        return len(self.data_list) * self.loop

    def prepare_train_data(self, idx):
        data_dict = self.get_data(idx)
        return self.transform(data_dict)

    def prepare_test_data(self, idx):
        data_dict = self.get_data(idx)
        category = data_dict.pop("category")
        data_dict = self.transform(data_dict)
        data_dict_list = []
        for aug in self.aug_transform:
            data_dict_list.append(aug(deepcopy(data_dict)))
        for i in range(len(data_dict_list)):
            data_dict_list[i] = self.post_transform(data_dict_list[i])
        return dict(
            voting_list=data_dict_list,
            category=category,
            name=self.get_data_name(idx),
        )
